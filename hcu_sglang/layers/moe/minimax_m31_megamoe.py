# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from functools import cache

import torch

_LOG = logging.getLogger(__name__)


@cache
def _announce(role, capacity, overlap, layer_id):
    _LOG.info(
        "MiniMax M3.1 Humming Native MegaMoE role=%s capacity=%s topk_scale=2 "
        "combine_scale=1 shared_overlap=%s layer=%d",
        role, capacity, overlap, layer_id,
    )


def _peak(counts):
    if not isinstance(counts, (tuple, list)) or len(counts) != 8:
        return None
    if not all(type(n) is int and n >= 0 for n in counts):
        return None
    return max(counts)


def _decode_rounds(batch, rows, capacity):
    peak = _peak(getattr(batch, "global_num_tokens_cpu", None))
    rounds = max(1, ((peak or 0) + capacity - 1) // capacity)
    if rows > rounds * capacity:
        raise ValueError("Native MegaMoE needs synchronized EP token counts for multiple rounds")
    return rounds


class _NativeExperts:
    def __init__(self, group, role):
        self.group = group
        self.role = role
        self.capacity = 4096 if role == "prefill" else 128
        self.overlap = role == "prefill" and os.getenv("SGLANG_HCU_W4A8_SHARED_OVERLAP") == "1"
        self.runner = None

    def prepare(self, layer, replace_pair):
        from hcu_adapter.kernels import humming_megamoe_dtk as ops

        if self.runner is not None:
            raise RuntimeError("MiniMax Native MegaMoE weights are already packed")
        cfg = layer.moe_runner_config
        for name, width in (("w13_weight", 3072), ("w2_weight", 1536)):
            weight = getattr(layer, name)
            scale = getattr(layer, name + "_scale")
            if weight.shape != (16, 6144, width) or scale.shape != (16, 6144, 1):
                raise ValueError(f"Expected raw MiniMax M3.1 EP8 weights and scales for {name}")
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, name).data
            scale = getattr(layer, name + "_scale").data
            replace_pair(layer, name, ops.pack_w4a8(weight, scale))
        self.group._minimax_humming_active = True
        self.runner = ops.build_runner(
            group=self.group.device_group,
            control_group=self.group.cpu_group,
            role=self.role,
            capacity=self.capacity,
            activation_limit=cfg.gemm1_clamp_limit,
            activation_alpha=cfg.gemm1_alpha,
            activation_beta=cfg.gemm1_beta,
        )

    def run(self, moe, hidden_states, batch, shared=None):
        if self.runner is None:
            raise RuntimeError("Native MegaMoE was selected but SlimQuant weights were not prepared")
        layer = moe.experts
        if hidden_states.shape[0]:
            topk = moe.topk(hidden_states, moe._compute_router_logits(hidden_states))
        else:
            topk = moe.topk.empty_topk_output(hidden_states.device)
        w13 = layer.w13_weight, layer.w13_weight_scale
        w2 = layer.w2_weight, layer.w2_weight_scale
        if self.role == "prefill":
            metadata = getattr(batch, "attn_cp_metadata", None)
            peak = _peak(getattr(metadata, "per_rank_actual_token", None))
            output = self.runner(
                hidden_states, topk.topk_ids, topk.topk_weights, w13, w2,
                shared_out=shared, global_max_tokens=peak,
            )
        else:
            rounds = _decode_rounds(batch, hidden_states.shape[0], self.capacity)
            output = self.runner(
                hidden_states, topk.topk_ids, topk.topk_weights, w13, w2,
                shared_out=shared, rounds=rounds,
            )
        if hidden_states.shape[0] and layer.layer_id in (3, 59):
            _announce(self.role, self.capacity, self.overlap, layer.layer_id)
        return output


def _attach(_result, moe, *args, **kwargs):
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        is_sbo_enabled,
        is_tbo_enabled,
    )
    from sglang.srt.runtime_context import get_parallel

    layer = moe.experts
    if layer.is_draft or moe.topk.is_draft or not 3 <= layer.layer_id < 60:
        return
    quant = layer.quant_config
    if quant is None or quant.get_name() != "slimquant_w4a8_marlin" or not get_moe_a2a_backend().is_deepep():
        return
    from hcu_adapter.kernels import humming_megamoe_dtk

    if not humming_megamoe_dtk.enabled():
        return
    parallel = get_parallel()
    if parallel.attn_cp_size == 8 and parallel.attn_dp_size == 1:
        if os.getenv("X3_P_HUMMING_MEGAMOE") != "1":
            return
        role = "prefill"
    elif parallel.attn_dp_size == 8 and parallel.attn_cp_size == 1:
        role = "decode"
    else:
        raise ValueError("MiniMax Native MegaMoE requires CP8 or DP8")
    cfg = layer.moe_runner_config
    if (
        parallel.moe_ep_group.world_size != 8
        or (cfg.num_experts, cfg.num_local_experts, cfg.top_k) != (128, 16, 4)
        or cfg.gate_up_interleaved
        or layer._minimax_activation != "swigluoai"
        or is_sbo_enabled()
        or is_tbo_enabled()
    ):
        raise ValueError("MiniMax Native MegaMoE requires non-interleaved EP8 SwiGLU-OAI with Top4")
    if (
        moe.num_fused_shared_experts
        or moe.shared_experts is None
        or moe.shared_experts.gate_up_proj.parallel_group != "replicated"
        or moe.shared_experts.down_proj.parallel_group != "replicated"
    ):
        raise ValueError("MiniMax Native MegaMoE requires replicated, unfused shared experts")
    topk = moe.topk.topk_config
    if not topk.apply_routed_scaling_factor_on_output or topk.routed_scaling_factor != 2.0:
        raise ValueError("MiniMax Native MegaMoE expects TopK to include the routed scale of 2")
    layer._minimax_humming_native = _NativeExperts(parallel.moe_ep_group, role)


def _forward_deepep(original, moe, hidden_states, forward_batch):
    native = getattr(moe.experts, "_minimax_humming_native", None)
    if native is None:
        return original(moe, hidden_states, forward_batch)
    if not hidden_states.shape[0]:
        return native.run(moe, hidden_states, forward_batch)
    if native.overlap and hidden_states.is_cuda and _can_overlap():
        from sglang.srt.runtime_context import get_stream

        main = torch.cuda.current_stream(hidden_states.device)
        side = get_stream("minimax_m31_native_shared")
        side.wait_stream(main)
        try:
            hidden_states.record_stream(side)
            with torch.cuda.stream(side):
                shared = moe._forward_shared_experts(hidden_states)
            routed = native.run(moe, hidden_states, forward_batch)
        finally:
            main.wait_stream(side)
        shared.record_stream(main)
        return routed + shared
    shared = moe._forward_shared_experts(hidden_states)
    return native.run(moe, hidden_states, forward_batch, shared)


def _can_overlap():
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )
    from sglang.srt.runtime_context import get_forward

    return (
        not torch.cuda.is_current_stream_capturing()
        and not is_symmetric_memory_enabled()
        and not get_forward().sp_active
    )


def _destroy_group(original, group):
    if getattr(group, "_minimax_humming_active", False):
        from hcu_adapter.kernels import humming_megamoe_dtk

        humming_megamoe_dtk.close_runners()
        group._minimax_humming_active = False
    return original(group)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from hcu_sglang.utils.detection import is_hcu

    if is_hcu():
        target = "sglang.srt.models.minimax_m3.MiniMaxM3MoE"
        HookRegistry.register(f"{target}.__init__", _attach, HookType.AFTER)
        HookRegistry.register(f"{target}.forward_deepep", _forward_deepep, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
            _destroy_group, HookType.AROUND,
        )
