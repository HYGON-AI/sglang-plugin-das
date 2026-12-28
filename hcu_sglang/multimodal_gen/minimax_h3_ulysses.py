# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import torch.distributed as dist

from hcu_sglang.multimodal_gen.ulysses_overlap import (
    pack_qkv,
    pipelined_attention,
    resolve_groups,
)
from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)


def _eager_hcu(q):
    return q.is_cuda and is_hcu() and not torch.cuda.is_current_stream_capturing()


def _supported(attention, q, k, v):
    impl = attention._attention_impl
    if (
        torch.is_grad_enabled()
        or not _eager_hcu(q)
        or q.ndim != 3
        or not q.numel()
        or not (q.shape == k.shape == v.shape)
        or not (q.dtype == k.dtype == v.dtype)
        or not (q.device == k.device == v.device)
        or attention._attention_backend_enum.is_sparse
        or getattr(impl, "causal", False)
        or getattr(impl, "dropout_p", 0.0)
        or getattr(impl, "dropout", 0.0)
        or not callable(getattr(impl, "forward_varlen", None))
    ):
        return False
    from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
        AttentionImpl,
    )

    if getattr(type(impl), "forward_varlen", None) is AttentionImpl.forward_varlen:
        return False
    skip_softmax = getattr(impl, "_request_skip_softmax_threshold", None)
    return skip_softmax is None or not skip_softmax()[0]


def around_collective_pipelined_attention(original, attention, q, k, v, **kwargs):
    from sglang.multimodal_gen import envs

    groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    if (
        envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
        or groups in (0, 1)
        or torch.compiler.is_compiling()
    ):
        return original(attention, q, k, v, **kwargs)
    if getattr(attention, "_hcu_ulysses_disabled", False):
        return None
    if not _supported(attention, q, k, v):
        return original(attention, q, k, v, **kwargs)

    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _minimax_h3_group_attend,
        _minimax_h3_sequential_attention,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    impl = attention._attention_impl
    if groups < 0 and attention._attention_backend_enum is not AttentionBackendEnum.FA2:
        return original(attention, q, k, v, **kwargs)
    group = get_sp_group().ulysses_group
    world_size = dist.get_world_size(group)
    select_pack = getattr(impl, "get_ulysses_packer", None)
    pack = select_pack(q, world_size) if select_pack else None
    if groups < 0 and pack is None:
        return original(attention, q, k, v, **kwargs)
    groups = resolve_groups(q.shape[1], world_size, groups)
    if not groups or pack is NotImplemented:
        return original(attention, q, k, v, **kwargs)
    if pack and any(x.stride(-1) != 1 for x in (q, k, v)):
        return original(attention, q, k, v, **kwargs)

    attend = _minimax_h3_group_attend(impl, **kwargs)
    out = pipelined_attention(
        q, k, v, group, attend, groups=groups, pack=pack or pack_qkv
    )
    signature = (
        type(impl), q.shape, q.dtype, q.device, world_size, groups, pack,
        kwargs["cu_seqlens"].shape, kwargs["max_seqlen"], kwargs.get("cu_seqlens_host"),
    )
    if getattr(attention, "_hcu_ulysses_verified", None) == signature:
        return out

    reference = _minimax_h3_sequential_attention(attention, q, k, v, **kwargs)
    if out.shape == reference.shape and out.dtype == reference.dtype:
        same = (out == reference).all().to(torch.int32)
    else:
        same = reference.new_zeros((), dtype=torch.int32)
    dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group)
    if same.item():
        attention._hcu_ulysses_verified = signature
        return out
    attention._hcu_ulysses_disabled = True
    logger.warning("MiniMax-H3 Ulysses overlap mismatch, disabling overlap for this layer")
    return reference
