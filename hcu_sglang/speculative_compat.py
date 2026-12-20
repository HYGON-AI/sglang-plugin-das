"""HCU speculative-decoding and optional dependency compatibility."""

from __future__ import annotations

import os
from typing import Any, Callable

import torch

from hcu_sglang.layers.attention.linear import gdn_commit
from hcu_sglang.utils.detection import is_hcu


def around_handle_dspark(original: Callable[..., None], server_args: Any) -> None:
    if not is_hcu():
        return original(server_args)
    from hcu_sglang.speculative_dspark import _handle_dspark

    return _handle_dspark(server_args)


def around_inference_only(original: Callable[..., Any], *args, **kwargs):
    if not is_hcu():
        return original(*args, **kwargs)
    with torch.inference_mode():
        return original(*args, **kwargs)


def around_dspark_dequant_supported(original: Callable[..., bool], linear: Any) -> bool:
    if (
        is_hcu()
        and getattr(getattr(linear, "weight", None), "dtype", None)
        == torch.float8_e4m3fn
        and not hasattr(linear, "weight_scale_inv")
    ):
        return False
    return original(linear)


def _get_dspark_ragged_settings():
    from sglang.srt.environ import envs
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    return (
        read_ragged_verify_mode(),
        RaggedVerifyMode.STATIC,
        envs.SGLANG_PREP_IN_CUDA_GRAPH.get(),
    )


def before_dspark_verify_planner_init(*args, **kwargs) -> None:
    del args, kwargs
    if not is_hcu():
        return None

    ragged_verify_mode, static_mode, prep_in_cuda_graph = _get_dspark_ragged_settings()
    if ragged_verify_mode is not static_mode and not prep_in_cuda_graph:
        raise ValueError(
            f"DSpark ragged-verify mode {ragged_verify_mode.value!r} "
            f"requires SGLANG_PREP_IN_CUDA_GRAPH=1 (the captured-graph prepare "
            f"path). It is currently disabled, which would put per-step "
            f"verify_lens_cpu host reads on the critical path. Set "
            f"SGLANG_PREP_IN_CUDA_GRAPH=1 or run SGLANG_RAGGED_VERIFY_MODE=static."
        )
    return None


def _needs_mhc_hidden_states(model_runner: Any) -> bool:
    model_config = getattr(model_runner, "model_config", None)
    return getattr(model_config, "hc_hidden_size", None) is not None


def around_prepare_for_draft(original: Callable[..., Any], *args, **kwargs):
    result = original(*args, **kwargs)
    forward_batch = result[0]
    draft_model_runner = kwargs.get("draft_model_runner")
    if draft_model_runner is None and len(args) >= 5:
        draft_model_runner = args[4]
    if _needs_mhc_hidden_states(draft_model_runner):
        forward_batch.return_hidden_states_before_norm = True
    return result




def around_tbo_filter_batch(
    original: Callable[..., Any], cls: type, batch: Any, *args, **kwargs
):
    child_batch = original(cls, batch, *args, **kwargs)
    if is_hcu() and getattr(batch, "return_hidden_states_before_norm", False):
        child_batch.return_hidden_states_before_norm = True
    return child_batch


def patch_broken_torchaudio_availability() -> None:
    try:
        import torchaudio  # noqa: F401
    except (ImportError, OSError):
        try:
            import transformers.utils as transformers_utils
            import transformers.utils.import_utils as import_utils
        except ImportError:
            return
        import_utils.is_torchaudio_available = lambda: False
        transformers_utils.is_torchaudio_available = lambda: False


def commit_mamba_states_after_verify(
    wrapped: Callable[..., None],
    target_worker: Any,
    batch: Any,
    accept_lens: Any,
    accept_index: Any,
    draft_token_num: int,
    *args,
    **kwargs,
) -> None:
    # Graph replay never reruns the verify forward, so its recorded draft width
    # is stale. Publish the live one for the GDN plain commit's replay.
    linear = getattr(
        target_worker.model_runner.attn_backend, "linear_attn_backend", None
    )
    if linear is not None:
        gdn_commit.state(linear).live_T = int(draft_token_num)
    return wrapped(
        target_worker, batch, accept_lens, accept_index, draft_token_num,
        *args, **kwargs
    )


def around_dflash_top_p_renorm_prob(original, probs, top_ps):
    if not is_hcu() or probs.device.type != "cuda":
        return original(probs, top_ps)

    from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton

    return top_p_renorm_probs_triton(probs, top_ps)



_NUM_TOKEN_NON_PADDED_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _fast_dspark_draft_meta_enabled() -> bool:
    return os.environ.get(
        "SGLANG_HCU_FAST_DSPARK_DRAFT_META", "1"
    ).strip().lower() not in ("0", "false", "no", "off")


def around_make_num_token_non_padded(
    original: Callable[..., Any], num_tokens: int, device: Any
):
    if not is_hcu() or not _fast_dspark_draft_meta_enabled():
        return original(num_tokens, device)
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        enable_num_token_non_padded,
    )

    if not enable_num_token_non_padded():
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return original(num_tokens, device)
    key = (str(dev), int(num_tokens))
    cached = _NUM_TOKEN_NON_PADDED_CACHE.get(key)
    if cached is not None:
        return cached
    tensor = torch.tensor(int(num_tokens), dtype=torch.int32, device=dev)
    if len(_NUM_TOKEN_NON_PADDED_CACHE) < 512:
        _NUM_TOKEN_NON_PADDED_CACHE[key] = tensor
    return tensor


def around_fill_dp_moe_sync_metadata(
    original: Callable[..., None],
    self: Any,
    forward_batch: Any,
    batch: Any,
) -> None:
    if not is_hcu() or not _fast_dspark_draft_meta_enabled():
        return original(self, forward_batch, batch)
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        _make_num_token_non_padded,
        spec_scale_global_num_tokens,
    )
    from sglang.srt.utils import is_pin_memory_available

    forward_batch.can_run_decode_cuda_graph = batch.can_run_decode_cuda_graph
    forward_batch.is_extend_in_batch = batch.is_extend_in_batch
    forward_batch.dp_spec_prefill_coordination_applied = (
        batch.dp_spec_prefill_coordination_applied
    )
    device = torch.device(self.draft_model_runner.device)
    num_tokens = int(forward_batch.input_ids.numel())
    if self._num_token_non_padded is not None:
        self._num_token_non_padded.fill_(num_tokens)
        forward_batch.num_token_non_padded = self._num_token_non_padded
    forward_batch.num_token_non_padded_cpu = num_tokens
    if not self._dp_moe_sync or batch.global_num_tokens is None:
        return
    forward_batch.original_global_num_tokens_cpu = batch.global_num_tokens
    if batch.dp_spec_prefill_coordination_applied:
        gnt = batch.global_num_tokens
        gnt_logprob = batch.global_num_tokens_for_logprob
    else:
        gnt, gnt_logprob = spec_scale_global_num_tokens(
            self._draft_block_spec_info,
            batch.global_num_tokens,
            batch.global_num_tokens_for_logprob,
        )
    forward_batch.original_global_num_tokens_cpu = batch.global_num_tokens
    if (
        forward_batch.global_num_token_non_padded is None
        or forward_batch.global_num_token_non_padded_cpu != num_tokens
    ):
        nt = _make_num_token_non_padded(num_tokens, device)
        if nt is not None:
            forward_batch.global_num_token_non_padded = nt
        forward_batch.global_num_token_non_padded_cpu = num_tokens
    forward_batch.global_num_tokens_cpu = gnt
    forward_batch.global_num_tokens_for_logprob_cpu = gnt_logprob
    n1 = len(gnt)
    n2 = len(gnt_logprob)
    total = n1 + n2
    pin_memory = is_pin_memory_available(device)
    ring = getattr(self, "_hcu_gnt_ring", None)
    ring_cap = getattr(self, "_hcu_gnt_ring_cap", 0)
    if ring is None or ring_cap < total:
        ring = [
            torch.empty(total, dtype=torch.int64, pin_memory=pin_memory)
            for _ in range(4)
        ]
        self._hcu_gnt_ring = ring
        self._hcu_gnt_ring_cap = total
        self._hcu_gnt_ring_idx = 0
    slot = self._hcu_gnt_ring_idx % 4
    self._hcu_gnt_ring_idx = slot + 1
    cpu_buf = ring[slot][:total]
    cpu_buf[:n1] = torch.as_tensor(gnt, dtype=torch.int64)
    cpu_buf[n1:] = torch.as_tensor(gnt_logprob, dtype=torch.int64)
    gpu_buf = torch.empty(total, dtype=torch.int64, device=device)
    gpu_buf.copy_(cpu_buf, non_blocking=True)
    forward_batch.global_num_tokens_gpu = gpu_buf[:n1]
    forward_batch.global_num_tokens_for_logprob_gpu = gpu_buf[n1:]


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from hcu_sglang import eagle_sampling

    eagle_sampling.register_hooks()
    patch_broken_torchaudio_availability()
    from hcu_sglang.speculative_sampling import (
        around_can_use_sparse_target_sampling,
        around_sample_tree_target_tokens,
    )

    HookRegistry.register(
        "sglang.srt.speculative.dflash_utils._dflash_top_p_renorm_prob",
        around_dflash_top_p_renorm_prob,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_utils._can_use_sparse_uno_tree_target_sampling",
        around_can_use_sparse_target_sampling,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.uno_utils.sample_uno_tree_target_tokens",
        around_sample_tree_target_tokens,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.arg_groups.speculative_hook._handle_dspark",
        around_handle_dspark,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft_sampler."
        "DsparkDraftSampler.stage_sampling_params",
        around_inference_only,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_worker_v2."
        "DSparkWorkerV2.init_cuda_graphs",
        around_inference_only,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.speculative.dspark.dspark_draft_model."
        "_dequant_supported",
        around_dspark_dequant_supported,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_planner."
        "DSparkVerifyPlanner.__init__",
        before_dspark_verify_planner_init,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_common.prepare_for_draft",
        around_prepare_for_draft,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.batch_overlap.two_batch_overlap."
        "TboForwardBatchPreparer.filter_batch",
        around_tbo_filter_batch,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.spec_utils.commit_mamba_states_after_verify",
        commit_mamba_states_after_verify,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft."
        "_make_num_token_non_padded",
        around_make_num_token_non_padded,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft."
        "DraftBlockProposer._fill_dp_moe_sync_metadata",
        around_fill_dp_moe_sync_metadata,
        HookType.AROUND,
    )
