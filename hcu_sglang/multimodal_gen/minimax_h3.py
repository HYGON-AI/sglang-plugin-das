"""MiniMax-H3 HCU backend selection and QK-Norm compatibility."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)
_loading_args = ContextVar("hcu_minimax_h3_loading_args", default=None)
_fp32_modulation = ContextVar("hcu_minimax_h3_fp32_modulation", default=False)


def around_transformer_load(original, loader, component_model_path, server_args, *args, **kwargs):
    token = _loading_args.set(server_args)
    try:
        return original(loader, component_model_path, server_args, *args, **kwargs)
    finally:
        _loading_args.reset(token)


def around_inspect_checkpoint(original, paths):
    args = _loading_args.get()
    if args is not None and is_hcu():
        from hcu_sglang.multimodal_gen.minimax_h3_quant import inspect_quant_checkpoint

        info = inspect_quant_checkpoint(paths, str(args.model_variant or "fl2va"))
        if info is not None:
            config, diffusers_layout, curve_shape = info
            config._hcu_diffusers_layout = diffusers_layout
            return curve_shape, config
    return original(paths)


def around_resolve_checkpoint_quantization(original, markers, *args, **kwargs):
    if getattr(markers, "_hcu_diffusers_layout", None) is not None:
        return markers
    return original(markers, *args, **kwargs)


def around_resolve_load_spec(original, *args, **kwargs):
    config = kwargs.get("checkpoint_quant_config")
    layout = getattr(config, "_hcu_diffusers_layout", None)
    if layout is not None:
        if kwargs["server_args"].should_use_fsdp_for_component(kwargs["component_name"]):
            raise ValueError("MiniMax-H3 INT8/FP8 supports TP/SP, not FSDP inference")
        kwargs["arch_config"].checkpoint_uses_diffusers_layout = layout
    return original(*args, **kwargs)


def around_quantized_block_init(original, layer, arch, quant_config, *args, **kwargs):
    result = original(layer, arch, quant_config, *args, **kwargs)
    layer._hcu_fp32_modulation = (
        getattr(quant_config, "_hcu_diffusers_layout", None) is not None
        and quant_config.compressed_adaln
        and quant_config.fused
        and arch.adaln_curve_grid is not None
    )
    return result


def around_quantized_block_forward(original, layer, *args, **kwargs):
    token = _fp32_modulation.set(getattr(layer, "_hcu_fp32_modulation", False))
    try:
        return original(layer, *args, **kwargs)
    finally:
        _fp32_modulation.reset(token)


def around_modulate_scale_shift(original, x, shift, scale, indices, *, dtype):
    if _fp32_modulation.get():
        from hcu_sglang.multimodal_gen.minimax_h3_quant import affine, supports_fp32_modulation

        if supports_fp32_modulation(x, (shift, scale), indices, dtype=dtype):
            return affine(x, shift, scale, indices)
    return original(x, shift, scale, indices, dtype=dtype)


def around_modulate_gate(original, x, gate, other, indices, *, dtype, allow_inplace=True):
    if _fp32_modulation.get():
        from hcu_sglang.multimodal_gen.minimax_h3_quant import (
            gate as fused_gate,
            supports_fp32_modulation,
        )

        if supports_fp32_modulation(x, (gate,), indices, dtype=dtype, other=other):
            return fused_gate(x, gate, other, indices)
    return original(x, gate, other, indices, dtype=dtype, allow_inplace=allow_inplace)


def after_adjust_attention_backend(result: Any, server_args: Any) -> Any:
    if not is_hcu() or server_args.attention_backend != "fa":
        return result

    from sglang.multimodal_gen.runtime.server_args.server_args import Backend

    if (
        server_args.backend == Backend.DIFFUSERS
        or type(server_args.pipeline_config).__name__ != "MiniMaxH3PipelineConfig"
    ):
        return result

    defaults = {"text_encoder": "torch_sdpa", "transformer": "fa"}
    for component, backend in defaults.items():
        if component not in server_args.component_attention_backends:
            server_args.component_attention_backends[component] = backend
            logger.info(
                "Automatically set MiniMax-H3 HCU %s attention backend to %s",
                component,
                backend,
            )
    return result


def around_apply_qk_norm(
    original: Callable[..., Any], q, k, q_norm, k_norm, head_dim: int
):
    if not is_hcu():
        return original(q, k, q_norm, k_norm, head_dim)
    return q_norm(q), k_norm(k)


def after_post_load_weights(result: Any, model: Any) -> Any:
    if is_hcu():
        model._resolve_attention_backend_once()
    return result


@lru_cache(maxsize=1)
def _minimax_h3_rotary():
    import torch

    rotary = getattr(torch.ops.sgl_kernel, "minimax_h3_rotary_embedding", None)
    if rotary is not None:
        return rotary
    try:
        from sgl_kernel import minimax_h3_rotary_embedding
    except ImportError:
        from torch.utils.cpp_extension import load

        return load(
            name="hcu_minimax_h3_rope",
            sources=[str(Path(__file__).with_name("csrc") / "minimax_h3_rope.cu")],
            extra_cuda_cflags=["-O3"],
        ).minimax_h3_rotary_embedding
    return minimax_h3_rotary_embedding


def around_apply_rope_qk(original, q, k, cos_sin_cache, positions):
    if not is_hcu() or not q.is_cuda:
        return original(q, k, cos_sin_cache, positions)
    if q.shape[0] == 0:
        return q, k
    _minimax_h3_rotary()(
        positions, q.view(q.shape[0], -1), k.view(k.shape[0], -1),
        q.shape[-1], cos_sin_cache, True,
    )
    return q, k


def around_vae_apply_rotary_pos_emb_qk(original, query, key, rotary_pos_emb):
    if not is_hcu() or not query.is_cuda or len(rotary_pos_emb) != 4:
        return original(query, key, rotary_pos_emb)
    import torch

    _, _, cache, positions = rotary_pos_emb
    if (
        query.ndim != 4 or query.shape[0] != 1 or query.shape[1] == 0
        or query.shape != key.shape or query.dtype != key.dtype
        or query.device != key.device or query.dtype not in (torch.float16, torch.bfloat16)
        or cache.device != query.device or cache.dtype != query.dtype
        or cache.ndim != 2 or cache.shape[0] != query.shape[1]
        or not 0 < cache.shape[1] <= query.shape[-1] or cache.shape[1] % 2
        or positions.device != query.device or positions.dtype != torch.int64
        or positions.shape != (query.shape[1],) or torch.compiler.is_compiling()
    ):
        return original(query, key, rotary_pos_emb)
    query, key = query.contiguous(), key.contiguous()
    _minimax_h3_rotary()(
        positions.contiguous(), query[0].flatten(1), key[0].flatten(1),
        query.shape[-1], cache.contiguous(), True,
    )
    return query, key


def around_denoising_full_loop(original, stage, batch, server_args):
    if not is_hcu():
        return original(stage, batch, server_args)

    from sglang.multimodal_gen.runtime.layers.usp import _A2A_STAGING_BUFFERS
    from sglang.multimodal_gen.runtime.platforms import current_platform

    try:
        return original(stage, batch, server_args)
    finally:
        if _A2A_STAGING_BUFFERS:
            import torch

            device = current_platform.get_local_torch_device()
            if device.type == "cuda":
                index = device.index if device.index is not None else torch.cuda.current_device()
                for key in tuple(_A2A_STAGING_BUFFERS):
                    if key[2] == index:
                        _A2A_STAGING_BUFFERS.pop(key, None)


def register_hooks(registry=None) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry

    from hcu_sglang.multimodal_gen import minimax_h3_vae

    loader = "sglang.multimodal_gen.runtime.loader."
    model = "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
    for target, hook in (
        (loader + "component_loaders.transformer_loader.TransformerLoader.load_customized", around_transformer_load),
        (loader + "minimax_h3_weights.inspect_minimax_h3_safetensors", around_inspect_checkpoint),
        (loader + "minimax_h3_weights.resolve_minimax_h3_checkpoint_quantization", around_resolve_checkpoint_quantization),
        (loader + "transformer_load_utils.resolve_transformer_quant_load_spec", around_resolve_load_spec),
        (model + "MiniMaxH3DiTBlock.__init__", around_quantized_block_init),
        (model + "MiniMaxH3FinalLayer.__init__", around_quantized_block_init),
        (model + "MiniMaxH3DiTBlock.forward", around_quantized_block_forward),
        (model + "MiniMaxH3FinalLayer.forward", around_quantized_block_forward),
        (model + "_modulate_scale_shift", around_modulate_scale_shift),
        (model + "_modulate_gate", around_modulate_gate),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)

    HookRegistry.register(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
        "minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._run_full_loop",
        around_denoising_full_loop,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.processor."
        "VAEProcessor.convert_numpy_to_tensor",
        minimax_h3_vae.around_convert_numpy_to_tensor,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae."
        "AutoencoderKL.setup_forward",
        minimax_h3_vae.around_setup_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_rope_qk",
        around_apply_rope_qk,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.vit_utils."
        "apply_rotary_pos_emb_qk",
        around_vae_apply_rotary_pos_emb_qk,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.server_args.server_args."
        "ServerArgs._adjust_attention_backend",
        after_adjust_attention_backend,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_qk_norm",
        around_apply_qk_norm,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "MiniMaxH3DiTModel.post_load_weights",
        after_post_load_weights,
        HookType.AFTER,
    )
