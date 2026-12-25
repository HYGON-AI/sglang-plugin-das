from __future__ import annotations

from copy import copy

_TARGET = "GlmLoopForConditionalGeneration"
_DRAFT = _TARGET + "NextN"


def _loop(config):
    return getattr(config, "model_type", None) in ("glm_loop", "glm_loop_text")


def around_dsa(original, config):
    if _loop(config):
        return (
            getattr(getattr(config, "text_config", config), "index_topk", None)
            is not None
        )
    return original(config)


def around_shapes(original, self):
    config = self.hf_config
    if not _loop(config):
        return original(self)
    compatible = copy(config)
    compatible.architectures = [
        "Glm5NextForConditionalGenerationNextN"
        if self.is_draft_model
        else "Glm5NextForConditionalGeneration"
    ]
    self.hf_config = compatible
    try:
        return original(self)
    finally:
        self.hf_config = config


def around_draft(original, self):
    if self.is_draft_model and _loop(self.hf_config):
        self.hf_config.architectures = [_DRAFT]
        self.hf_text_config.architectures = [_DRAFT]
        self.hf_text_config.num_nextn_predict_layers = 1
        self.hf_text_config.linear_attn_config = None
        return
    return original(self)


def around_mrope(original, q, k, *args, **kwargs):
    if q.ndim == k.ndim == 2:
        return original(q, k, *args, **kwargs)
    from hcu_sglang.models.glm_loop.rotary import triton_mrope_fused

    return triton_mrope_fused(q, k, *args, **kwargs)


def around_swiglu(original, y, limit):
    if limit is None:
        import torch.nn.functional as F

        gate, up = y.chunk(2, dim=-1)
        return F.silu(gate) * up
    return original(y, limit)


def after_dispatch(method, self, *args, **kwargs):
    if getattr(self, "loop_force_mla", False):
        from sglang.srt.models.deepseek_v2 import (
            AttnForwardMethod,
            resolve_rocm_forward_method,
        )

        if method in (
            AttnForwardMethod.MHA,
            AttnForwardMethod.MHA_ONE_SHOT,
            AttnForwardMethod.MHA_CHUNKED_KV,
            AttnForwardMethod.MHA_ROCM,
        ):
            return resolve_rocm_forward_method(AttnForwardMethod.MLA)
    return method


def around_modules(original, model):
    if not _loop(getattr(model, "config", None)) or not hasattr(
        model, "snapshot_shared_sources"
    ):
        yield from original(model)
        return
    model.snapshot_shared_sources()
    for module, method in original(model):
        if not getattr(module, "quantized_parameters_are_shared", False):
            yield module, method
    model.rebind_shared_parameters()


def after_processor(result, hf_config, model_config=None):
    if result is None and _loop(hf_config):
        from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor

        return Glm4vImageProcessor
    return result


def around_multimodal(original, model_architectures):
    return _TARGET in (model_architectures or ()) or original(model_architectures)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.models.glm_loop.config import GlmLoopConfig

    if GlmLoopConfig.model_type not in CONFIG_MAPPING:
        AutoConfig.register(GlmLoopConfig.model_type, GlmLoopConfig)
    HookRegistry.register(
        "sglang.srt.configs.model_config.is_deepseek_dsa", around_dsa, HookType.AROUND
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._derive_model_shapes",
        around_shapes,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._config_draft_model",
        around_draft,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.rotary_triton.triton_mrope_fused",
        around_mrope,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.glm5_next.swiglu_clamped", around_swiglu, HookType.AROUND
    )
    HookRegistry.register(
        "sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA.dispatch_attn_forward_method",
        after_dispatch,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.loader._modules_with_quant_method",
        around_modules,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
        after_processor,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.is_multimodal_model",
        around_multimodal,
        HookType.AROUND,
    )
