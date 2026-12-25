from copy import copy

_ARCH = "HYV4FlashForConditionalGeneration"


def _flash(config):
    return getattr(config, "model_type", None) in ("hy_v4_flash", "hy_v4_flash_text")


def after_dsa(result, config):
    return result or _flash(config)


def after_multimodal(result, model_architectures):
    return result or _ARCH in (model_architectures or ())


def after_processor(result, hf_config, model_config=None):
    if result is None and _flash(hf_config):
        from hcu_sglang.models.hy4_flash.processor import HYV4FlashMultimodalProcessor

        return HYV4FlashMultimodalProcessor
    return result


def around_shapes(original, self):
    config = self.hf_config
    if not _flash(config):
        return original(self)
    compatible = copy(config)
    compatible.architectures = ["HYV4ForCausalLM"]
    self.hf_config = compatible
    try:
        return original(self)
    finally:
        self.hf_config = config


def after_size(result, self, kvc, *args, **kwargs):
    config = kvc.model_config
    if _flash(config.hf_config):
        text = config.hf_text_config
        count = sum(kind != "sliding_attention" for kind in text.layer_types)
        return result + count * text.index_head_dim * 2 + 12
    return result


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.models.hy4_flash.config import HYV4FlashConfig
    from hcu_sglang.models.hy4_flash import weights

    if HYV4FlashConfig.model_type not in CONFIG_MAPPING:
        AutoConfig.register(HYV4FlashConfig.model_type, HYV4FlashConfig)
    HookRegistry.register(
        "sglang.srt.configs.model_config.is_deepseek_dsa", after_dsa, HookType.AFTER
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._derive_model_shapes",
        around_shapes,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.is_multimodal_model",
        after_multimodal,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
        after_processor,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator._compute_cell_size",
        after_size,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.loader.DefaultModelLoader._get_weights_iterator",
        weights.around_iterator,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.weight_utils.safetensors_weights_iterator",
        weights.around_safetensors,
        HookType.AROUND,
    )

    HookRegistry.register(
        "sglang.srt.model_loader.weight_utils.buffered_multi_thread_safetensors_weights_iterator",
        weights.around_buffered,
        HookType.AROUND,
    )
