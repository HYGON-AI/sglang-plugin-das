# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Load released Qwen4 checkpoint configs on the v0.5.22 model API."""
from copy import deepcopy

from transformers import AutoConfig, PretrainedConfig

from sglang.srt.configs.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)

_ARCHITECTURES = {
    "Qwen4ForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}
_MODEL_TYPES = {"qwen4", "qwen4_moe"}


def normalize_config(raw):
    model_type = raw.get("model_type")
    if model_type not in _MODEL_TYPES:
        return None

    config = deepcopy(raw)
    config["model_type"] = Qwen4ExpConfig.model_type
    config["architectures"] = [
        _ARCHITECTURES.get(arch, arch) for arch in config.get("architectures") or []
    ]
    text = config.get("text_config")
    if isinstance(text, dict):
        text["model_type"] = Qwen4ExpTextConfig.model_type
    else:
        text = config
    text["source_model_type"] = model_type
    if model_type == "qwen4" and not text.get("num_experts"):
        text["num_experts"] = None
    vision = config.get("vision_config")
    if isinstance(vision, dict):
        vision["model_type"] = Qwen4ExpVisionConfig.model_type
    return config


class _Qwen4ConfigAlias(Qwen4ExpConfig):
    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        raw = {**config_dict, "model_type": cls.model_type}
        return Qwen4ExpConfig.from_dict(normalize_config(raw), **kwargs)


class Qwen4Config(_Qwen4ConfigAlias):
    model_type = "qwen4"


class Qwen4MoeConfig(_Qwen4ConfigAlias):
    model_type = "qwen4_moe"


def around_parse(original, self, model, trust_remote_code, revision=None, **kwargs):
    from sglang.srt.utils.hf_transformers.common import get_hf_text_config

    raw, _ = PretrainedConfig.get_config_dict(model, revision=revision, **kwargs)
    normalized = normalize_config(raw)
    if normalized is None:
        return original(self, model, trust_remote_code, revision=revision, **kwargs)

    config = Qwen4ExpConfig.from_dict(normalized)
    config._name_or_path = str(model)
    text = get_hf_text_config(config)
    if isinstance(model, str) and text is not None:
        values = text if isinstance(text, dict) else vars(text)
        for key, value in values.items():
            if not hasattr(config, key) and value is not None:
                setattr(config, key, value)
    return config


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for cls in (Qwen4Config, Qwen4MoeConfig):
        AutoConfig.register(cls.model_type, cls, exist_ok=True)
    HookRegistry.register(
        "sglang.srt.utils.hf_transformers.config.HfModelConfigParser.parse",
        around_parse,
        HookType.AROUND,
    )
