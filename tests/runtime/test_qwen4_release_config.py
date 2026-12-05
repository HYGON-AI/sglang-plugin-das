# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from hcu_sglang.models.qwen.config import around_parse, normalize_config


def test_qwen4_moe_alias_preserves_raw_config_and_records_family():
    raw = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256},
        "vision_config": {"model_type": "qwen4_vision"},
    }
    converted = normalize_config(raw)
    assert converted["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert converted["text_config"]["model_type"] == "qwen4_exp_text"
    assert converted["text_config"]["num_experts"] == 256
    assert converted["text_config"]["source_model_type"] == "qwen4_moe"
    assert raw["text_config"] == {"model_type": "qwen4_moe_text", "num_experts": 256}
    assert raw["vision_config"]["model_type"] == "qwen4_vision"


def test_non_qwen4_parser_delegates_effective_original(monkeypatch):
    from hcu_sglang.models.qwen import config

    calls = []
    def original(parser, model, trust_remote_code, revision=None, **kwargs):
        calls.append((model, trust_remote_code, revision, kwargs))
        return SimpleNamespace(model_type="different")

    monkeypatch.setattr(config.PretrainedConfig, "get_config_dict", lambda *a, **k: ({"model_type":"different"}, {}))
    result = around_parse(original, object(), "checkpoint", True, revision="abc", cache_dir="test")
    assert result.model_type == "different"
    assert calls == [("checkpoint", True, "abc", {"cache_dir":"test"})]
