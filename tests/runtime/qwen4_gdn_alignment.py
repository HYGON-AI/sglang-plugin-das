# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.models.qwen import gdn_alignment, qwen4_exp
from sglang.srt.models import qwen3_5
from sglang.srt.plugins.hook_registry import HookRegistry

GDN = qwen3_5.Qwen3_5GatedDeltaNet
ENV = "SGLANG_QWEN4_ALIGN_GDN_IN_PROJ"
pytestmark = pytest.mark.skipif(
    os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") != "1"
    or not torch.cuda.is_available()
    or gdn_alignment.get_gcn_arch(0).split(":")[0] != "gfx938"
    or qwen3_5._use_aiter,
    reason="Requires gfx938 and the Qwen4 BF16 packed projection path",
)


def linear(rows):
    return NS(
        weight=torch.nn.Parameter(torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)),
        bias=None,
        quant_method=qwen3_5.UnquantizedLinearMethod(),
    )


def check_projection(x, weight, *outputs):
    reference = torch.nn.functional.linear(x.float(), weight.float()).split((12288, 64), dim=-1)
    for pair in outputs:
        for out, ref in zip(pair, reference):
            assert out.dtype == torch.bfloat16
            torch.testing.assert_close(out.float(), ref, rtol=0.004, atol=2e-4)


def test_packed_projection(monkeypatch):
    register_envs()
    records = []
    monkeypatch.setattr(HookRegistry, "register", lambda *args: records.append(args))
    monkeypatch.setattr(qwen3_5, "get_lora", lambda: NS(enable_lora=False, lora_paths=None))
    monkeypatch.delenv(ENV, raising=False)
    qwen4_exp.register_hooks()
    assert not any(fn in (gdn_alignment.finalize, gdn_alignment.project) for _, fn, *_ in records)
    records.clear()
    monkeypatch.setenv(ENV, "1")
    qwen4_exp.register_hooks()
    original = GDN._forward_input_proj
    for fn in (gdn_alignment.finalize, gdn_alignment.project):
        target, _, kind = next(entry for entry in records if entry[1] is fn)
        name = target.rsplit(".", 1)[1]
        monkeypatch.setattr(GDN, name, getattr(GDN, name))
        HookRegistry._apply_target(target, [(kind, fn, None)])

    layer = NS(
        config=NS(model_type="qwen4_exp_text"),
        attn_tp_size=1,
        _fused_in_proj_weight=None,
        _fused_in_proj_scale=None,
        in_proj_qkvz=linear(12288),
        in_proj_ba=linear(64),
    )
    weight = torch.cat([layer.in_proj_qkvz.weight.data, layer.in_proj_ba.weight.data])
    GDN.finalize_fused_in_proj(layer)
    padded = layer._fused_in_proj_weight
    assert padded.shape == (12800, 2048)
    assert torch.equal(padded[:12352], weight)
    assert not torch.count_nonzero(padded[12352:])
    assert layer.in_proj_qkvz.weight.data_ptr() == padded.data_ptr()
    assert layer.in_proj_ba.weight.data_ptr() == padded[12288:].data_ptr()
    assert layer.in_proj_ba.weight.shape == (64, 2048)
    GDN.finalize_fused_in_proj(layer)
    assert layer._fused_in_proj_weight is padded

    baseline = NS(_fused_in_proj_weight=weight, _fused_in_proj_qkvz_width=12288)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (1, 4, 48, 160):
            x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
            expected = original(baseline, x)
            actual = GDN._forward_input_proj(layer, x)
            check_projection(x, weight, actual, expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = GDN._forward_input_proj(layer, x)
            x.normal_()
            graph.replay()
            check_projection(x, weight, replay, original(baseline, x))
            torch.testing.assert_close(replay, GDN._forward_input_proj(layer, x), rtol=0, atol=0)
