# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_sglang.multimodal_gen import minimax_h3_int8_gemm as gemm

BACKEND = "SGLANG_MINIMAX_H3_INT8_GEMM_BACKEND"
WHOLE = "SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM_WHOLE"
requires_humming = pytest.mark.skipif(
    os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") != "1"
    or torch.version.hip is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936",
    reason="Requires gfx936 and Humming",
)


def test_backend(monkeypatch):
    monkeypatch.delenv(BACKEND, raising=False)
    with patch.object(gemm, "_humming") as load:
        assert gemm.try_int8_gemm(None, None, None, None) is None
        load.assert_not_called()
    monkeypatch.setenv(BACKEND, "typo")
    with pytest.raises(ValueError, match=BACKEND):
        gemm.whole_int8_gemm_enabled(None)


@pytest.mark.parametrize("backend", ["legacy", "humming"])
def test_legacy_whole_gate(monkeypatch, backend):
    monkeypatch.setenv(BACKEND, backend)
    with patch.object(gemm, "_eligible", return_value=False), patch.object(
        gemm.legacy, "lightop_gemm_enabled", return_value=True
    ):
        monkeypatch.delenv(WHOLE, raising=False)
        assert not gemm.whole_int8_gemm_enabled(None)
        monkeypatch.setenv(WHOLE, "1")
        assert gemm.whole_int8_gemm_enabled(None)


@requires_humming
@pytest.mark.parametrize("rows", [1, 15, 16, 17, 4095, 4096, 4097])
@pytest.mark.parametrize("whole", ["0", "1"])
def test_linear(monkeypatch, rows, whole):
    pytest.importorskip("humming")
    from hcu_sglang.multimodal_gen import minimax_h3_quant as quant

    monkeypatch.setenv(BACKEND, "humming")
    monkeypatch.setenv(WHOLE, whole)
    monkeypatch.setenv("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM", "0")
    x = torch.randn((rows, 128), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    w = torch.randint(-127, 128, (256, 128), device="cuda", dtype=torch.int8)
    sw = torch.rand(256, device="cuda")
    lib = gemm._humming()
    with torch.inference_mode(), patch.object(lib, "hip_w8a8_gemm", wraps=lib.hip_w8a8_gemm) as op:
        actual = quant.linear(x, w, sw)
        assert op.call_count == 1
        q, sx = quant.quant_rows(x)
        acc = torch._int_mm(q, w.T)
        assert all(call.kwargs["input_scale_first"] is True for call in op.call_args_list)
        expected = ((acc.float() * sx) * sw)[:rows].bfloat16()
        assert torch.equal(actual, expected)


@requires_humming
def test_fallback_and_failure(monkeypatch):
    pytest.importorskip("humming")
    monkeypatch.setenv(BACKEND, "humming")
    q = torch.ones((32, 128), device="cuda", dtype=torch.int8)
    w = torch.ones((256, 128), device="cuda", dtype=torch.int8)
    sx = torch.ones((32, 1), device="cuda")
    sw = torch.ones(256, device="cuda")
    with torch.inference_mode(), patch.object(gemm.legacy, "try_lightop_gemm") as fallback:
        for args in [(q, w, sx, sw, sw), (q, w, sx.half(), sw), (q, w.T, sx, sw)]:
            assert gemm.try_int8_gemm(*args) is fallback.return_value
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            assert gemm.try_int8_gemm(q, w, sx, sw) is fallback.return_value
        assert fallback.call_count == 4
        with patch.object(gemm._humming(), "hip_w8a8_gemm", side_effect=RuntimeError("kernel")):
            with pytest.raises(RuntimeError, match="kernel"):
                gemm.try_int8_gemm(q, w, sx, sw)
        with patch.object(gemm._humming(), "hip_w8a8_gemm", return_value=q):
            with pytest.raises(RuntimeError, match="invalid"):
                gemm.try_int8_gemm(q, w, sx, sw)


@requires_humming
def test_old_humming_falls_back_before_prepack(monkeypatch):
    ops = pytest.importorskip("humming.ops")
    monkeypatch.setenv(BACKEND, "humming")
    monkeypatch.delenv(WHOLE, raising=False)
    w = torch.ones((256, 128), device="cuda", dtype=torch.int8)
    layer = SimpleNamespace(weight=w, bias=None)
    old = SimpleNamespace(hip_w8a8_gemm=lambda q, w, sx, sw: None)
    gemm._humming.cache_clear()
    try:
        with patch.object(ops, "hip_w8a8", old, create=True), torch.inference_mode():
            gemm.prepack_layer(layer)
            assert layer.weight is w
            with patch.object(gemm.legacy, "try_lightop_gemm") as fallback:
                assert gemm.try_int8_gemm(w, w, None, None) is fallback.return_value
    finally:
        gemm._humming.cache_clear()


@requires_humming
def test_n32_only_width_skips_humming(monkeypatch):
    monkeypatch.setenv(BACKEND, "humming")
    w = torch.ones((96, 128), device="cuda", dtype=torch.int8)
    with torch.inference_mode(), patch.object(gemm, "_humming") as load:
        assert not gemm._eligible_weight(w)
        load.assert_not_called()


def test_builtin_schedules(monkeypatch):
    monkeypatch.delenv("HUMMING_TUNE_CONFIG", raising=False)
    props = SimpleNamespace(gcnArchName="gfx936:sramecc+", multi_processor_count=80)
    with patch.object(torch.cuda, "get_device_properties", return_value=props):
        for m, expected in ((4784, (35, 14, 22, 22)), (38272, (33, 33, 22, 22))):
            shapes = ((28672, 5376), (21504, 5376), (5376, 14336), (5376, 7168))
            assert tuple(gemm._schedule_id(0, m, n, k) for n, k in shapes) == expected
        assert gemm._schedule_id(0, 4096, 21504, 5376) == 0
        assert gemm._schedule_id(0, 4784, 21504, 128) == 0
        props.multi_processor_count = 72
        assert gemm._schedule_id(0, 4784, 21504, 5376) == 0
        props.multi_processor_count = 80
        props.gcnArchName = "gfx938"
        assert gemm._schedule_id(0, 4784, 21504, 5376) == 0
        props.gcnArchName = "gfx936"
        monkeypatch.setenv("HUMMING_TUNE_CONFIG", "custom.json")
        assert gemm._schedule_id(0, 4784, 21504, 5376) == 0
