# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU FA3 shared entry: the FP8 K/V descale contract belongs to MiniMax-M3 only."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from hcu_sglang.layers.attention import flashattention_interface as fa_interface
from hcu_sglang.utils import detection


ROOT = Path(__file__).resolve().parents[1]
E4M3 = torch.float8_e4m3fn


class _Wheel:
    """flash_attn wheel stand-in: records what the shared entry hands over."""

    def __init__(self):
        self.varlen_calls = []

    def flash_attn_varlen_func(self, **kwargs):
        self.varlen_calls.append(kwargs)
        return torch.zeros(1)

    @staticmethod
    def flash_attn_with_kvcache(**kwargs):
        return torch.zeros(1)

    @staticmethod
    def vllm_flash_attn_with_kvcache(**kwargs):
        return torch.zeros(1)


def _load_flashattention_backend():
    # A private module name: with sglang absent two of its imports are stubbed
    # below, and those stubs must not stay bound inside the cached module.
    stubs = {}
    try:
        importlib.util.find_spec("sglang.srt.plugins.hook_registry")
    except ImportError:
        registry = types.ModuleType("sglang.srt.plugins.hook_registry")
        registry.HookRegistry = type("HookRegistry", (), {"register": staticmethod(lambda *a, **k: None)})
        registry.HookType = type("HookType", (), {"AROUND": "around"})
        fused_rotary = types.ModuleType("hcu_sglang.models.fused_rotary")
        fused_rotary.has_fused_kv_store = lambda *args, **kwargs: False
        stubs = {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
            "sglang.srt.plugins.hook_registry": registry,
            "hcu_sglang.models.fused_rotary": fused_rotary,
        }
    spec = importlib.util.spec_from_file_location(
        "_hcu_fa_backend_under_test",
        ROOT / "hcu_sglang/layers/attention/flashattention_backend.py",
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class Fp8DescaleScopeTests(unittest.TestCase):
    def setUp(self):
        self.wheel = _Wheel()
        for patcher in (
            patch.dict(sys.modules, {"flash_attn": self.wheel}),
            patch.object(fa_interface, "_layout_enabled", return_value=False),
            patch.object(fa_interface, "_calibrated_fp8_kv", False),
            # gfx938: the wheel takes FP8 K/V without a cast
            patch.object(fa_interface, "is_native_fp8", side_effect=lambda dtype: dtype == E4M3),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def varlen(self, **descales):
        """One prefill-shaped call: FP8 E4M3 pool, packed q, two sequences."""
        fa_interface.flash_attn_with_kvcache(
            q=torch.zeros(4, 2, 8, dtype=E4M3),
            k_cache=torch.zeros(2, 4, 2, 8, dtype=E4M3),
            v_cache=torch.zeros(2, 4, 2, 8, dtype=E4M3),
            page_table=torch.tensor([[0], [1]], dtype=torch.int32),
            cache_seqlens=torch.tensor([2, 2], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            max_seqlen_q=2,
            softmax_scale=0.3536,
            causal=True,
            **descales,
        )
        return self.wheel.varlen_calls[-1]

    def test_unscaled_fp8_kv_varlen_hands_null_descales_to_the_wheel(self):
        # upstream makes K/V descales only when the layer carries a kv scale;
        # every unscaled FP8 KV model runs through here
        kwargs = self.varlen()
        self.assertIsNone(kwargs["q_descale"])
        self.assertIsNone(kwargs["k_descale"])
        self.assertIsNone(kwargs["v_descale"])

    def test_scaled_fp8_kv_varlen_forwards_the_caller_descales(self):
        k_descale = torch.full((2, 2), 0.5)
        v_descale = torch.full((2, 2), 0.25)
        kwargs = self.varlen(k_descale=k_descale, v_descale=v_descale)
        self.assertIsNone(kwargs["q_descale"])
        self.assertIs(kwargs["k_descale"], k_descale)
        self.assertIs(kwargs["v_descale"], v_descale)

    def test_calibrated_fp8_kv_varlen_requires_kv_descales(self):
        fa_interface.enable_calibrated_fp8_kv()
        with self.assertRaisesRegex(RuntimeError, "requires calibrated K/V descales"):
            self.varlen()

    def test_calibrated_fp8_kv_varlen_synthesizes_the_unit_q_descale(self):
        fa_interface.enable_calibrated_fp8_kv()
        k_descale = torch.full((2, 2), 0.5)
        kwargs = self.varlen(k_descale=k_descale, v_descale=torch.full((2, 2), 0.25))
        torch.testing.assert_close(kwargs["q_descale"], torch.ones_like(k_descale))


class BackendCalibrationScopeTests(unittest.TestCase):
    def setUp(self):
        self.fa_backend = _load_flashattention_backend()
        mha_pool = types.ModuleType("hcu_sglang.mem_cache.hcu_mha_pool")
        mha_pool._layout_enabled = lambda: False
        for patcher in (
            patch.dict(sys.modules, {"hcu_sglang.mem_cache.hcu_mha_pool": mha_pool}),
            patch.object(self.fa_backend, "is_hcu", return_value=True),
            patch.object(detection, "get_gcn_arch", return_value="gfx938:gfx938"),
            patch.object(fa_interface, "_calibrated_fp8_kv", False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def init_backend(self, architecture, **attrs):
        backend = types.SimpleNamespace(
            page_size=128,
            fa_impl_ver=3,
            kv_cache_dtype_str="fp8_e4m3",
            use_mla=False,
            **attrs,
        )
        model_runner = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(architectures=[architecture])
            )
        )
        self.fa_backend.around_init(lambda backend, *args, **kwargs: None, backend, model_runner)
        return backend

    def test_m3_backend_enables_the_calibrated_contract(self):
        backend = self.init_backend("MiniMaxM3SparseForCausalLM")
        self.assertTrue(backend._hcu_m3_calibrated_fp8_kv)
        self.assertTrue(fa_interface._calibrated_fp8_kv)

    def test_other_fp8_kv_backend_leaves_the_shared_entry_alone(self):
        for architecture in ("Qwen3ForCausalLM", "Qwen3_5ForCausalLM"):
            with self.subTest(architecture=architecture):
                backend = self.init_backend(architecture)
                self.assertFalse(backend._hcu_m3_calibrated_fp8_kv)
                self.assertFalse(fa_interface._calibrated_fp8_kv)

    def test_contract_stays_enabled_for_the_rest_of_the_process(self):
        fa_interface.enable_calibrated_fp8_kv()
        self.init_backend("Qwen3ForCausalLM")
        self.assertTrue(fa_interface._calibrated_fp8_kv)


if __name__ == "__main__":
    unittest.main()
