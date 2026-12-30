# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang import serving_tokenize


class _Tok:
    def __init__(self, value):
        self.model_max_length = value


class ServingTokenizeClampTests(unittest.TestCase):
    def test_clamps_sentinel_on_outer_and_inner_tokenizer(self):
        inner = _Tok(10**30)
        outer = SimpleNamespace(model_max_length=10**30, tokenizer=inner)
        serving_tokenize.clamp_model_max_length(outer, 1048576)
        self.assertEqual(outer.model_max_length, 1048576)
        self.assertEqual(inner.model_max_length, 1048576)

    def test_keeps_valid_length_and_uses_int64_fallback(self):
        tok = _Tok(4096)
        serving_tokenize.clamp_model_max_length(tok, 1048576)
        self.assertEqual(tok.model_max_length, 4096)
        tok2 = _Tok(-1)
        serving_tokenize.clamp_model_max_length(tok2, None)
        self.assertEqual(tok2.model_max_length, (1 << 63) - 1)

    def test_around_tokenize_init_uses_model_context(self):
        manager = SimpleNamespace(
            tokenizer=_Tok(10**30), model_config=SimpleNamespace(context_len=8192)
        )
        server = SimpleNamespace(tokenizer_manager=manager)

        def original(self):
            return "ok"

        self.assertEqual(serving_tokenize.around_tokenize_init(original, server), "ok")
        self.assertEqual(manager.tokenizer.model_max_length, 8192)


class SituDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang.layers.moe import deepep_fp8
        except Exception as exc:
            raise unittest.SkipTest(f"deepep_fp8 unavailable: {exc}")
        cls.mod = deepep_fp8

    def _layer(self, activation, alpha, clamp_limit):
        import torch
        from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE

        config = SimpleNamespace(
            activation=activation,
            gemm1_alpha=alpha,
            gemm1_clamp_limit=clamp_limit,
            local_shared_experts_without_dispatch=False,
        )
        scheme = type("CompressedTensorsW8A8Fp8MoE", (), {})()
        scheme.weight_quant = SimpleNamespace(
            strategy=self.mod.QuantizationStrategy.CHANNEL
        )
        layer = object.__new__(DeepEPMoE)
        torch.nn.Module.__init__(layer)
        layer.scheme = scheme
        layer.moe_runner_config = config
        return layer

    def test_situ_channel_fp8_uses_hcu_deepep_path(self):
        mod = self.mod
        layer = self._layer("situ", 4.0, 25.0)
        with patch.object(mod, "_is_hcu", True), patch.object(
            mod, "_hcu_legacy_channel_fp8_deepep_enabled", return_value=True
        ):
            self.assertTrue(mod._use_hcu_legacy_channel_fp8_deepep(layer))
            # MiniMax-M3 SwiGLU-OAI experts ("silu" carrying the gemm1 betas)
            # take the same kernels; SiTU without both betas stays off the path.
            self.assertTrue(
                mod._use_hcu_legacy_channel_fp8_deepep(self._layer("silu", 4.0, 25.0))
            )
            self.assertFalse(
                mod._use_hcu_legacy_channel_fp8_deepep(self._layer("situ", None, None))
            )
            self.assertFalse(
                mod._use_hcu_legacy_channel_fp8_deepep(self._layer("situ", 4.0, None))
            )
            self.assertEqual(mod._situ_beta_pair(layer), (4.0, 25.0))

    def test_situ_beta_pair_requires_both_betas(self):
        with self.assertRaises(RuntimeError):
            self.mod._situ_beta_pair(self._layer("situ", None, 25.0))

    def test_missing_lightop_situ_ops_reports_error(self):
        with patch.object(self.mod, "fuse_situ_mul_fp8_quant", None), patch.object(
            self.mod, "fuse_situ_mul_fp8_quant_ep", None
        ):
            with self.assertRaises(RuntimeError):
                self.mod._require_situ_fp8_ops()


if __name__ == "__main__":
    unittest.main()
