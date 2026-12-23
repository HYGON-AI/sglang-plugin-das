# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from hcu_sglang.environ import register_envs
from sglang.srt.environ import envs
register_envs()

from hcu_sglang.models.deepseek.current_v4.flat_kv_dequant import (
    configure_bf16_decode_gather,
)
from hcu_sglang.models.deepseek.current_v4.hcu_backend import lightop_indexer


class _Pool:
    is_bf16_attention_kv_cache = False
    kv_layout = None


class _ModelConfig:
    def __init__(self):
        self.hf_text_config = types.SimpleNamespace(model_type="deepseek_v41")
        self.hf_quant_config = {"quant_method": "compressed-tensors"}


class _Backend:
    def __init__(self):
        self.token_to_kv_pool = _Pool()
        self.model_runner = types.SimpleNamespace(model_config=_ModelConfig())
        self._dsv4_compact_gather_enabled = True


class TestDsv41DualBackends(unittest.TestCase):
    def setUp(self):
        lightop_indexer._fp4_paged_logits_backend.cache_clear()
        lightop_indexer._deepgemm_module.cache_clear()
        lightop_indexer._lightop_modules.cache_clear()
        lightop_indexer.lightop_paged_indexer_available.cache_clear()
        lightop_indexer.lightop_paired_rows_available.cache_clear()

    def tearDown(self):
        lightop_indexer._fp4_paged_logits_backend.cache_clear()
        lightop_indexer._deepgemm_module.cache_clear()
        lightop_indexer._lightop_modules.cache_clear()
        lightop_indexer.lightop_paged_indexer_available.cache_clear()
        lightop_indexer.lightop_paired_rows_available.cache_clear()

    def test_fp4_backend_defaults_and_validation(self):
        self.assertEqual(envs.SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND.get(), "lightop")
        with patch.dict(os.environ, {"SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND": "deepgemm"}):
            self.assertEqual(lightop_indexer._fp4_paged_logits_backend(), "deepgemm")
        lightop_indexer._fp4_paged_logits_backend.cache_clear()
        with patch.dict(os.environ, {"SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND": "invalid"}):
            with self.assertRaises(ValueError):
                lightop_indexer._fp4_paged_logits_backend()

    def test_fp4_backend_routing_deepgemm(self):
        fake_dg = types.SimpleNamespace(
            PAGED_MQA_LOGITS_FP4_ABI=3,
            PAGED_MQA_LOGITS_FP4_MAX_SCHEDULE_ROWS=16384,
            paged_mqa_logits_fp4=MagicMock(return_value="dg_out"),
            get_paged_mqa_logits_fp4_metadata=MagicMock(return_value="dg_sched"),
        )
        fake_lo_op = types.SimpleNamespace(
            paged_mqa_logits_fp4=MagicMock(return_value="lo_out"),
            get_paged_mqa_logits_metadata=MagicMock(),
            dsv41_candidate_block_table=MagicMock(),
        )
        fake_lo_attn = types.SimpleNamespace(PAGED_MQA_LOGITS_FP4_ABI=3)
        with (
            patch.dict(os.environ, {"SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND": "deepgemm"}),
            patch.object(lightop_indexer, "_is_hcu", True),
            patch.object(lightop_indexer, "_deepgemm_module", return_value=fake_dg),
            patch.object(lightop_indexer, "_lightop_modules", return_value=(fake_lo_op, fake_lo_attn)),
            patch.object(lightop_indexer, "_num_cus", return_value=64),
        ):
            self.assertTrue(lightop_indexer.lightop_paged_indexer_available())
            self.assertTrue(lightop_indexer.lightop_paired_rows_available())
            self.assertTrue(lightop_indexer.schedule_rows_supported(32, 1))
            import torch
            t = torch.zeros(32, dtype=torch.int32)
            out = lightop_indexer.paged_mqa_logits_fp4((t, t), t, t, t, t, None, 128, 64, 6)
            self.assertEqual(out, "dg_out")
            fake_dg.paged_mqa_logits_fp4.assert_called_once()
            fake_lo_op.paged_mqa_logits_fp4.assert_not_called()

    def test_gather_backend_aiter_and_invalid(self):
        fake_aiter = types.SimpleNamespace(
            dsv4_gather_upconvert_compact_k_cache_paged=MagicMock(),
        )
        fake_ops_pkg = types.SimpleNamespace(dsv4_gather_upconvert=fake_aiter)
        backend = _Backend()
        with (
            patch.dict(os.environ, {"SGLANG_DSV4_HCU_BF16_GATHER_BACKEND": "aiter"}),
            patch.dict(sys.modules, {"aiter.ops": fake_ops_pkg, "aiter.ops.dsv4_gather_upconvert": fake_aiter}),
            self.assertNoLogs("hcu_sglang.models.deepseek.current_v4.flat_kv_dequant", level="WARNING"),
        ):
            configure_bf16_decode_gather(backend, True)
        self.assertEqual(backend._dsv4_bf16_gather_backend, "aiter")
        self.assertIs(backend._dsv4_lightop_kvcache_op, fake_aiter)
        self.assertFalse(backend._dsv4_bf16_gather_dedup)
        self.assertIs(
            backend._dsv4_compact_gather_fn,
            fake_aiter.dsv4_gather_upconvert_compact_k_cache_paged,
        )

        missing_compact = types.SimpleNamespace()
        missing_pkg = types.SimpleNamespace(dsv4_gather_upconvert=missing_compact)
        with (
            patch.dict(os.environ, {"SGLANG_DSV4_HCU_BF16_GATHER_BACKEND": "aiter"}),
            patch.dict(sys.modules, {"aiter.ops": missing_pkg, "aiter.ops.dsv4_gather_upconvert": missing_compact}),
        ):
            with self.assertRaises(RuntimeError):
                configure_bf16_decode_gather(_Backend(), True)

        with (
            patch.dict(
                os.environ,
                {
                    "SGLANG_DSV4_HCU_BF16_GATHER_BACKEND": "aiter",
                    "SGLANG_DSV4_HCU_BF16_GATHER_DEDUP": "1",
                },
            ),
            patch.dict(sys.modules, {"aiter.ops": fake_ops_pkg, "aiter.ops.dsv4_gather_upconvert": fake_aiter}),
        ):
            with self.assertRaises(RuntimeError):
                configure_bf16_decode_gather(_Backend(), True)

        backend_bad = _Backend()
        with patch.dict(os.environ, {"SGLANG_DSV4_HCU_BF16_GATHER_BACKEND": "bad"}):
            with self.assertRaises(ValueError):
                configure_bf16_decode_gather(backend_bad, True)

    def test_gather_compact_routing_single_and_dual(self):
        import torch
        from hcu_sglang.models.deepseek.current_v4 import backend as v4_backend
        from hcu_sglang.models.deepseek.current_v4.hcu_backend import backend as hcu_backend

        def make_fake_runner(use_hcu):
            compact_fn = MagicMock()
            fake_op = types.SimpleNamespace(dsv4_gather_upconvert_compact_k_cache_paged=compact_fn)
            runner = types.SimpleNamespace(
                _dsv4_lightop_bf16_gather=True,
                _dsv4_compact_gather_enabled=True,
                _dsv4_lightop_kvcache_op=fake_op,
                _dsv4_compact_gather_fn=compact_fn,
                _dsv4_bf16_gather_backend="aiter",
                _dsv4_query_reuse_zero_lengths=torch.zeros(4096, dtype=torch.int32),
                is_dspark_draft=False,
                _dsv4_verify_compact_dedup=False,
                _get_dsv4_bf16_flashmla_workspace=lambda slot, q, k: (
                    torch.empty((q, k, 1, 512), dtype=torch.bfloat16),
                    torch.empty((q, 1, k), dtype=torch.int32),
                ),
                _get_combined_topk_lengths=lambda sk, ek, sl, el: sl + el,
            )
            return runner, compact_fn

        swa_cache = types.SimpleNamespace(
            is_cuda=True, ndim=4, shape=(2, 256, 1, 584), device=torch.device("cpu"),
            view=lambda dtype: "swa_u8",
        )
        extra_cache = types.SimpleNamespace(
            is_cuda=True, ndim=4, shape=(2, 128, 1, 584), device=torch.device("cpu"),
            view=lambda dtype: "extra_u8",
        )
        swa_idx = torch.zeros((160, 1, 128), dtype=torch.int32)
        swa_len = torch.full((160,), 128, dtype=torch.int32)
        extra_idx = torch.zeros((160, 1, 512), dtype=torch.int32)
        extra_len = torch.full((160,), 512, dtype=torch.int32)

        for label, fn in (
            ("current_v4", v4_backend._prepare_dsv4_bf16_flashmla_inputs),
            ("hcu_backend", hcu_backend.DeepseekV4AttnBackend._prepare_dsv4_bf16_flashmla_inputs),
        ):
            runner, compact_fn = make_fake_runner(label == "hcu_backend")
            res_single = fn(
                runner,
                swa_k_cache=swa_cache,
                swa_indices=swa_idx,
                swa_topk_lengths=swa_len,
                extra_k_cache=None,
                extra_indices=None,
                extra_topk_lengths=None,
            )
            self.assertIsNone(res_single[3])
            compact_fn.assert_called_once()
            args, kwargs = compact_fn.call_args
            self.assertEqual(args[4].shape, (160, 0))
            self.assertEqual(args[5].numel(), 160)
            self.assertEqual(args[8], 256)
            self.assertEqual(kwargs["reuse_group"], 1)

            compact_fn.reset_mock()
            res_dual = fn(
                runner,
                swa_k_cache=swa_cache,
                swa_indices=swa_idx,
                swa_topk_lengths=swa_len,
                extra_k_cache=extra_cache,
                extra_indices=extra_idx,
                extra_topk_lengths=extra_len,
            )
            self.assertIsNone(res_dual[3])
            self.assertTrue(torch.equal(res_dual[2], swa_len + extra_len))
            compact_fn.assert_called_once()
            args, kwargs = compact_fn.call_args
            self.assertEqual(args[8], 128)
            self.assertEqual(kwargs["reuse_group"], 1)

        runner, compact_fn = make_fake_runner(True)
        runner._get_combined_topk_lengths = MagicMock(
            side_effect=AssertionError("should not combine lengths for aiter_single")
        )
        res_try = hcu_backend.DeepseekV4AttnBackend._try_prepare_dsv4_w4a8_bf16_inputs(
            runner,
            swa_k_cache=swa_cache,
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            extra_k_cache=None,
            extra_indices=None,
            extra_topk_lengths=None,
            logical_forward_mode=None,
        )
        self.assertIsNotNone(res_try)
        self.assertTrue(torch.equal(res_try[2], swa_len))
        self.assertIsNone(res_try[3])
        runner._get_combined_topk_lengths.assert_not_called()
        compact_fn.assert_called_once()
        args, kwargs = compact_fn.call_args
        self.assertEqual(args[4].shape, (160, 0))
        self.assertEqual(args[8], 256)
        self.assertEqual(kwargs["reuse_group"], 1)


    def test_swiglu_quant_backend_routing(self):
        from hcu_sglang.layers.moe import swiglu_quant_backend as sq

        sq._aiter_swiglu_ops.cache_clear()
        sq._lightop_swiglu_ops.cache_clear()
        fake_ai_fn = MagicMock()
        fake_ai_ep = MagicMock()
        fake_lo_fn = MagicMock()
        fake_lo_ep = MagicMock()
        fake_ai_mod = types.SimpleNamespace(
            fuse_silu_mul_clamp_quant=fake_ai_fn,
            fuse_silu_mul_clamp_quant_ep=fake_ai_ep,
        )
        fake_lo_act = types.SimpleNamespace(fuse_silu_mul_clamp_quant=fake_lo_fn)
        fake_lo_pkg = types.SimpleNamespace(
            fuse_silu_mul_clamp_quant=fake_lo_fn,
            fuse_silu_mul_clamp_quant_ep=fake_lo_ep,
            activation=fake_lo_act,
        )
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(
                sys.modules,
                {
                    "lightop": fake_lo_pkg,
                    "lightop.activation": fake_lo_act,
                    "aiter.ops.dsv4_swiglu_quant": fake_ai_mod,
                },
            ),
        ):
            os.environ.pop("SGLANG_DSV41_SWIGLU_QUANT_BACKEND", None)
            self.assertEqual(sq.swiglu_quant_backend(), "lightop")
            self.assertIs(sq.get_fuse_silu_mul_clamp_quant(), fake_lo_fn)
            self.assertIs(sq.get_fuse_silu_mul_clamp_quant_ep(), fake_lo_ep)

            os.environ["SGLANG_DSV41_SWIGLU_QUANT_BACKEND"] = "aiter"
            self.assertEqual(sq.swiglu_quant_backend(), "aiter")
            self.assertIs(sq.get_fuse_silu_mul_clamp_quant(), fake_ai_fn)
            self.assertIs(sq.get_fuse_silu_mul_clamp_quant_ep(), fake_ai_ep)

            os.environ["SGLANG_DSV41_SWIGLU_QUANT_BACKEND"] = "bad"
            with self.assertRaises(ValueError):
                sq.swiglu_quant_backend()

        sq._aiter_swiglu_ops.cache_clear()
        sq._lightop_swiglu_ops.cache_clear()

    def test_mhc_aiter_env_and_pr347_coexist(self):
        from hcu_sglang import environ

        environ.register_envs()
        for key in (
            "SGLANG_DSV41_SWIGLU_QUANT_BACKEND",
            "SGLANG_HCU_DSV41_MHC_BLOCK32",
            "SGLANG_HCU_LIGHTOP_MHC_BOUNDARY",
            "SGLANG_HCU_LIGHTOP_RMS_INT8_SINKHORN",
            "SGLANG_DSV4_HCU_VERIFY_COMPACT_DEDUP",
            "SGLANG_HCU_FAST_CANDIDATE_TOPK",
        ):
            self.assertIn(key, environ._ENV_SPECS)

        self.assertEqual(environ._ENV_SPECS["SGLANG_DSV41_SWIGLU_QUANT_BACKEND"][1], "lightop")
        self.assertTrue(environ._ENV_SPECS["SGLANG_HCU_DSV41_MHC_BLOCK32"][1])
        self.assertEqual(environ._ENV_SPECS["SGLANG_HCU_LIGHTOP_MHC_BOUNDARY"][1], 0)
        self.assertFalse(environ._ENV_SPECS["SGLANG_HCU_LIGHTOP_RMS_INT8_SINKHORN"][1])


    def test_deepgemm_fp4_backend_ignores_missing_lightop(self):
        fake_dg = types.SimpleNamespace(
            paged_mqa_logits_fp4=lambda *args, **kwargs: None,
            get_paged_mqa_logits_fp4_metadata=lambda *args, **kwargs: None,
            PAGED_MQA_LOGITS_FP4_MAX_SCHEDULE_ROWS=256,
        )
        with (
            patch.dict(os.environ, {"SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND": "deepgemm"}),
            patch.object(lightop_indexer, "_is_hcu", True),
            patch.object(lightop_indexer, "_lightop_modules", return_value=None),
            patch.object(lightop_indexer, "_deepgemm_module", return_value=fake_dg),
        ):
            self.assertTrue(lightop_indexer.lightop_paged_indexer_available())
            self.assertTrue(lightop_indexer.schedule_rows_supported(64, 1))
            self.assertFalse(lightop_indexer.schedule_rows_supported(512, 1))

        lightop_indexer.lightop_paged_indexer_available.cache_clear()
        incomplete_dg = types.SimpleNamespace(paged_mqa_logits_fp4=lambda *args, **kwargs: None)
        with (
            patch.dict(os.environ, {"SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND": "deepgemm"}),
            patch.object(lightop_indexer, "_is_hcu", True),
            patch.object(lightop_indexer, "_lightop_modules", return_value=None),
            patch.object(lightop_indexer, "_deepgemm_module", return_value=incomplete_dg),
        ):
            with self.assertRaises(RuntimeError):
                lightop_indexer.lightop_paged_indexer_available()


if __name__ == "__main__":
    unittest.main()
