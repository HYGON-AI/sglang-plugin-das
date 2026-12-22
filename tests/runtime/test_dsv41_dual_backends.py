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
            dsv4_gather_upconvert_k_cache_paged=MagicMock(),
            dsv4_gather_upconvert_dual_k_cache_paged=MagicMock(),
            dsv4_gather_upconvert_dedup_k_cache_paged=MagicMock(),
            dsv4_gather_upconvert_dual_dedup_k_cache_paged=MagicMock(),
            dsv4_gather_upconvert_compact_k_cache_paged=MagicMock(),
        )
        fake_ops_pkg = types.SimpleNamespace(dsv4_gather_upconvert=fake_aiter)
        backend = _Backend()
        with (
            patch.dict(os.environ, {"SGLANG_DSV4_HCU_BF16_GATHER_BACKEND": "aiter"}),
            patch.dict(sys.modules, {"aiter.ops": fake_ops_pkg, "aiter.ops.dsv4_gather_upconvert": fake_aiter}),
        ):
            configure_bf16_decode_gather(backend, True)
        self.assertEqual(backend._dsv4_bf16_gather_backend, "aiter")
        self.assertIs(backend._dsv4_lightop_kvcache_op, fake_aiter)
        self.assertIs(
            backend._dsv4_compact_gather_fn,
            fake_aiter.dsv4_gather_upconvert_compact_k_cache_paged,
        )

        backend_bad = _Backend()
        with patch.dict(os.environ, {"SGLANG_DSV4_HCU_BF16_GATHER_BACKEND": "bad"}):
            with self.assertRaises(ValueError):
                configure_bf16_decode_gather(backend_bad, True)


if __name__ == "__main__":
    unittest.main()
