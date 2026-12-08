# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang import environ as hcu_environ
from hcu_sglang import jit_overlay_loader
from hcu_sglang.models.deepseek.current_v4.hcu_backend import (
    fp4_indexer,
    fp4_indexer_rope_hip,
)
from hcu_sglang.utils import detection
from sglang.kernels.jit.utils.compile import loader


class _BuildCaptured(Exception):
    pass


class Dsv41Fp4PluginContractTests(unittest.TestCase):
    def test_fp4_indexer_slot_byte_layout_constants(self):
        self.assertEqual(fp4_indexer.INDEX_HEAD_DIM, 128)
        self.assertEqual(int(fp4_indexer.INDEX_K_PAYLOAD_BYTES.value), 64)
        self.assertEqual(int(fp4_indexer.INDEX_K_SCALE_BYTES.value), 4)
        self.assertEqual(fp4_indexer.INDEX_K_SLOT_BYTES, 68)

    def test_lightop_fp4_resolver_respects_flag_stream_capture_and_abi_guard(self):
        hcu_environ.register_envs()
        self.assertTrue(hasattr(fp4_indexer.envs, "SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4"))
        saved_op = fp4_indexer._lightop_fp4_op
        saved_resolved = fp4_indexer._lightop_fp4_op_resolved
        try:
            fp4_indexer._lightop_fp4_op = None
            fp4_indexer._lightop_fp4_op_resolved = False
            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=False,
            ):
                self.assertIsNone(fp4_indexer._get_lightop_fp4_op())
                self.assertFalse(fp4_indexer._lightop_fp4_op_resolved)

            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=True,
            ), patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                self.assertIsNone(fp4_indexer._get_lightop_fp4_op())
                self.assertFalse(fp4_indexer._lightop_fp4_op_resolved)

            lightop_pkg = ModuleType("lightop")
            lightop_attn = SimpleNamespace(PAGED_MQA_LOGITS_FP4_ABI=2)
            lightop_op = SimpleNamespace(paged_mqa_logits_fp4=Mock())
            lightop_pkg.attention = lightop_attn
            lightop_pkg.op = lightop_op
            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=True,
            ), patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ), patch.dict(
                "sys.modules",
                {
                    "lightop": lightop_pkg,
                    "lightop.attention": lightop_attn,
                    "lightop.op": lightop_op,
                },
            ):
                self.assertIsNone(fp4_indexer._get_lightop_fp4_op())
                self.assertTrue(fp4_indexer._lightop_fp4_op_resolved)

            fp4_indexer._lightop_fp4_op = None
            fp4_indexer._lightop_fp4_op_resolved = False
            lightop_attn_v1 = SimpleNamespace(PAGED_MQA_LOGITS_FP4_ABI=1)
            expected_fn = Mock(name="paged_mqa_logits_fp4")
            lightop_op_v1 = SimpleNamespace(paged_mqa_logits_fp4=expected_fn)
            lightop_pkg.attention = lightop_attn_v1
            lightop_pkg.op = lightop_op_v1
            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=True,
            ), patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ), patch.dict(
                "sys.modules",
                {
                    "lightop": lightop_pkg,
                    "lightop.attention": lightop_attn_v1,
                    "lightop.op": lightop_op_v1,
                },
            ):
                self.assertIs(fp4_indexer._get_lightop_fp4_op(), expected_fn)
                self.assertTrue(fp4_indexer._lightop_fp4_op_resolved)
        finally:
            fp4_indexer._lightop_fp4_op = saved_op
            fp4_indexer._lightop_fp4_op_resolved = saved_resolved

    def test_jit_overlay_fp4_assets_and_split_k_binding_contract(self):
        overlay = jit_overlay_loader._OVERLAY_ROOT
        for rel in (
            "csrc/deepseek_v4/fp4_indexer_rope_hip.cuh",
            "include/sgl_kernel/deepseek_v4/fp4_utils.cuh",
            "csrc/moe/expert_pack_mxfp4.cuh",
        ):
            self.assertTrue((overlay / rel).is_file(), rel)

        def capture_official(spec, build_file):
            self.assertEqual(Path(spec.cuda_files[0]).name, "fp4_indexer_rope_hip.cuh")
            self.assertNotIn(str(overlay), str(spec.cuda_files[0]))
            self.assertIn("index_k_split", dict(spec.cuda_wrappers))
            raise _BuildCaptured

        with patch.dict(os.environ, {"SGLANG_HCU_JIT_OVERLAY": "0"}), patch.object(
            loader.cache, "compute_build_key", side_effect=capture_official
        ), patch.object(fp4_indexer_rope_hip, "is_arch_support_pdl", return_value=False):
            self.assertFalse(jit_overlay_loader._overlay_enabled())
            with self.assertRaises(_BuildCaptured):
                fp4_indexer_rope_hip._jit_index_k_split_module(128, 64, 64, 1, False)

        def capture_overlay(spec, build_file):
            self.assertEqual(
                tuple(map(Path, spec.cuda_files)),
                (overlay / "csrc/deepseek_v4/fp4_indexer_rope_hip.cuh",),
            )
            self.assertIn("index_k_split", dict(spec.cuda_wrappers))
            flags = next(
                line for line in build_file.splitlines() if line.startswith("cudaflags =")
            )
            overlay_flag = f"-I{overlay / 'include'}"
            self.assertIn(overlay_flag, flags)
            raise _BuildCaptured

        wrapped_load_jit = lambda *a, **kw: jit_overlay_loader.around_load_jit(
            loader.load_jit, *a, **kw
        )
        with patch.dict(os.environ, {"SGLANG_HCU_JIT_OVERLAY": "1"}), patch.object(
            jit_overlay_loader, "is_hcu", return_value=True
        ), patch.object(
            fp4_indexer_rope_hip, "load_jit", side_effect=wrapped_load_jit
        ), patch.object(
            loader.cache, "compute_build_key", side_effect=capture_overlay
        ), patch.object(fp4_indexer_rope_hip, "is_arch_support_pdl", return_value=False):
            self.assertTrue(jit_overlay_loader._overlay_enabled())
            with self.assertRaises(_BuildCaptured):
                fp4_indexer_rope_hip._jit_index_k_split_module(128, 64, 64, 2, False)

    def test_gfx946_included_in_plugin_fp8_and_hcu_arch_sets(self):
        self.assertIn("gfx946", detection._SUPPORTED_ARCHS)
        self.assertIn("gfx946", detection._FP8_ARCHS)


if __name__ == "__main__":
    unittest.main()
