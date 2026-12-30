# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


class TestMiniMaxHumming(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {
            "HCU_PLUGIN_MINIMAX_M31_HUMMING": "w8a8",
            "HCU_PLUGIN_MINIMAX_M31_DEEPEP": "1",
        }))
        self.ops = Mock()
        self.ops.enabled.return_value = True
        self.ops.pack_w8a8.side_effect = lambda w, s: (w.clone(), s)
        stack.enter_context(patch.dict(sys.modules, {
            "hcu_adapter.kernels": SimpleNamespace(humming_gemm_dtk=self.ops),
            "hcu_adapter.kernels.humming_gemm_dtk": self.ops,
        }))
        path = Path(__file__).parents[1] / "hcu_sglang/layers/quantization/minimax_m31_humming.py"
        spec = importlib.util.spec_from_file_location(path.stem, path)
        self.q = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.q)
        self.linear = SimpleNamespace(
            weight=torch.zeros(128, 64, dtype=torch.int8),
            weight_scale=torch.ones(128, 1),
        )

    def test_off_and_non_deepep_do_not_bind_adapter(self):
        for value in ("off", None):
            with patch.dict(os.environ):
                if value is None:
                    del os.environ["HCU_PLUGIN_MINIMAX_M31_HUMMING"]
                else:
                    os.environ["HCU_PLUGIN_MINIMAX_M31_HUMMING"] = value
                self.assertFalse(self.q.prepare_linear(self.linear))
        with patch.dict(os.environ, HCU_PLUGIN_MINIMAX_M31_DEEPEP="0"):
            self.assertFalse(self.q.prepare_linear(self.linear))
        self.ops.enabled.assert_not_called()
        self.ops.pack_w8a8.assert_not_called()

    def test_reject_unknown_mode_before_packing(self):
        with (
            patch.dict(os.environ, HCU_PLUGIN_MINIMAX_M31_HUMMING="unexpected"),
            self.assertRaisesRegex(ValueError, "off or w8a8"),
        ):
            self.q.prepare_linear(self.linear)
        self.ops.pack_w8a8.assert_not_called()

    def test_kill_switch_and_unsupported_shapes_preserve_weights(self):
        raw = self.linear.weight
        self.ops.enabled.return_value = False
        self.assertFalse(self.q.prepare_linear(self.linear))
        self.assertIs(self.linear.weight, raw)
        self.ops.enabled.return_value = True
        for n, k in [(127, 64), (128, 63)]:
            self.linear.weight = torch.zeros(n, k, dtype=torch.int8)
            self.assertFalse(self.q.prepare_linear(self.linear))
        self.ops.pack_w8a8.assert_not_called()

    def test_dense_pack_does_not_select_experts(self):
        self.assertTrue(self.q.prepare_linear(self.linear))
        self.assertTrue(self.linear._minimax_humming_w8a8)
        self.assertFalse(self.linear.weight.requires_grad)
        self.assertFalse(self.linear.weight_scale.requires_grad)
        self.assertFalse(self.q.prepare_experts(SimpleNamespace()))
        self.ops.pack_w8a8.assert_called_once()
