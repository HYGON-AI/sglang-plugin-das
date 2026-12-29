# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from hcu_sglang.multimodal_gen import minimax_h3_image_dit as dit


class ImageDitTests(unittest.TestCase):
    def test_layout_is_only_selected_for_packed_bf16(self):
        original = Mock()
        hidden = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, ndim=2,
                                 shape=(4128, 28672), is_contiguous=lambda: True)
        dit.around_silu_mul(original, hidden, reuse_input=True)
        original.assert_called_with(hidden, reuse_input=True)
        token = dit._options.set((True, False))
        try:
            dit.around_silu_mul(original, hidden, reuse_input=True)
            original.assert_called_with(hidden, reuse_input=False)
            hidden.shape = (777, 28672)
            dit.around_silu_mul(original, hidden, reuse_input=True)
            original.assert_called_with(hidden, reuse_input=True)
        finally:
            dit._options.reset(token)

    def test_unlisted_gemm_uses_native_path(self):
        original = Mock()
        method = object()
        layer = SimpleNamespace(tp_size=1, prefix="blocks.0.mlp.fc1")
        input_tensor = torch.empty((1, 5376), dtype=torch.bfloat16)
        token = dit._options.set((False, True))
        try:
            dit.around_unquantized_apply(original, method, layer, input_tensor)
        finally:
            dit._options.reset(token)
        original.assert_called_once_with(method, layer, input_tensor, None)
