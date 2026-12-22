# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3_image_padding as padding


class ReferencePaddingTests(unittest.TestCase):
    def test_preserves_fallback_outside_reference_scope(self):
        original = unittest.mock.Mock()
        x = torch.zeros((1, 128, 1, 256, 256))
        conv = SimpleNamespace()
        padding.around_apply_padding(original, conv, x)
        original.assert_called_once_with(conv, x)

    def test_gpu_padding_is_elementwise_identical(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires DTK GPU")
        from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.conv import (
            BaseConv3d,
        )

        for shape in padding._shapes:
            with self.subTest(shape=shape):
                x = torch.randn(shape, device="cuda", dtype=torch.float32)
                conv = BaseConv3d(shape[1], 1, 3, padding=1, padding_mode="reflect").cuda()
                expected = conv._apply_padding(x)
                token = padding._active.set(True)
                try:
                    with patch.object(padding, "_pad", wraps=padding._pad) as fused:
                        actual = padding.around_apply_padding(BaseConv3d._apply_padding, conv, x)
                    fused.assert_called_once_with(x)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertEqual(actual.stride(), expected.stride())
                finally:
                    padding._active.reset(token)
