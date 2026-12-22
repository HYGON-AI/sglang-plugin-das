# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.multimodal_gen import minimax_h3_image_tiles as hooks


class ImageTileTests(unittest.TestCase):
    def setUp(self):
        self.vae = SimpleNamespace(
            training=False, decode=Mock(), decode_fast_path_gate=SimpleNamespace(enabled=False)
        )
        self.native = Mock()
        self.tiles = [object()] * 121
        self.indices = list(range(121))

    def test_only_scoped_native_decode_uses_batch_eight(self):
        def decode(vae, _latents):
            hooks.around_run_tile_tasks(self.native, vae, self.tiles, self.indices, vae.decode)
            self.assertEqual(self.native.call_args.kwargs, {"tile_batch": 8})
            hooks.around_run_tile_tasks(self.native, vae, self.tiles, self.indices, Mock())
            self.assertEqual(self.native.call_args.kwargs, {"tile_batch": 1})

        with patch.object(hooks, "_enabled", return_value=True):
            hooks.around_decode_image_raw(decode, self.vae, object())
        hooks.around_run_tile_tasks(self.native, self.vae, self.tiles, self.indices, self.vae.decode)
        self.assertEqual(self.native.call_args.kwargs, {"tile_batch": 1})

    def test_preserves_upstream_fast_path(self):
        self.vae.decode_fast_path_gate.enabled = True
        native_decode = Mock()
        with patch.object(hooks, "_enabled", return_value=True):
            hooks.around_decode_image_raw(native_decode, self.vae, None)
        native_decode.assert_called_once_with(self.vae, None)
        self.assertIsNone(hooks._decode.get())

    def test_scope_restored_after_error(self):
        with patch.object(hooks, "_enabled", return_value=True):
            with self.assertRaises(ValueError):
                hooks.around_decode_image_raw(Mock(side_effect=ValueError), self.vae, None)
        self.assertIsNone(hooks._decode.get())
