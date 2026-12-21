# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import attention


class SpargeSelectionTest(unittest.TestCase):
    def test_explicit_hcu_only(self):
        for selector in (
            attention.around_cuda_backend_selection,
            attention.around_rocm_backend_selection,
        ):
            for hcu, name in ((False, "SPARGE_ATTN"), (True, "SPARGE_ATTN"), (True, "SOL_ATTN")):
                args = (object(), SimpleNamespace(name=name), 128, torch.bfloat16)
                original = Mock(return_value="original")
                with patch.object(attention, "is_hcu", return_value=hcu), patch.object(
                    attention, "_hcu_sparge_backend", return_value="sparge"
                ) as load:
                    result = selector(original, *args)
                    if hcu and name == "SPARGE_ATTN":
                        self.assertEqual(result, "sparge")
                        original.assert_not_called()
                    else:
                        self.assertEqual(result, "original")
                        original.assert_called_once_with(*args)
                        load.assert_not_called()
