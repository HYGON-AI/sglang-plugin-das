# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_sglang.layers.attention import flashattention_backend as hooks
from hcu_sglang.layers.attention import flashattention_interface as interface


@pytest.mark.parametrize(
    "prefill,mla,native,head_dim,keep_bf16",
    [
        (True, True, False, 192, True),
        (False, True, False, 192, False),
        (True, False, False, 192, False),
        (True, True, True, 192, False),
        (True, True, False, 576, False),
    ],
)
def test_mla_query_dtype(monkeypatch, prefill, mla, native, head_dim, keep_bf16):
    monkeypatch.setattr(hooks, "is_hcu", lambda: True)
    monkeypatch.setattr(interface, "is_native_fp8", lambda dtype: native)
    backend = SimpleNamespace(use_mla=mla, kv_cache_dtype=torch.float8_e5m2)
    layer = SimpleNamespace(head_dim=head_dim, v_head_dim=128)
    q = torch.ones(2, 8, head_dim, dtype=torch.bfloat16)
    original = Mock(return_value=(object(), None, None, object(), object()))
    result = hooks.prepare_paged_mha_query(
        original, backend, q, None, None, layer,
        logical_batch_size=1, kv_head_num=8, is_prefill=prefill, ver=3,
    )
    if keep_bf16:
        original.assert_not_called()
        assert result[0] is q
        assert result[1:] == (None, None, None, None)
    else:
        original.assert_called_once()
        assert result is original.return_value
    assert backend.kv_cache_dtype == torch.float8_e5m2
