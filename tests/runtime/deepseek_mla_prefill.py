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


def test_mla_exposes_runner_ids_for_prefix_reads(monkeypatch):
    from hcu_sglang.layers.attention import hcu_mla_backend as mla

    monkeypatch.setattr(mla, "get_parallel", lambda: SimpleNamespace(attn_tp_size=16))
    monkeypatch.setattr(mla, "get_spec", lambda: SimpleNamespace(speculative_num_draft_tokens=2))
    monkeypatch.setattr(mla, "get_mla_metadata", lambda *args: None, raising=False)
    config = SimpleNamespace(
        num_attention_heads=128, kv_lora_rank=512, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128, context_len=163840,
    )
    runner = SimpleNamespace(
        page_size=64, model_config=config, device="cpu", dtype=torch.bfloat16,
        kv_cache_dtype=torch.float8_e5m2, token_to_kv_pool=object(),
        req_to_token_pool=SimpleNamespace(req_to_token=object()),
        runner_ids=SimpleNamespace(reads_are_translated=False),
    )
    backend = mla.HCUMLABackend(runner, skip_prefill=True)
    assert backend.runner_ids is runner.runner_ids
