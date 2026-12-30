"""Check the exact 1.0.1 factories without needing an eight-GPU model."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import inspect

import torch


def test_v41_indexer_factory_contract():
    from hcu_sglang.environ import register_envs
    register_envs()
    from hcu_sglang.models.deepseek.current_v4.hcu_backend import backend as mod
    from sglang.srt.layers.attention.dsv4 import v41_indexer

    candidate = Mock(return_value=(object(), object()))
    full = Mock(return_value=object())
    instance = SimpleNamespace(
        device=torch.device("cpu"), page_size=256, index_topk=512,
        dsa_topk_backend=mod.DSATopKBackend.SGL_KERNEL,
        token_to_kv_pool=object(), req_to_token=object(),
    )
    cfg = SimpleNamespace(candidate_topk_blocks=2048, candidate_block_size=8, index_n_heads=32)
    with patch.object(mod, "make_candidate_indexer", candidate), patch.object(mod, "make_full_topk_indexer", full):
        mod.DeepseekV4AttnBackend._init_v41_indexers(instance, cfg)
    a, b = candidate.call_args.kwargs, full.call_args.kwargs
    inspect.signature(v41_indexer.make_candidate_indexer).bind(**a)
    inspect.signature(v41_indexer.make_full_topk_indexer).bind(**b)
    if hasattr(v41_indexer, "TopKSelector"):
        assert isinstance(a["selector"], v41_indexer.TopKSelector)
        assert a["selector"] is b["selector"]
        assert b["index_topk"] == 512 and b["index_heads"] == 32
    assert a["candidate_topk_blocks"] == 2048 and a["candidate_block_size"] == 8
    assert instance.full_topk_indexer is full.return_value


def test_v41_graph_mask_uses_request_pool_width():
    from hcu_sglang.environ import register_envs
    register_envs()
    from hcu_sglang.models.deepseek.current_v4.hcu_backend import backend as mod

    state = SimpleNamespace(
        device=torch.device("cpu"), hisparse_coordinator=None,
        _dsv4_compact_gather_enabled=False, _dsv4_bf16_flashmla_decode=False,
        is_draft_runner=False, speculative_num_draft_tokens=6,
        req_to_token_pool=SimpleNamespace(row_width=4352), max_context_len=4096,
    )
    init = mod.DeepseekV4AttnBackend.init_cuda_graph_state
    init(state, 2, 12)
    assert state._verify_mask is not None
    state.is_draft_runner = True
    init(state, 2, 10)
    assert state._verify_mask is None

    def current(*, max_kv_len, **kw):
        return max_kv_len

    def old(*, max_context_len, **kw):
        return max_context_len

    for factory, expected in [(current, 4352), (old, 4096)]:
        with patch.object(mod, "maybe_create_verify_mask", factory):
            init(state, 2, 10)
            assert state._verify_mask == expected
