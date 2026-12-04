from types import SimpleNamespace as S

def test_prefill_window_commit_on_owning_cp_rank_only():
    from unittest.mock import Mock
    from hcu_sglang.environ import register_envs

    register_envs()
    from hcu_sglang.mem_cache.cp_cache_layer_split.deepseek_v4_pool import CpCacheLayerSplitDeepSeekV4TokenToKVPool
    from hcu_sglang.models.deepseek.current_v4.hcu_backend.backend import DeepseekV4AttnBackend

    pool = object.__new__(CpCacheLayerSplitDeepSeekV4TokenToKVPool)
    pool._swa_global_to_local = {5: 0}
    pool._is_layer_owned = lambda layer: layer == 5
    pool.cp_rank = 1
    pool.request_window = Mock()
    result = object()
    backend = S(token_to_kv_pool=pool, is_dspark_draft=False, _forward_attention=Mock(return_value=result))
    batch = S(forward_mode=S(is_idle=lambda: False))
    for layer_id in (0, 5):
        assert DeepseekV4AttnBackend.forward(backend, None, None, None, S(layer_id=layer_id), batch) is result
    assert backend._forward_attention.call_count == 2
    pool.request_window.commit.assert_called_once_with(0)
