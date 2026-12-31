from collections import namedtuple
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import mooncake_pp


class Key:
    is_bigram = False

    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, span):
        return Key(len(range(self.length)[span]))

    def maybe_to_bigram_view(self, _enabled):
        return self, None


class TestMooncakePPBoundary(TestCase):
    def setUp(self):
        self.linker_type = type("MooncakeLinker", (), {})
        self.pool = SimpleNamespace(KV="kv", SWA="swa", MAMBA="mamba")
        self.policy = SimpleNamespace(ALL_PAGES="all", TRAILING_PAGES="trailing")
        self.hit = namedtuple("Hit", "tail_hashes device_hit_len")
        self.result = namedtuple(
            "Match",
            "device_prefix_len host_hit_length best_match_node last_host_node "
            "swa_host_hit_length mamba_host_hit_length",
        )
        self.modules = patch.dict("sys.modules", {
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker":
                SimpleNamespace(MooncakeDirectLinker=self.linker_type),
            "sglang.srt.mem_cache.hicache_storage":
                SimpleNamespace(PoolHitPolicy=self.policy, PoolName=self.pool),
            "sglang.srt.mem_cache.unified_cache.components":
                SimpleNamespace(LinkerTransferPhase=SimpleNamespace(LOOKUP="lookup")),
            "sglang.srt.mem_cache.unified_cache.unified_cache_linker":
                SimpleNamespace(ExternalCacheHitMarker=self.hit),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_lookup_checks_each_pool_on_each_pp_shard(self):
        transfers = [
            SimpleNamespace(name="kv", keys=["a", "b", "c"], hit_policy=self.policy.ALL_PAGES),
            SimpleNamespace(name="swa", keys=["c"], hit_policy=self.policy.TRAILING_PAGES),
        ]
        linker = SimpleNamespace(
            storage=SimpleNamespace(pp_rank=1, pp_size=2),
            pool_group=SimpleNamespace(resolve_transfers=lambda transfers: transfers),
            stats={"lookup": 0},
        )
        storage = linker.storage
        storage._get_hybrid_page_component_keys = lambda keys, transfer: (
            [f"{key}_tp0_cp0_pp1_{transfer.name}" for key in keys], 1
        )
        storage._tag_keys = lambda keys: ["tenant:" + key for key in keys]
        storage._batch_exist = Mock(side_effect=lambda keys: [
            int(key != "tenant:b_tp0_cp0_pp0_swa") for key in keys
        ])
        self.assertEqual(mooncake_pp.around_lookup(Mock(), linker, "r", transfers), [1, 3])
        keys, = storage._batch_exist.call_args.args
        self.assertEqual(len(keys), 12)
        self.assertIn("tenant:c_tp0_cp0_pp0_kv", keys)
        self.assertIn("tenant:c_tp0_cp0_pp1_kv", keys)
        storage._batch_exist.side_effect = lambda keys: [
            int(key != "tenant:b_tp0_cp0_pp0_kv") for key in keys
        ]
        self.assertEqual(mooncake_pp.around_lookup(Mock(), linker, "r", transfers), [1])
        storage._batch_exist.side_effect = lambda keys: [1] * (len(keys) - 1)
        self.assertEqual(mooncake_pp.around_lookup(Mock(), linker, "r", transfers), [])

    def test_stages_with_different_l1_hits_keep_the_same_boundary(self):
        for local_hit in (2, 3):
            with self.subTest(local_hit=local_hit):
                component = SimpleNamespace(
                    build_external_linker_transfer=lambda phase, node, keys:
                        SimpleNamespace(name="kv", keys=keys),
                )
                wrapper = SimpleNamespace(
                    cache=SimpleNamespace(
                        pp_size=2, page_size=1, tree_core=SimpleNamespace(is_eagle=False)
                    ),
                    cache_linker=self.linker_type(),
                    hit_markers={},
                    _components=[component],
                    _tail_hashes=lambda key, result, start: list(range(start, len(key))),
                )
                req = SimpleNamespace(rid="r", external_cache_hit_length=None)
                result = self.result(local_hit, 0, "best", "local", 0, 0)
                original = Mock(return_value=result._replace(host_hit_length=5 - local_hit))
                mooncake_pp.around_match(original, wrapper, Key(7), req, result)
                self.assertEqual(req.external_cache_hit_length, 5)
                rematch = mooncake_pp.around_match(original, wrapper, Key(7), req, result)
                original.assert_called_once()
                self.assertEqual(local_hit + rematch.host_hit_length, 5)
                self.assertEqual(wrapper.hit_markers["r"].tail_hashes, list(range(local_hit, 5)))
