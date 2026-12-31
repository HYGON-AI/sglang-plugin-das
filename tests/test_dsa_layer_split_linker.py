import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang.mem_cache.dsa_layer_split_linker import (
    _build_dsa_layer_split_device_pool_group,
    _dsa_layer_split_buffers,
    apply_storage_layout,
    around_build_direct_linker_pool_group,
)


def make_pool(start, depth, owner, indexer_layers=None):
    def buffer(layer):
        return SimpleNamespace(
            dtype="uint8", shape=(8 if owner(layer) else 0, 16), stride=lambda: (16, 1),
        )

    layers = list(range(start, start + depth))
    indexer_layers = layers if indexer_layers is None else indexer_layers
    return SimpleNamespace(
        start_layer=start, layer_num=depth, page_size=4, layer_shard_enabled=True,
        layer_shard_size=2, indexer_layer_ids=indexer_layers, _is_layer_owned=owner,
        kv_buffer=[buffer(layer) for layer in layers],
        index_k_with_scale_buffer=[buffer(layer) for layer in indexer_layers],
    )


class DsaLayerSplitLinkerTest(unittest.TestCase):
    def test_pack_target_and_draft_owned_layers(self):
        target = make_pool(0, 4, lambda layer: layer % 2 == 0)
        draft = make_pool(60, 1, lambda layer: layer == 60)
        alternate = make_pool(0, 4, lambda layer: layer % 2 == 1)
        def group(entries, num_layers, page_size, *, rank_replicated):
            return SimpleNamespace(
                entries=entries, num_layers=num_layers, rank_replicated=rank_replicated
            )

        modules = {
            "sglang.srt.mem_cache.hicache_storage": SimpleNamespace(
                PoolName=SimpleNamespace(KV="kv", INDEXER="indexer")
            ),
            "sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler": SimpleNamespace(
                DevicePoolEntry=SimpleNamespace, DevicePoolGroup=group
            ),
        }
        with patch.dict(sys.modules, modules):
            packed = _build_dsa_layer_split_device_pool_group(target, 4, (draft,))
            other = _build_dsa_layer_split_device_pool_group(alternate, 4, (draft,))
        self.assertEqual(packed.num_layers, 4)
        self.assertTrue(packed.rank_replicated)
        self.assertEqual([entry.rows_are_pages for entry in packed.entries], [False, True])
        for entry in packed.entries:
            self.assertEqual(entry.layer_mapping, {0: (0, 2), 2: 1})
            self.assertTrue(all(buffer.shape[0] == 8 for buffer in entry.components[0]))
        self.assertNotEqual(packed.storage_layout_tag, other.storage_layout_tag)
        storage = SimpleNamespace(mla_suffix="cp0_pp0", mha_suffix="cp0_pp0")
        apply_storage_layout(SimpleNamespace(pool_group=packed, storage=storage))
        self.assertEqual(storage.mla_suffix, "cp0_pp0_" + packed.storage_layout_tag)

    def test_pool_can_explicitly_omit_indexer_layers(self):
        pool = make_pool(2, 2, lambda layer: layer == 2, indexer_layers=[])
        self.assertEqual(_dsa_layer_split_buffers(pool, 4)[1:], ({0: 0}, [], {}))

    def test_rejects_pipeline_parallel_direct_linker(self):
        pool = make_pool(0, 2, lambda _layer: True)
        with self.assertRaisesRegex(ValueError, "pp_size=1"):
            around_build_direct_linker_pool_group(
                None, None, kvcache=pool, params=SimpleNamespace(pp_size=2), page_size=4
            )
