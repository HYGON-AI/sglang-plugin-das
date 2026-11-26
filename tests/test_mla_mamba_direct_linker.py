import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import qwen_direct_linker as linker


class MLAMambaDirectLinkerTest(unittest.TestCase):
    def test_qsa_indices_align_to_kv_pages_and_ple_to_checkpoint_slots(self):
        compressed = NS(shape=(16, 2, 8), is_contiguous=lambda: True, view=Mock())
        kv = NS(k_buffer=[NS(shape=(8, 2, 4, 8))])
        qsa = NS(qsa_compress_ratio=2, qsa_compressed_k_buffer_pool=[compressed])
        self.assertEqual(linker._qsa_index_pages(qsa, kv, 4), [compressed.view.return_value])
        compressed.view.assert_called_once_with(8, 2, 2, 8)
        with self.assertRaisesRegex(ValueError, "compression groups"):
            linker._qsa_index_pages(qsa, kv, 5)

        gdn = NS(shape=(6, 2), is_contiguous=lambda: True)
        conv = NS(shape=(6, 3), is_contiguous=lambda: True)
        ngram = NS(shape=(6, 4), is_contiguous=lambda: True)
        req_pool = NS(
            mamba_pool=NS(num_mamba_layers=1),
            short_conv_pool=NS(enabled=True, layer_map={11: 0}, conv_state=[conv]),
            ngram_pool=NS(enabled=True, context=ngram),
        )
        components, mapping = linker._qsa_checkpoint_components([[gdn]], {1: 0}, req_pool, 10, 2)
        self.assertEqual(components, [[gdn, conv, ngram]])
        self.assertEqual(mapping, {1: [0, 1], 0: [2]})
        counter = Mock()
        linker.before_ngram_context(NS(layer_transfer_counter=counter), "slot")
        counter.wait_until.assert_called_once_with(0)
        pool = NS(_wait_for_layer=Mock())
        linker.before_qsa_index_read(pool, 11)
        pool._wait_for_layer.assert_called_once_with(11)

    def test_qwen_page_layout_accepts_hnd_and_hcu_fa_values(self):
        class MHAPool:
            pass

        class HCUPool(MHAPool):
            pass

        def tensor(shape):
            return NS(shape=shape, is_contiguous=lambda: True)

        with patch.dict(sys.modules, {
            "hcu_sglang.mem_cache.hcu_mha_pool": NS(HCUMHATokenToKVPool=HCUPool),
            "sglang.srt.mem_cache.memory_pool": NS(MHATokenToKVPool=MHAPool),
        }):
            for pool, hnd, shape in (
                (HCUPool(), False, (8, 2, 4, 16)),
                (MHAPool(), True, (8, 2, 4, 16)),
                (MHAPool(), False, (8, 2, 16, 4)),
            ):
                pool.page_size = 4
                pool.head_num, pool.head_dim, pool.v_head_dim = 2, 16, 16
                pool.use_hnd = hnd
                pool.k_buffer = [tensor((8, 2, 4, 16))]
                pool.v_buffer = [tensor(shape)]
                self.assertEqual(linker._mha_buffers(pool, 4), pool.k_buffer + pool.v_buffer)
                pool.v_buffer = [tensor((32, 2, 16))]
                with self.assertRaisesRegex(ValueError, "page-major"):
                    linker._mha_buffers(pool, 4)

    def test_mla_and_mamba_layers_and_split_draft_storage(self):
        class MHAPool:
            pass

        class HCUPool(MHAPool):
            pass

        def group(entries, num_layers, page_size):
            return NS(entries=entries, num_layers=num_layers, page_size=page_size)

        def tensor():
            return NS(shape=(4, 16), dtype="bfloat16", stride=lambda: (16, 1))

        modules = {
            "hcu_sglang.mem_cache.hcu_mha_pool": NS(HCUMHATokenToKVPool=HCUPool),
            "sglang.srt.mem_cache.hicache_storage": NS(
                PoolName=NS(KV="kv", MAMBA="mamba", DRAFT="draft")
            ),
            "sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler": NS(
                DevicePoolEntry=NS, DevicePoolGroup=group
            ),
            "sglang.srt.mem_cache.memory_pool": NS(MHATokenToKVPool=MHAPool),
        }
        draft = MHAPool()
        draft.k_buffer, draft.v_buffer = [tensor()], [tensor()]
        draft.page_size, draft.layer_num = 4, 1
        target = NS(start_layer=10, full_attention_layer_id_mapping={11: 0},
                    full_kv_pool=NS(kv_buffer=[tensor()], page_size=4))
        temporal = MagicTemporal(tensor())
        req_pool = NS(
            mamba_ckpt_pool=None, short_conv_pool=NS(enabled=False), ngram_pool=NS(enabled=False),
            mamba_map={10: 0}, mamba_pool=NS(num_mamba_layers=1,
                                               mamba_cache=NS(temporal=temporal, conv=[])),
        )
        params = NS(req_to_token_pool=req_pool, mtp_draft_device_pools=(),
                    sidecar_draft_device_pools=(draft,))
        with patch.dict(sys.modules, modules):
            pools = linker.build_mla_mamba_pool_group(target, params, 4)
            self.assertEqual([entry.layer_mapping for entry in pools.entries], [{1: 0}, {0: 0}, {0: 0}])
            self.assertEqual(pools.num_layers, 2)
            self.assertFalse(pools.entries[-1].packed)
            store = NS(mem_pool_host=pools, mha_suffix="tp0")
            keys, width = linker.around_component_keys(Mock(), store, ["a", "b"], NS(name="draft"))
            self.assertEqual((keys, width),
                             (["a_tp0_draft_k", "a_tp0_draft_v", "b_tp0_draft_k", "b_tp0_draft_v"], 2))


class MagicTemporal:
    def __init__(self, tensor):
        self.tensor = tensor

    def numel(self):
        return 64

    def __getitem__(self, layer):
        return self.tensor
