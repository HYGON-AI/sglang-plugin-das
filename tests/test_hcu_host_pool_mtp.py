import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


class PackedMTPHostPoolTest(unittest.TestCase):
    def test_packed_draft_restore_maps_host_tail_to_device_layer_zero(self):
        path = Path(__file__).resolve().parents[1] / "hcu_sglang/mem_cache/hcu_host_pool.py"
        spec = importlib.util.spec_from_file_location("_test_hcu_host_pool", path)
        module = importlib.util.module_from_spec(spec)
        host = SimpleNamespace(HostKVCache=object)
        kvcacheio = SimpleNamespace(
            transfer_kv_per_layer_kernel_pf_lf_H2D_hcu=Mock(),
            transfer_kv_all_direct_pf_lf_H2D_hcu=Mock(),
        )
        with patch.dict(sys.modules, {
            "torch": SimpleNamespace(),
            "hcu_sglang.compat.aiter": SimpleNamespace(install_aiter_compat=lambda: None),
            "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
            "sglang.srt.mem_cache.pool_host.base": host,
            "sgl_kernel.kvcacheio": kvcacheio,
        }):
            spec.loader.exec_module(module)
            cache = object.__new__(module.MHATokenToKVPoolHostHCU)
            cache.kv_buffer = MagicMock(), MagicMock()
            cache.token_stride_size, cache.layer_num, cache.page_size = 64, 5, 4
            draft = SimpleNamespace(k_buffer=["draft_k"], v_buffer=["draft_v"])
            cache.load_to_device_per_layer(draft, "host", "device", 4, "kernel", is_draft=True)
            args = kvcacheio.transfer_kv_per_layer_kernel_pf_lf_H2D_hcu.call_args.kwargs
            self.assertEqual((args["layer_id"], args["dst_k"], args["src_layout_dim"]),
                             (4, "draft_k", 320))
            cache.load_to_device_per_layer(draft, "host", "device", 4, "direct", is_draft=True)
            args = kvcacheio.transfer_kv_all_direct_pf_lf_H2D_hcu.call_args.kwargs
            self.assertEqual((args["start_layer_id"], args["dst_ptrs_k"]), (0, ["draft_k"]))
            cache.k_buffer.__getitem__.assert_called_once_with((slice(None), slice(4, 5)))
