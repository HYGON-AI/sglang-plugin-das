# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class FakeTensor:
    def __init__(self, ptr: int, *, is_cuda: bool = False):
        self._ptr = ptr
        self.is_cuda = is_cuda

    def data_ptr(self) -> int:
        return self._ptr


class FakeDevice:
    def __init__(self, spec):
        if isinstance(spec, FakeDevice):
            self.type = spec.type
        else:
            self.type = str(spec).split(":", 1)[0]


def load_hcu_host_pool():
    fake_torch = ModuleType("torch")
    fake_torch.uint64 = "uint64"
    fake_torch.device = FakeDevice
    fake_torch.tensor = lambda values, dtype=None, device=None: (
        list(values),
        dtype,
        device.type if isinstance(device, FakeDevice) else str(device),
    )

    fake_aiter = ModuleType("hcu_sglang.compat.aiter")
    fake_aiter.install_aiter_compat = lambda: None

    fake_detection = ModuleType("hcu_sglang.utils.detection")
    fake_detection.is_hcu = lambda: True

    fake_base = ModuleType("sglang.srt.mem_cache.pool_host.base")
    fake_base.HostKVCache = object

    fake_common = ModuleType("sglang.srt.mem_cache.pool_host.common")

    modules = {
        "torch": fake_torch,
        "hcu_sglang": ModuleType("hcu_sglang"),
        "hcu_sglang.compat": ModuleType("hcu_sglang.compat"),
        "hcu_sglang.compat.aiter": fake_aiter,
        "hcu_sglang.utils": ModuleType("hcu_sglang.utils"),
        "hcu_sglang.utils.detection": fake_detection,
        "sglang": ModuleType("sglang"),
        "sglang.srt": ModuleType("sglang.srt"),
        "sglang.srt.mem_cache": ModuleType("sglang.srt.mem_cache"),
        "sglang.srt.mem_cache.pool_host": ModuleType("sglang.srt.mem_cache.pool_host"),
        "sglang.srt.mem_cache.pool_host.base": fake_base,
        "sglang.srt.mem_cache.pool_host.common": fake_common,
    }
    spec = importlib.util.spec_from_file_location(
        "hcu_host_pool_ptr_test_target",
        ROOT / "hcu_sglang/mem_cache/hcu_host_pool.py",
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, modules


class HCUHostPoolPointerTableTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.modules = load_hcu_host_pool()
        self.addCleanup(self.mod._host_pointer_runtime.cache_clear)

    def test_delegates_to_make_kernel_ptr_table_when_present(self):
        sentinel = object()
        common = ModuleType("sglang.srt.mem_cache.pool_host.common")
        common.make_kernel_ptr_table = Mock(return_value=sentinel)
        refs = [FakeTensor(0x1000), FakeTensor(0x2000)]
        with patch.dict(
            sys.modules, {**self.modules, "sglang.srt.mem_cache.pool_host.common": common}
        ):
            out = self.mod._make_host_ptr_table(refs, "cuda:0", host_memory_registered=True)
        self.assertIs(out, sentinel)
        common.make_kernel_ptr_table.assert_called_once_with(
            refs, "cuda:0", host_memory_registered=True
        )

    def test_uses_kernel_accessible_host_ptr_when_available(self):
        delta = 0x1_0000_0000
        common = ModuleType("sglang.srt.mem_cache.pool_host.common")
        common.kernel_accessible_host_ptr = lambda t: t.data_ptr() + delta
        refs = [FakeTensor(0x1000), FakeTensor(0x9000)]
        with patch.dict(
            sys.modules, {**self.modules, "sglang.srt.mem_cache.pool_host.common": common}
        ), patch.object(self.mod, "is_hcu", return_value=True):
            out = self.mod._make_host_ptr_table(refs, "cuda:0", host_memory_registered=True)
        self.assertEqual(out, ([0x1000 + delta, 0x9000 + delta], "uint64", "cuda"))

    def test_translates_via_hip_runtime_on_non_svm_host(self):
        delta = 0x2_0000_0000

        def get_pointer(out, host, flags):
            self.assertEqual(flags.value, 0)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p)).contents.value = host.value + delta
            return 0

        refs = [FakeTensor(0x4000), FakeTensor(0xC000)]
        with patch.dict(sys.modules, self.modules), patch.object(
            self.mod, "is_hcu", return_value=True
        ), patch.object(
            self.mod,
            "_host_pointer_runtime",
            return_value=SimpleNamespace(hipHostGetDevicePointer=get_pointer),
        ):
            out = self.mod._make_host_ptr_table(refs, "cuda:0", host_memory_registered=True)
        self.assertEqual(out, ([0x4000 + delta, 0xC000 + delta], "uint64", "cuda"))

    def test_hip_error_or_null_pointer_raises_without_raw_fallback(self):
        for code in (0, 7):
            with self.subTest(code=code), patch.dict(sys.modules, self.modules), patch.object(
                self.mod, "is_hcu", return_value=True
            ), patch.object(
                self.mod,
                "_host_pointer_runtime",
                return_value=SimpleNamespace(hipHostGetDevicePointer=lambda *args: code),
            ):
                with self.assertRaisesRegex(RuntimeError, "hipHostGetDevicePointer failed"):
                    self.mod._make_host_ptr_table(
                        [FakeTensor(0x4000)], "cuda:0", host_memory_registered=True
                    )

    def test_non_hcu_or_unregistered_keeps_raw_host_pointers(self):
        refs = [FakeTensor(0x1000), FakeTensor(0x2000)]
        with patch.dict(sys.modules, self.modules), patch.object(
            self.mod, "is_hcu", return_value=False
        ):
            out = self.mod._make_host_ptr_table(refs, "cuda:0", host_memory_registered=True)
        self.assertEqual(out, ([0x1000, 0x2000], "uint64", "cuda"))

        with patch.dict(sys.modules, self.modules), patch.object(
            self.mod, "is_hcu", return_value=True
        ):
            out = self.mod._make_host_ptr_table(refs, "cuda:0", host_memory_registered=False)
        self.assertEqual(out, ([0x1000, 0x2000], "uint64", "cuda"))


if __name__ == "__main__":
    unittest.main()
