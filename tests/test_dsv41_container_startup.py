import ctypes
import errno
import os
import unittest
from unittest.mock import Mock, patch

import sys
from types import SimpleNamespace

from hcu_sglang.layers import engram_hsa as shm
from hcu_sglang.multimodal_processor import around_convert_to_str


class TokenizerTests(unittest.TestCase):
    def test_bare_tokenizer_converts_numeric_special_ids_including_zero(self):
        original = Mock()
        processor = SimpleNamespace(
            convert_ids_to_tokens=Mock(return_value=["<image>"])
        )
        self.assertEqual(
            around_convert_to_str(original, object(), 0, processor), "<image>"
        )
        processor.convert_ids_to_tokens.assert_called_once_with([0])
        original.assert_not_called()

    def test_delegate_wrappers_and_non_numeric_tokens(self):
        original = Mock()
        obj = object()
        for token, processor in (
            (1, Mock()),
            (None, object()),
            ("<video>", object()),
            (1, object()),
        ):
            with self.subTest(token=token):
                result = around_convert_to_str(original, obj, token, processor)
                original.assert_called_with(obj, token, processor)
                self.assertIs(result, original.return_value)


class TestEngramNUMA(unittest.TestCase):
    def _policy(self, error):
        lib = Mock()
        lib.numa_max_possible_node.return_value = 0

        def query(mode, mask, *args):
            mask[0] = 1
            ctypes.set_errno(error)
            return -1 if error else 0

        lib.get_mempolicy.side_effect = query
        lib.set_mempolicy.return_value = 0
        alloc = shm._HcuSharedAllocation.__new__(shm._HcuSharedAllocation)
        alloc.nbytes = alloc.span = 4096
        alloc.rank = 0
        alloc.base = ctypes.c_void_p()
        alloc.handle = shm._HsaIpcHandle()
        hip, hsa = Mock(), Mock()
        hip.hipHostMalloc.return_value = 0
        hsa.hsa_amd_ipc_memory_create.return_value = 0
        hip.hipHostGetDevicePointer.return_value = 0
        saved = ctypes.get_errno()
        self.addCleanup(ctypes.set_errno, saved)
        with (
            patch.dict(os.environ, HSA_USERPTR_FOR_PAGED_MEM="0"),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.utils.numa_utils": SimpleNamespace(
                        get_libnuma=lambda: lib
                    )
                },
            ),
            patch.object(ctypes, "CDLL", return_value=lib),
            patch.object(shm, "_hcu_runtime", return_value=(hip, hsa)),
        ):
            alloc.nodes = alloc._prepare()
            alloc._allocate()
        hsa.hsa_amd_ipc_memory_create.assert_called_once()
        return alloc, lib

    def test_permission_denial_only_disables_explicit_placement(self):
        for code in (errno.EPERM, errno.EACCES):
            with self.subTest(code=code):
                alloc, lib = self._policy(code)
                self.assertEqual(alloc.nodes, [])
                self.assertEqual(alloc.hip.hipHostMalloc.call_args.args[-1], 0)
                lib.set_mempolicy.assert_not_called()

    def test_policy_is_restored_when_available(self):
        alloc, lib = self._policy(0)
        self.assertEqual(alloc.nodes, [0])
        self.assertEqual(
            alloc.hip.hipHostMalloc.call_args.args[-1], shm._HIP_HOST_MALLOC_NUMA_USER
        )
        self.assertEqual(lib.set_mempolicy.call_count, 2)

    def test_unexpected_query_failure_is_not_suppressed(self):
        with self.assertRaises(OSError) as caught:
            self._policy(errno.EINVAL)
        self.assertEqual(caught.exception.errno, errno.EINVAL)


if __name__ == "__main__":
    unittest.main()
