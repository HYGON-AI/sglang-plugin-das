from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


BF16 = object()
INT32 = object()
CUDA = SimpleNamespace(type="cuda", index=1)
MODULE = "boltops.mqa_logits"


class Tensor:
    def __init__(self, shape, dtype=BF16):
        self.shape = shape
        self.dtype = dtype
        self.device = CUDA
        self.is_cuda = True
        self.contiguous = True

    @property
    def ndim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.contiguous


class BoltOpsDecodeTests(unittest.TestCase):
    def setUp(self):
        self.enabled = Mock(return_value=True)
        self.batch_invariant = Mock(return_value=False)
        self.arch = Mock(return_value="gfx938:sramecc+:xnack-")
        self.provider = Mock()
        self.original = Mock()
        package = ModuleType("boltops")
        package.__path__ = []
        module = ModuleType(MODULE)
        module.tilelang_qsa_mqa_decode = self.provider
        modules = patch.dict(sys.modules, {
            "torch": SimpleNamespace(
                bfloat16=BF16,
                int32=INT32,
                cuda=SimpleNamespace(device=lambda _: nullcontext()),
            ),
            "hcu_sglang.utils.detection": SimpleNamespace(
                get_gcn_arch=self.arch, is_hcu=lambda: True,
            ),
            "sglang.srt.batch_invariant_ops": SimpleNamespace(
                is_batch_invariant_mode_enabled=self.batch_invariant,
            ),
            "sglang.srt.environ": SimpleNamespace(envs=SimpleNamespace(
                SGLANG_HCU_QSA_BOLTOPS_DECODE=SimpleNamespace(get=self.enabled),
            )),
            "boltops": package,
            MODULE: module,
        })
        modules.start()
        self.addCleanup(modules.stop)
        switches = patch.dict(os.environ, {"HCU_DISABLE_OPS": ""})
        switches.start()
        self.addCleanup(switches.stop)

        path = Path(__file__).resolve().parents[1] / "hcu_sglang/models/qwen/qsa_boltops_decode.py"
        spec = importlib.util.spec_from_file_location("qsa_boltops_decode_under_test", path)
        self.target = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.target)

    def inputs(self, rows=4):
        return (
            Tensor((rows, 4, 128)),
            Tensor((4096, 16, 1, 128)),
            Tensor((rows, 1152), INT32),
            Tensor((rows,), INT32),
            18432,
            7.25,
        )

    def run_hook(self, args, min_scored_len=512):
        return self.target.around_mqa_decode(
            self.original, *args, min_scored_len=min_scored_len,
        )

    def assert_fallback(self, args, min_scored_len=512):
        self.assertIs(self.run_hook(args, min_scored_len), self.original.return_value)
        self.original.assert_called_once_with(*args, min_scored_len=min_scored_len)
        self.provider.assert_not_called()

    def test_default_routes_verify_shapes_to_vendor(self):
        for rows in (4, 128):
            with self.subTest(rows=rows):
                args = self.inputs(rows)
                self.assertIs(self.run_hook(args), self.provider.return_value)
                self.provider.assert_called_with(*args)
        self.assertEqual(self.provider.call_count, 2)
        self.original.assert_not_called()

    def test_disabled_preserves_original_arguments(self):
        self.enabled.return_value = False
        self.assert_fallback(self.inputs())

    def test_adapter_disable_list_preserves_original(self):
        with patch.dict(os.environ, {"HCU_DISABLE_OPS": "other; QSA_MQA,another"}):
            self.assert_fallback(self.inputs())

    def test_batch_invariant_mode_preserves_original(self):
        self.batch_invariant.return_value = True
        self.assert_fallback(self.inputs(), min_scored_len=0)

    def test_other_architecture_preserves_original(self):
        self.arch.return_value = "gfx936"
        self.assert_fallback(self.inputs())

    def test_mismatched_input_contract_preserves_original(self):
        overrides = (
            (0, "is_cuda", False),
            (0, "shape", (4, 8, 128)),
            (1, "shape", (4096, 32, 1, 128)),
            (1, "dtype", object()),
            (2, "contiguous", False),
            (2, "shape", (4, 1151)),
            (3, "shape", (3,)),
        )
        for tensor, attr, value in overrides:
            with self.subTest(tensor=tensor, attr=attr):
                self.original.reset_mock()
                args = self.inputs()
                setattr(args[tensor], attr, value)
                self.assert_fallback(args)

    def test_missing_package_preserves_original(self):
        with patch.dict(sys.modules, {"boltops": None, MODULE: None}):
            self.assert_fallback(self.inputs())

    def test_missing_symbol_preserves_original(self):
        with patch.dict(sys.modules, {MODULE: ModuleType(MODULE)}):
            self.assert_fallback(self.inputs())

    def test_broken_provider_dependency_propagates(self):
        error = ModuleNotFoundError("No module named 'tilelang'", name="tilelang")

        with (
            patch.object(self.target.importlib, "import_module", side_effect=error),
            self.assertRaises(ModuleNotFoundError) as raised,
        ):
            self.run_hook(self.inputs())
        self.assertIs(raised.exception, error)
        self.original.assert_not_called()

    def test_provider_execution_error_propagates(self):
        error = RuntimeError("vendor launch failed")
        self.provider.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            self.run_hook(self.inputs())
        self.assertIs(raised.exception, error)
        self.original.assert_not_called()


if __name__ == "__main__":
    unittest.main()
