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
        self.gfx936_enabled = Mock(return_value=False)
        self.deterministic = Mock(return_value=False)
        self.batch_invariant = Mock(return_value=False)
        self.arch = Mock(return_value="gfx938:sramecc+:xnack-")
        self.provider = Mock()
        self.original = Mock()
        self.model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(
                hidden_size=2048, num_hidden_layers=40, num_experts=256,
                num_experts_per_tok=8, moe_intermediate_size=512,
            ),
        )
        self.server_args = Mock(return_value=SimpleNamespace(model_path="/srv/models/local-alias"))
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
                SGLANG_HCU_QSA_GFX936_PREFER_BOLTOPS=SimpleNamespace(get=self.gfx936_enabled),
                SGLANG_HCU_QSA_DETERMINISTIC=SimpleNamespace(get=self.deterministic),
            )),
            "sglang.srt.runtime_context": SimpleNamespace(get_server_args=self.server_args),
            "sglang.srt.arg_groups.model_override_base": SimpleNamespace(
                model_config_of=Mock(return_value=self.model),
            ),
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
        self.server_args.assert_not_called()

    def test_gfx936_opt_in_routes_35b_decode_and_verify(self):
        self.arch.return_value = "gfx936"
        self.gfx936_enabled.return_value = True
        for rows in (1, 4, 32, 128):
            with self.subTest(rows=rows):
                args = self.inputs(rows)
                self.assertTrue(self.target.prefer_gfx936_decode(*args[:5]))
                self.assertIs(self.run_hook(args), self.provider.return_value)
                self.provider.assert_called_with(*args)
        self.assertEqual(self.provider.call_count, 4)
        self.original.assert_not_called()

    def test_gfx936_opt_in_rejects_other_models(self):
        self.arch.return_value = "gfx936"
        self.gfx936_enabled.return_value = True
        for config, field, value in (
            (self.model.hf_config, "model_type", "qwen3_5_moe"),
            (self.model.hf_text_config, "num_hidden_layers", 48),
            (self.model.hf_text_config, "num_experts", 128),
        ):
            with self.subTest(field=field), patch.object(config, field, value):
                args = self.inputs()
                self.assertFalse(self.target.prefer_gfx936_decode(*args[:5]))
                self.original.reset_mock()
                self.assert_fallback(args)

    def test_gfx936_opt_in_requires_model_config(self):
        self.arch.return_value = "gfx936"
        self.gfx936_enabled.return_value = True
        self.server_args.side_effect = ValueError("Global server args is not set yet!")
        self.assert_fallback(self.inputs())

    def test_gfx936_opt_in_defers_to_deterministic_mode(self):
        self.arch.return_value = "gfx936"
        self.gfx936_enabled.return_value = True
        self.deterministic.return_value = True
        args = self.inputs()
        self.assertFalse(self.target.prefer_gfx936_decode(*args[:5]))
        self.assert_fallback(args)

    def test_gfx936_opt_in_keeps_fa_eligible_without_provider(self):
        self.arch.return_value = "gfx936"
        self.gfx936_enabled.return_value = True
        args = self.inputs()
        with patch.dict(sys.modules, {MODULE: ModuleType(MODULE)}):
            self.assertFalse(self.target.prefer_gfx936_decode(*args[:5]))
            self.assert_fallback(args)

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
