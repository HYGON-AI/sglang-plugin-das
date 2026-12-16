import ast
import hashlib
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
TARGET = ("sglang.multimodal_gen.runtime.pipelines_core.stages."
          "model_specific_stages.ltx_2.text_connector.LTX2TextConnectorStage.forward")


@unittest.skipIf(torch is None, "requires Torch")
class LtxNegativeMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hcu_sglang.multimodal_gen import config_compat
        cls.compat = config_compat

    def test_b2_shared_mask_reproduces_native_index_error_and_preserves_selection(self):
        hidden = torch.arange(24).reshape(2, 4, 3)
        shared = torch.tensor([[1, 0, 1, 0]])
        expanded = shared.unsqueeze(0).expand(2, -1, -1)
        batch = SimpleNamespace(negative_attention_mask=expanded)
        with self.assertRaises(IndexError):
            [hidden[i, expanded[i].bool(), :] for i in range(2)]
        self.compat.before_ltx_text_connector(None, batch, None)
        actual = [hidden[i, batch.negative_attention_mask[i].bool(), :] for i in range(2)]
        for i, value in enumerate(actual):
            self.assertTrue(torch.equal(value, hidden[i, [0, 2], :]))
        self.assertEqual(batch.negative_attention_mask.shape, (2, 4))
        self.assertEqual(batch.negative_attention_mask.untyped_storage().data_ptr(), shared.untyped_storage().data_ptr())
        self.assertTrue(torch.equal(shared, torch.tensor([[1, 0, 1, 0]])))

    def test_different_requests_keep_their_own_negative_tokens(self):
        hidden = torch.arange(24).reshape(2, 4, 3)
        mask = torch.tensor([[[1, 0, 0, 1]], [[0, 1, 1, 0]]], dtype=torch.bool)
        batch = SimpleNamespace(negative_attention_mask=mask)
        self.compat.before_ltx_text_connector(None, batch, None)
        actual = [hidden[i, batch.negative_attention_mask[i].bool(), :] for i in range(2)]
        self.assertTrue(torch.equal(actual[0], hidden[0, [0, 3]]))
        self.assertTrue(torch.equal(actual[1], hidden[1, [1, 2]]))
        self.assertEqual(batch.negative_attention_mask.dtype, mask.dtype)
        self.assertEqual(batch.negative_attention_mask.device, mask.device)

    def test_list_masks_none_and_additive_values_are_preserved(self):
        mask = torch.tensor([[[0.0, -float("inf"), -0.5]], [[-1.0, 0.0, -2.0]]])
        native = torch.tensor([[1, 0, 1]])
        batch = SimpleNamespace(negative_attention_mask=[mask, None, native])
        self.compat.before_ltx_text_connector(None, batch, None)
        self.assertIsInstance(batch.negative_attention_mask, list)
        self.assertTrue(torch.equal(batch.negative_attention_mask[0], mask[:, 0]))
        self.assertIsNone(batch.negative_attention_mask[1])
        self.assertIs(batch.negative_attention_mask[2], native)

    def test_b1_supported_shapes_and_positive_masks_are_unchanged(self):
        positive = torch.tensor([[1, 0, 1]])
        for mask in [None, torch.ones(1, 4), torch.ones(2, 4), torch.ones(2, 2, 4), torch.ones(2, 1, 1, 4)]:
            with self.subTest(shape=None if mask is None else tuple(mask.shape)):
                batch = SimpleNamespace(negative_attention_mask=mask, prompt_attention_mask=positive)
                self.compat.before_ltx_text_connector(None, batch, None)
                self.assertIs(batch.negative_attention_mask, mask)
                self.assertIs(batch.prompt_attention_mask, positive)

    def test_hook_is_idempotent(self):
        batch = SimpleNamespace(negative_attention_mask=torch.ones(2, 1, 4))
        self.compat.before_ltx_text_connector(None, batch, None)
        selected = batch.negative_attention_mask
        self.compat.before_ltx_text_connector(None, batch, None)
        self.assertIs(batch.negative_attention_mask, selected)

    def test_registration_is_before_connector_and_independent_of_pr1_flags(self):
        fake = ModuleType("sglang.srt.plugins.hook_registry")
        fake.HookRegistry = Mock()
        fake.HookType = SimpleNamespace(REPLACE="replace", AROUND="around", AFTER="after", BEFORE="before")
        for enabled in ["0", "1"]:
            registry = Mock()
            with patch.dict("sys.modules", {fake.__name__: fake}), patch.object(self.compat, "patch_ltx_seed_metadata"), patch.dict(os.environ, {"HCU_PLUGIN_LTX_POINTWISE":enabled,"HCU_PLUGIN_LTX_ADALN_POST_PROJECTION":enabled}):
                self.compat.register_hooks(registry)
            calls = [c for c in registry.register.call_args_list if c.args[0] == TARGET]
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0].args[1], self.compat.before_ltx_text_connector)
            self.assertEqual(calls[0].args[2], fake.HookType.BEFORE)
        targets = json.loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text())["expected_hook_targets"]
        self.assertIn(TARGET, targets)

    def test_normalization_matches_verified_old_launcher(self):
        contract = json.loads((ROOT / "tests/contracts/ltx_transformer_reference.json").read_text())["b2_negative_mask"]
        tree = ast.parse((ROOT / "hcu_sglang/multimodal_gen/config_compat.py").read_text())
        before = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "before_ltx_text_connector")
        normalize = next(x for x in before.body if isinstance(x, ast.FunctionDef) and x.name == "normalize")
        for child in ast.walk(normalize):
            if getattr(child, "type_params", None) == []:
                child._fields = tuple(f for f in child._fields if f != "type_params")
        actual = hashlib.sha256(ast.dump(normalize, include_attributes=False).encode()).hexdigest()
        self.assertEqual(actual, contract["normalize_ast_sha256"])


if __name__ == "__main__":
    unittest.main()
