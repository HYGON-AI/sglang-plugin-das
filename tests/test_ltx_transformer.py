import ast
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.config import (
    LTX_ADALN_ENV, LTX_POINTWISE_ENV, ltx_transformer_options,
)
from hcu_sglang.multimodal_gen import ltx_transformer as hooks

try:
    import torch
except ModuleNotFoundError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def residual_gate_add(x, update, gate):
    return x + update * gate


def _baseline_probe(layer, x):
    return residual_gate_add(x, x, x)


def _donor_probe(layer, x):
    return _ltx2_masked_residual_gate_add(x, x, x, None)


class LtxSourceTests(unittest.TestCase):
    def test_reference_and_modified_definitions_match_recorded_fingerprints(self):
        manifest = json.loads((ROOT / "tests/contracts/ltx_transformer_reference.json").read_text())
        for row in manifest["unchanged_definitions"] + manifest["modified_definitions"]:
            with self.subTest(symbol=row["symbol"]):
                node = ast.parse((ROOT / row["target"]).read_text())
                for name in row["symbol"].split("."):
                    node = next(n for n in node.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
                for child in ast.walk(node):
                    if getattr(child, "type_params", None) == []:
                        child._fields = tuple(f for f in child._fields if f != "type_params")
                digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                self.assertEqual(digest, row["ast_sha256"])
        fixture = ROOT / "tests/fixtures/ltx_transformer_v0522.py"
        self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(), manifest["host_baseline"]["fixture_sha256"])

    def test_flags_are_independent_and_invalid_values_are_rejected(self):
        names = (LTX_POINTWISE_ENV, LTX_ADALN_ENV)
        with patch.dict(os.environ, {name: "0" for name in names}):
            self.assertEqual(ltx_transformer_options(), (False, False))
            for name in names:
                with patch.dict(os.environ, {name: "true"}):
                    values = ltx_transformer_options()
                    self.assertEqual(sum(values), 1)
                with patch.dict(os.environ, {name: "typo"}):
                    with self.assertRaises(ValueError):
                        ltx_transformer_options()

    def test_disabled_registration_has_no_framework_dependency(self):
        with patch.dict(os.environ, {LTX_POINTWISE_ENV: "0", LTX_ADALN_ENV: "0"}):
            registry = Mock()
            hooks.register_hooks(registry)
            registry.register.assert_not_called()

    def test_entrypoint_and_target_contract(self):
        entry = ast.parse((ROOT / "hcu_sglang/multimodal_gen/__init__.py").read_text())
        register = next(n for n in entry.body if isinstance(n, ast.FunctionDef) and n.name == "_register")
        self.assertTrue(any(isinstance(n, ast.Constant) and n.value == "ltx_transformer" for n in ast.walk(register)))
        targets = json.loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text())["expected_hook_targets"]
        self.assertIn(hooks._MODEL + "LTX2VideoTransformer3DModel.forward", targets)

    def test_enabled_registration_owns_exact_targets(self):
        module = ModuleType("sglang.srt.plugins.hook_registry")
        module.HookType = SimpleNamespace(AROUND="around", AFTER="after", REPLACE="replace")
        module.HookRegistry = Mock()
        contract = json.loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text())["expected_hook_targets"]
        for options, count in [((True, False), 6), ((False, True), 3), ((True, True), 8)]:
            registry = Mock()
            with patch.dict("sys.modules", {module.__name__: module}), patch.object(hooks, "ltx_transformer_options", return_value=options), patch.object(hooks, "_native_ltx", return_value=SimpleNamespace(LTX2Attention=SimpleNamespace(forward=lambda *a: None), LTX2TransformerBlock=SimpleNamespace(forward=lambda *a: None))):
                hooks.register_hooks(registry)
            calls = registry.register.call_args_list
            self.assertEqual(len(calls), count)
            self.assertEqual(len({call.args[0] for call in calls}), count)
            for call in calls:
                self.assertIn(call.args[0], contract)
                self.assertTrue(callable(call.args[1]))


@unittest.skipIf(torch is None, "requires Torch")
class LtxTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hcu_sglang.multimodal_gen import ltx_adaln, ltx_pointwise
        cls.adaln, cls.pointwise = ltx_adaln, ltx_pointwise
        spec = importlib.util.spec_from_file_location("ltx_host_fixture", ROOT / "tests/fixtures/ltx_transformer_v0522.py")
        cls.host = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.host)
        cls.host.get_tp_rank = lambda: 0
        cls.host.get_tp_world_size = lambda: 1

        class Embed(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.width = width
                self.seen = []

            def forward(self, timestep, hidden_dtype=None):
                self.seen.append(timestep.clone())
                return timestep[:, None].expand(-1, self.width).to(hidden_dtype)

        class Linear(torch.nn.Linear):
            def __init__(self, in_features, out_features, **kwargs):
                super().__init__(in_features, out_features)

            def forward(self, x):
                return super().forward(x), None

        cls.host.LTX2PixArtAlphaCombinedTimestepSizeEmbeddings = Embed
        cls.host.ColumnParallelLinear = Linear

    def setUp(self):
        self.no_grad = torch.no_grad()
        self.no_grad.__enter__()
        self.addCleanup(self.no_grad.__exit__, None, None, None)
        if not hasattr(torch, "OutOfMemoryError"):
            compatibility = patch.object(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError, create=True)
            compatibility.start()
            self.addCleanup(compatibility.stop)
        torch.manual_seed(17)

    def test_all_six_leaves_match_independent_bf16_references(self):
        p = self.pointwise
        x, update = (torch.randn(2, 5, 8, dtype=torch.bfloat16) for _ in range(2))
        gate, shift = (torch.randn(2, 1, 8, dtype=torch.bfloat16) for _ in range(2))
        mask = torch.tensor([0, 1], dtype=torch.bool).view(2, 1, 1)
        self.assertTrue(torch.equal(p._modulate(x, gate, shift), (x * (1 + gate)) + shift))
        self.assertTrue(torch.equal(p._residual(x, update, gate), x + update * gate))
        self.assertTrue(torch.equal(p._masked_residual(x, update, gate, mask), x + (update * mask) * gate))
        inv = torch.rand(2, 5, 1)
        weight = torch.rand(8)
        expected = (x.float() * inv).bfloat16() * weight.bfloat16()
        self.assertTrue(torch.equal(p._norm_epilogue(x, inv, weight), expected))
        heads = x.view(2, 5, 2, 4)
        gates = torch.rand(2, 5, 2, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(p._attention_scale_gate(heads, gates), heads * (2.0 * gates[..., None])))
        table = torch.randn(9, 8)
        timestep = torch.randn(2, 5, 72, dtype=torch.bfloat16)
        values = p._ada9(timestep, table)
        for index in range(9):
            expected = timestep.view(2, 5, 9, 8)[:, :, index] + table[index].bfloat16()[None, None]
            self.assertTrue(torch.equal(values[index], expected))
            self.assertTrue(values[index].is_contiguous())

    def test_compiler_options_validation_failure_cache_and_oom(self):
        p = self.pointwise
        runtime = p.PointwiseRuntime()
        x = torch.ones(2, 3, 4, dtype=torch.bfloat16)
        gate = torch.ones(2, 1, 4, dtype=x.dtype)
        with patch.object(torch, "compile", side_effect=lambda fn, **kwargs: fn) as compile:
            runtime._run("residual", p._residual, (x, x, gate))
            runtime._run("residual", p._residual, (x, x, gate))
            self.assertEqual(compile.call_count, 1)
            self.assertEqual(compile.call_args.kwargs["options"], {"emulate_precision_casts": True, "triton.cudagraphs": False})
        self.assertEqual(runtime.calls["residual"], 2)
        runtime = p.PointwiseRuntime()
        with patch.object(torch, "compile", return_value=lambda *args: torch.zeros_like(x)), self.assertLogs(p.logger, level="ERROR"):
            self.assertTrue(torch.equal(runtime._run("residual", p._residual, (x, x, gate)), x + x * gate))
        with patch.object(torch, "compile", side_effect=AssertionError("must stay disabled")):
            runtime._run("residual", p._residual, (x, x, gate))
        self.assertEqual(runtime.fallbacks["residual"], 2)
        runtime = p.PointwiseRuntime()
        with patch.object(torch, "compile", side_effect=torch.OutOfMemoryError):
            with self.assertRaises(torch.OutOfMemoryError):
                runtime._run("residual", p._residual, (x, x, gate))

    def test_unsupported_path_preserves_current_baseline_and_alias_layout(self):
        p = self.pointwise
        x = torch.ones(2, 3, 4)
        original = Mock(return_value=object())
        runtime = p.PointwiseRuntime()
        token = p._POINTWISE_CURRENT.set(runtime)
        try:
            self.assertIs(hooks._try_leaf("residual", original, x, x, x), original.return_value)
            original.assert_called_once_with(x, x, x)
        finally:
            p._POINTWISE_CURRENT.reset(token)
        self.assertIsNone(p.current_runtime())

    def test_owned_method_binding_preserves_native_namespace_and_guards_drift(self):
        p = self.pointwise
        runtime = p.PointwiseRuntime()
        expected = hooks._function_hash(_baseline_probe)
        fn = hooks._replacement(_baseline_probe, _donor_probe, expected)
        x = torch.tensor(2, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(fn(object(), x), x + x * x))
        original = _baseline_probe.__globals__["residual_gate_add"]
        token = p._POINTWISE_CURRENT.set(runtime)
        try:
            self.assertTrue(torch.equal(fn(object(), x), x + x * x))
            bad = hooks._replacement(_baseline_probe, _donor_probe, "unrecognized")
            with self.assertRaisesRegex(RuntimeError, "method changed"):
                bad(object(), x)
        finally:
            p._POINTWISE_CURRENT.reset(token)
        self.assertIs(_baseline_probe.__globals__["residual_gate_add"], original)
        self.assertIs(fn.__wrapped__, _baseline_probe)

    def test_uniform_eligibility_rejects_conditioning_and_sp(self):
        ctx = SimpleNamespace(is_ltx23_variant=True, use_ltx23_legacy_one_stage=False)
        batch = SimpleNamespace()
        self.assertTrue(self.adaln.eligible(ctx, batch, 1))
        self.assertFalse(self.adaln.eligible(ctx, batch, 2))
        for owner, name in [(ctx, "denoise_mask"), (ctx, "clean_latent"), (batch, "image_path"), (batch, "image_latent")]:
            setattr(owner, name, object())
            self.assertFalse(self.adaln.eligible(ctx, batch, 1))
            delattr(owner, name)

    def test_post_projection_retains_full_projection_and_releases_large_storage(self):
        a = self.adaln
        for batch in (1, 2):
            with self.subTest(batch=batch):
                module = self.host.LTX2AdaLayerNormSingle(4, 9)
                other = self.host.LTX2AdaLayerNormSingle(4, 9)
                model = SimpleNamespace(adaln_single=module, audio_adaln_single=other)
                timestep = torch.arange(1, batch + 1, dtype=torch.float32).view(batch, 1).expand(batch, 5).reshape(-1)
                reference = module(timestep, hidden_dtype=torch.float32)
                scope = a.Scope("post_projection", "test")
                scope.model, scope.batch_size = model, batch
                token = a._ADALN_CURRENT.set(scope)
                try:
                    outputs = hooks.around_adaln_forward(type(module).forward, module, timestep, hidden_dtype=torch.float32)
                    untouched = hooks.around_adaln_forward(type(other).forward, self.host.LTX2AdaLayerNormSingle(4, 9), timestep, hidden_dtype=torch.float32)
                finally:
                    a._ADALN_CURRENT.reset(token)
                self.assertEqual(module.emb.seen[-1].numel(), batch * 5)
                for output, original in zip(outputs, reference):
                    self.assertEqual(output.shape[0], batch)
                    self.assertTrue(torch.equal(output[:, None].expand(batch, 5, output.shape[-1]), original.view(batch, 5, -1)))
                    self.assertEqual(output.untyped_storage().nbytes(), output.numel() * output.element_size())
                self.assertEqual(untouched[0].shape[0], batch * 5)
                self.assertEqual(scope.counts["post_projection_calls"], 1)

    def test_ineligible_projection_keeps_original_storage(self):
        a = self.adaln
        scope = a.Scope("post_projection", "test")
        token = a._ADALN_CURRENT.set(scope)
        self.addCleanup(a._ADALN_CURRENT.reset, token)
        x = torch.arange(12).view(1, 3, 4)
        for eligible, prefix in [(False, 0), (True, 1)]:
            with self.subTest(eligible=eligible, prefix=prefix):
                result = a.compact_projected(x, x, eligible_uniform=eligible,
                                             video_memory_prefix_len=prefix)
                self.assertTrue(all(value is x for value in result))
                self.assertEqual(scope.counts["post_projection_calls"], 0)

    def test_model_scope_is_restored_on_exception_and_prefix_falls_back(self):
        a = self.adaln
        model = SimpleNamespace()
        x = torch.ones(2, 5, 4)

        def original(model, hidden_states, video_memory_prefix_len=0):
            self.assertEqual(a._ADALN_CURRENT.get() is None, bool(video_memory_prefix_len))
            raise RuntimeError("model failure")

        with patch.object(hooks, "ltx_transformer_options", return_value=(False, True)), patch.object(hooks, "_supports_inference", return_value=True):
            for prefix in (0, 2):
                with self.assertRaisesRegex(RuntimeError, "model failure"):
                    hooks.around_model_forward(original, model, x, prefix, _ltx_uniform_adaln_condition=True)
                self.assertIsNone(a._ADALN_CURRENT.get())

    def test_tp_norm_preserves_reduce_group_count_and_native_result(self):
        host, p = self.host, self.pointwise
        norm = host.LTX2TPRMSNormAcrossHeads(8, 4, 1e-6)
        x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
        calls = []
        host.get_tp_world_size = lambda: 2
        host.tensor_model_parallel_all_reduce = lambda value: calls.append(value.clone()) or value * 2
        self.addCleanup(setattr, host, "get_tp_world_size", lambda: 1)
        reference = norm(x)
        runtime = p.PointwiseRuntime()
        token = p._POINTWISE_CURRENT.set(runtime)
        try:
            with patch.object(p, "_bf16_inputs", return_value=True), patch.object(torch, "compile", side_effect=lambda fn, **kwargs: fn):
                result = hooks.around_tp_norm(type(norm).forward, norm, x)
        finally:
            p._POINTWISE_CURRENT.reset(token)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(calls[0], calls[1]))
        self.assertTrue(torch.equal(result, reference))


if __name__ == "__main__":
    unittest.main()
