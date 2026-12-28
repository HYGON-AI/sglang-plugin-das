from __future__ import annotations
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
import torch


def _parts(name, selected, env):
    path = Path(__file__).resolve().parents[1] / "hcu_sglang" / name
    tree = ast.parse(path.read_text())

    def include(n):
        if isinstance(n, ast.Assign):
            return any(getattr(t, "id", None) in selected for t in n.targets)
        return getattr(n, "name", None) in selected

    tree.body = [n for n in tree.body if include(n)]
    exec(compile(tree, str(path), "exec"), env)
    return SimpleNamespace(**env)


import re
import msgspec
import torch.nn.functional as F
from torch import nn
from hcu_sglang.models.glm_loop import hooks

env = dict(
    torch=torch,
    nn=nn,
    F=F,
    re=re,
    msgspec=msgspec,
    GlmLoopConfig=SimpleNamespace(model_type="glm_loop"),
    GlmLoopTextConfig=SimpleNamespace(model_type="glm_loop_text"),
)
config = _parts(
    "models/glm_loop/config.py",
    {
        "GlmLoopLayout",
        "resolve_glm_loop_layout",
        "_text_config",
        "is_glm_loop_config",
        "_expand_exclusion_name",
        "normalize_glm_loop_weight_name",
        "_LOOP_LAYOUT_FIELDS",
        "_VISION_PREFIX",
        "_LANGUAGE_PREFIX",
        "GLM_LOOP_ARCHITECTURE",
        "GLM_LOOP_NEXTN_ARCHITECTURE",
        "LAYER_NAME_RE",
    },
    env,
)
model = _parts(
    "models/glm_loop/model.py",
    {"_GATE_RE", "alias_module_parameters", "remap_glm_loop_weight_name"},
    env,
)
alias_module_parameters = model.alias_module_parameters
remap_glm_loop_weight_name = model.remap_glm_loop_weight_name
resolve_glm_loop_layout = config.resolve_glm_loop_layout
_expand_exclusion_name = config._expand_exclusion_name


def swiglu_clamped(y, limit):
    def original(x, bound):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate.clamp(max=bound)) * up.clamp(-bound, bound)

    return hooks.around_swiglu(original, y, limit)


_mrope_head_layout = _parts(
    "models/glm_loop/rotary.py", {"_mrope_head_layout"}, env
)._mrope_head_layout


class TestLoopConfig(unittest.TestCase):
    def test_wrapper_forwards_embedding_sharing_to_base_config(self):
        class BaseConfig:
            def __init__(self, tie_word_embeddings=False, **kwargs):
                self.tie_word_embeddings = tie_word_embeddings

        wrapper = _parts(
            "models/glm_loop/config.py",
            {"GlmLoopConfig", "_LOOP_LAYOUT_FIELDS"},
            dict(
                PretrainedConfig=BaseConfig,
                GlmLoopTextConfig=SimpleNamespace,
                GlmLoopVisionConfig=SimpleNamespace,
            ),
        ).GlmLoopConfig
        for tied in (True, False):
            with self.subTest(tied=tied):
                config = wrapper(
                    text_config=dict.fromkeys(wrapper._MIRRORED_TEXT_KEYS),
                    tie_word_embeddings=tied,
                )
                self.assertIs(config.tie_word_embeddings, tied)
                self.assertIs(config.text_config.tie_word_embeddings, tied)


class LoopDispatchTests(unittest.TestCase):
    def test_original_architecture_survives_shape_failure(self):
        config = SimpleNamespace(
            model_type="glm_loop", architectures=["GlmLoopForConditionalGeneration"]
        )
        runner = SimpleNamespace(hf_config=config, is_draft_model=False)

        def fail(obj):
            self.assertEqual(
                obj.hf_config.architectures, ["Glm5NextForConditionalGeneration"]
            )
            raise ValueError("shape")

        with self.assertRaises(ValueError):
            hooks.around_shapes(fail, runner)
        self.assertIs(runner.hf_config, config)

    def test_repack_only_one_copy_and_rebind(self):
        calls = []
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="glm_loop"),
            snapshot_shared_sources=lambda: calls.append("snapshot"),
            rebind_shared_parameters=lambda: calls.append("rebind"),
        )
        source = object()
        alias = SimpleNamespace(quantized_parameters_are_shared=True)
        self.assertEqual(
            list(hooks.around_modules(lambda m: [(source, 1), (alias, 2)], model)),
            [(source, 1)],
        )
        self.assertEqual(calls, ["snapshot", "rebind"])


class TestLoopLayout(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            model_type="glm_loop_text",
            loop_prelude_layers=1,
            loop_layers=2,
            loop_cycles=3,
            loop_coda_layers=1,
        )
        self.layout = resolve_glm_loop_layout(self.config)

    def test_physical_layers_and_exclusions_expand_together(self):
        self.assertEqual(self.layout.effective_to_physical, (0, 1, 2, 1, 2, 1, 2, 3))
        self.assertEqual(self.layout.alias_pairs, ((3, 1), (4, 2), (5, 1), (6, 2)))
        self.assertEqual(
            _expand_exclusion_name(
                "model.language_model.layers.1.self_attn", self.layout
            ),
            [f"model.layers.{i}.self_attn" for i in (1, 3, 5)],
        )
        self.assertEqual(
            remap_glm_loop_weight_name("model.layers.3.weight", self.layout),
            "model.layers.7.weight",
        )
        self.assertIsNone(
            remap_glm_loop_weight_name("model.layers.4.weight", self.layout)
        )

    def test_late_cycles_share_parameters(self):
        first = torch.nn.Sequential(torch.nn.Linear(2, 3))
        later = torch.nn.Sequential(torch.nn.Linear(2, 3))
        alias_module_parameters(later, first)
        self.assertIs(later[0].weight, first[0].weight)
        self.assertIs(later[0].bias, first[0].bias)

    def test_coda_required_and_regular_models_untouched(self):
        self.config.loop_coda_layers = 0
        with self.assertRaises(ValueError):
            resolve_glm_loop_layout(self.config)
        self.assertIsNone(resolve_glm_loop_layout(SimpleNamespace(model_type="other")))


class TestMropeHeadStrides(unittest.TestCase):
    def test_sliced_mla_heads_have_independent_strides(self):
        query = torch.empty(2, 8, 192)[..., -64:]
        key = torch.empty(2, 2, 128)[..., -64:]
        self.assertEqual(_mrope_head_layout(query, 64), (8, 192))
        self.assertEqual(_mrope_head_layout(key, 64), (2, 128))

    def test_legacy_flattened_and_contiguous_heads(self):
        x = torch.empty(2, 8, 64)
        for view in (x, x.flatten(1)):
            self.assertEqual(_mrope_head_layout(view, 64), (8, 64))

    def test_unsupported_layouts_are_not_silently_addressed(self):
        for view in (torch.empty(3, 65), torch.empty(2, 3, 128)[..., ::2]):
            with self.assertRaises(ValueError):
                _mrope_head_layout(view, 64)


class TestVisionSwiGLU(unittest.TestCase):
    def test_omitted_limit_preserves_unclamped_activation(self):
        gate = torch.tensor([[-5.0, 4.0]])
        up = torch.tensor([[3.0, -4.0]])
        y = torch.cat((gate, up), dim=-1)
        torch.testing.assert_close(swiglu_clamped(y, None), F.silu(gate) * up)

    def test_finite_limit_clamps_gate_only_from_above(self):
        y = torch.tensor([[-5.0, 4.0, 3.0, -4.0]])
        expected = F.silu(torch.tensor([[-5.0, 2.0]])) * torch.tensor([[2.0, -2.0]])
        torch.testing.assert_close(swiglu_clamped(y, 2.0), expected)
