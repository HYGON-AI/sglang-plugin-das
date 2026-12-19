# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""An embedding that w8a8_int8 ignores gets a method that can embed.

SGLang 1.0.0's W8A8Int8Config answers UnquantizedLinearMethod for every layer on its ignore
list (layers/quantization/w8a8_int8.py), and VocabParallelEmbedding refuses a method without
an embedding operation when it is built: "The class UnquantizedLinearMethod must implement
the 'embedding' method, see UnquantizedEmbeddingMethod." MiMo-V2-Flash-Channel-INT8 with
--quantization w8a8_int8 keeps its embedding on that list, so both of its rows of model CI
run 50323516945 (2026-12-18) died at build time. The plugin's config-level hook gives such
an embedding UnquantizedEmbeddingMethod and leaves every other answer as the config gave it.
The host stands in as classes of this test's own; the last case runs on the real host when it
is installed.
"""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/quantization/registry.py"
TARGET = "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8Config.get_quant_method"


class UnquantizedEmbeddingMethod:
    def embedding(self, layer, input_):
        return "embedded"


class UnquantizedLinearMethod:
    def apply(self, layer, *args):
        return "applied"


class VocabParallelEmbedding:
    pass


class ParallelLMHead(VocabParallelEmbedding):
    pass


class LinearBase:
    pass


Int8LinearMethod = type("W8A8Int8LinearMethod", (), {})


def host():
    """The two modules the hook imports, with the stand-ins in place of the host's classes."""
    modules = {
        name: ModuleType(name)
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.quantization",
            "sglang.srt.layers.quantization.unquant",
            "sglang.srt.layers.vocab_parallel_embedding",
        )
    }
    modules["sglang.srt.layers.quantization.unquant"].UnquantizedLinearMethod = (
        UnquantizedLinearMethod
    )
    modules["sglang.srt.layers.quantization.unquant"].UnquantizedEmbeddingMethod = (
        UnquantizedEmbeddingMethod
    )
    modules["sglang.srt.layers.vocab_parallel_embedding"].VocabParallelEmbedding = (
        VocabParallelEmbedding
    )
    return modules


def named(source, name):
    """Function ``name`` from ``source`` with its annotations left as written."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[]))
    return compile(module, str(source), "exec")


def around_get_quant_method():
    namespace = {}
    exec(named(SOURCE, "around_get_quant_method"), namespace)
    return namespace["around_get_quant_method"]


def registered(source):
    """(target, hook, type) for every HookRegistry.register in the source's register_hooks."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks"
    )
    return [
        (ast.literal_eval(call.args[0]), call.args[1].id, call.args[2].attr)
        for call in ast.walk(function)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "HookRegistry.register"
    ]


class IgnoredEmbeddingTests(unittest.TestCase):
    def answer(self, given, layer, prefix, modules):
        """What a config's get_quant_method comes back with once the hook is around it; the two
        modules the hook imports are ``modules`` (the stand-ins, or nothing on the real host)."""
        hook = around_get_quant_method()
        with mock.patch.dict(sys.modules, modules):
            return hook(lambda config, layer, prefix: given, object(), layer, prefix=prefix)

    def test_an_ignored_embedding_gets_the_method_that_can_embed(self):
        answer = self.answer(
            UnquantizedLinearMethod(), VocabParallelEmbedding(), "model.embed_tokens", host()
        )
        self.assertIsInstance(answer, UnquantizedEmbeddingMethod)

    def test_an_ignored_linear_keeps_the_method_the_config_gave(self):
        given = UnquantizedLinearMethod()
        self.assertIs(self.answer(given, LinearBase(), "lm_head", host()), given)

    def test_a_lm_head_keeps_the_method_the_config_gave(self):
        # The host asks only a plain VocabParallelEmbedding for an embedding operation.
        given = UnquantizedLinearMethod()
        self.assertIs(self.answer(given, ParallelLMHead(), "lm_head", host()), given)

    def test_a_quantized_method_is_passed_through(self):
        given = Int8LinearMethod()
        self.assertIs(
            self.answer(given, VocabParallelEmbedding(), "model.embed_tokens", host()), given
        )

    def test_the_hook_is_registered_around_the_int8_config(self):
        self.assertIn((TARGET, "around_get_quant_method", "AROUND"), registered(SOURCE))

    def test_the_real_host_accepts_what_the_hook_gives_an_ignored_embedding(self):
        try:
            from sglang.srt.layers.quantization.base_config import method_has_implemented_embedding
            from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
            from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod as HostLinear
            from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding as Host
            from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
        except ImportError:
            self.skipTest("SGLang is not installed")
        config = W8A8Int8Config.from_config(
            {"quant_method": "w8a8_int8", "ignore": ["embed_tokens"]}
        )
        # What puts the embedding on upstream's ignore branch, and what that branch answers.
        self.assertTrue(
            should_ignore_layer(
                "model.embed_tokens",
                ignore=config.ignore,
                fused_mapping=config.packed_modules_mapping,
            )
        )
        self.assertFalse(method_has_implemented_embedding(HostLinear))
        answered = self.answer(HostLinear(), Host.__new__(Host), "model.embed_tokens", {})
        self.assertTrue(method_has_implemented_embedding(type(answered)))


if __name__ == "__main__":
    unittest.main()
