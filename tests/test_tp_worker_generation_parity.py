# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's copy of the worker entry stays callable by the upstream callers.

``hcu_sglang/encoder_swa_worker.py`` replaces
``TpModelWorker.forward_batch_generation`` with a module-level copy. The copy
was upstream v0.5.22's method; upstream v1.0.0 replaced ``return_kv_loc_plan``
with ``pp_loras`` / ``return_iteration_ids`` / ``input_ids_from_graph``, so the
scheduler's first forward died on ``TypeError: forward_batch_generation() got
an unexpected keyword argument 'pp_loras'``. The copy is resynced from the
v1.0.0 method; v1.0.1 replaces overlap-delay sampling with beam placeholders and
sampling-barrier token propagation. These tests read the installed upstream
without importing it.
"""

import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "hcu_sglang" / "encoder_swa_worker.py"


def body_function(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError("%s has no function %s" % (path, name))


def method(path, cls, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError("%s has no %s.%s" % (path, cls, name))


def first_function(source):
    """The first function of ``source``."""
    return ast.parse(source).body[0]


def parameters(node, skip_self):
    """(name, default) of every named parameter in order, plus whether **kwargs is taken."""
    args = node.args
    assert not args.posonlyargs and args.vararg is None, node.name
    # the AST hangs the defaults off the last positional parameters
    positional = list(zip(args.args, [None] * (len(args.args) - len(args.defaults)) + list(args.defaults)))
    pairs = [(arg.arg, ast.dump(default) if default is not None else None)
             for arg, default in positional[1 if skip_self else 0:]]
    pairs += [(arg.arg, ast.dump(default) if default is not None else None)
              for arg, default in zip(args.kwonlyargs, args.kw_defaults)]
    return pairs, args.kwarg is not None


def init_new_keywords(node):
    """Names of the keywords the function passes to ``ForwardBatch.init_new``."""
    found = set()
    for call in ast.walk(node):
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "init_new"
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "ForwardBatch"):
            found.update(kw.arg for kw in call.keywords)
    assert found, "no ForwardBatch.init_new call in %s" % node.name
    return found


def call_names(node):
    names = set()
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        if isinstance(call.func, ast.Name):
            names.add(call.func.id)
        elif isinstance(call.func, ast.Attribute):
            names.add(call.func.attr)
    return names


def sample_keywords(node):
    keywords = set()
    for call in ast.walk(node):
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "sample"):
            keywords.update(keyword.arg for keyword in call.keywords)
    return keywords


def self_attributes(node):
    return {
        subnode.attr for subnode in ast.walk(node)
        if isinstance(subnode, ast.Attribute)
        and isinstance(subnode.value, ast.Name) and subnode.value.id == "self"
    }


class ParameterReadingTests(unittest.TestCase):
    """``parameters`` against signatures it will meet, without an upstream tree."""

    def test_defaults_belong_to_the_last_parameters(self):
        pairs, takes_kwargs = parameters(first_function("def f(self, a, b=1, *, c, d=2, **kw): pass"), skip_self=True)
        self.assertEqual(pairs, [("a", None), ("b", "Constant(value=1)"), ("c", None), ("d", "Constant(value=2)")])
        self.assertTrue(takes_kwargs)

    def test_the_first_parameter_stays_unless_self_is_skipped(self):
        pairs, _ = parameters(first_function("def f(original, self, a, b=None): pass"), skip_self=False)
        self.assertEqual(pairs, [("original", None), ("self", None), ("a", None), ("b", "Constant(value=None)")])

    def test_a_signature_without_defaults_is_not_read_as_empty(self):
        self.assertEqual(parameters(first_function("def f(self, a, b): pass"), skip_self=True),
                         ([("a", None), ("b", None)], False))

    def test_a_renamed_trailing_parameter_is_seen(self):
        upstream, _ = parameters(first_function("def f(self, a, b=None): pass"), skip_self=True)
        renamed, _ = parameters(first_function("def f(self, a, c=None): pass"), skip_self=True)
        self.assertNotEqual(renamed, upstream)


class WorkerGenerationCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("sglang is not installed: the upstream signature is unknown")
        cls.upstream = Path(next(iter(spec.submodule_search_locations))) / "srt" / "managers" / "tp_worker.py"

    def test_copy_takes_every_parameter_the_upstream_method_takes(self):
        expected, _ = parameters(method(self.upstream, "TpModelWorker", "forward_batch_generation"), skip_self=True)
        ours, takes_kwargs = parameters(body_function(COPY, "forward_batch_generation"), skip_self=True)
        self.assertFalse(takes_kwargs, "the copy names its parameters: a new upstream keyword must be seen here")
        # the upstream parameters come first, same names, same order, same defaults; then the HCU additions
        self.assertEqual(ours[: len(expected)], expected,
                         "hcu_sglang/encoder_swa_worker.py is behind %s: resync it from the upstream method"
                         % self.upstream)
        for name, default in ours[len(expected):]:
            self.assertIsNotNone(default, "HCU addition %r must keep its default" % name)
        self.assertEqual([name for name, _ in ours[len(expected):]], ["return_hidden_states_before_norm"])

    def test_copy_passes_every_keyword_to_init_new(self):
        expected = init_new_keywords(method(self.upstream, "TpModelWorker", "forward_batch_generation"))
        ours = init_new_keywords(body_function(COPY, "forward_batch_generation"))
        self.assertLessEqual(expected, ours,
                             "ForwardBatch.init_new takes a keyword the copy no longer passes")
        self.assertIn("return_hidden_states_before_norm", ours)

    def test_copy_preserves_the_current_sampling_contract(self):
        upstream = method(self.upstream, "TpModelWorker", "forward_batch_generation")
        ours = body_function(COPY, "forward_batch_generation")
        self.assertLessEqual(sample_keywords(upstream), sample_keywords(ours))
        self.assertLessEqual(
            {"is_beam_only_batch", "_samples_behind_barrier"},
            call_names(ours),
        )
        self.assertNotIn("enable_overlap", self_attributes(ours))

    def test_hook_forwards_every_argument(self):
        node = body_function(COPY, "around_generation")
        self.assertEqual([arg.arg for arg in node.args.args], ["original", "self"])
        self.assertIsNotNone(node.args.vararg, "the hook must forward positional arguments it does not name")
        self.assertIsNotNone(node.args.kwarg, "the hook must forward keywords it does not name")


if __name__ == "__main__":
    unittest.main()
