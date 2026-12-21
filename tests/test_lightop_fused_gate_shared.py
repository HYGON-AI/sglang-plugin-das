# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The LightOp fused gate only launches configurations it has validated.

``topk=9, shared=1`` (eight routed experts plus one shared slot) is not one of
them, while ``topk=8, shared=0`` is. Model CI run 50821365185 lost every
GLM-5.x TP8 row and the GLM-4.7 TP8 row at startup on that error.
"""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS


ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang/layers"


def load_function(path, name, **namespace):
    source = ROOT / path
    tree = ast.parse(source.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    tree.body = [ast.parse("from __future__ import annotations").body[0], fn]
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace[name]


class Tensor:
    """Smallest stand-in for the gate's [tokens, topk] outputs."""

    def __init__(self, rows, dtype):
        self.rows = rows
        self.dtype = dtype

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]))


def pad(tensor, spec, value):
    return Tensor([row + [value] * spec[1] for row in tensor.rows], tensor.dtype)


class Gate:
    def __init__(self, num_experts):
        self.num_experts = num_experts
        self.calls = []

    def __call__(self, gating_output, correction_bias, *tail):
        self.calls.append(tail)
        topk = tail[2]
        return (
            Tensor([[0.5] * topk, [0.5] * topk], "float32"),
            Tensor([list(range(topk)), list(range(topk))], "int32"),
        )


def routing(num_experts):
    gate = Gate(num_experts)
    route = load_function(
        "moe/topk_source.py",
        "_lightop_moe_fused_gate_with_shared",
        _lightop_moe_fused_gate_validated=load_function(
            "moe/topk_source.py", "_lightop_moe_fused_gate_validated"
        ),
        fused_shared_expert_weight=lambda *, routed_scaling_factor, fused_in_topk: (
            1.0 if fused_in_topk or not routed_scaling_factor else 1.0 / routed_scaling_factor
        ),
        F=NS(pad=pad),
    )
    logits = NS(shape=(2, num_experts))
    return gate, lambda *tail: route(logits, None, *tail, gate=gate)


class LightOpFusedGateSharedTests(unittest.TestCase):
    def test_validated_table_mirrors_the_lightop_launch_guard(self):
        validated = load_function("moe/topk_source.py", "_lightop_moe_fused_gate_validated")
        # (experts, groups, topk_group, topk, shared) -> launched by LightOp
        cases = [
            ((256, 1, 1, 8, 0), True),
            ((160, 1, 1, 8, 0), True),
            ((256, 1, 1, 8, 1), True),
            ((256, 1, 1, 9, 1), False),
            ((160, 1, 1, 9, 1), False),
            ((254, 2, 1, 7, 2), True),
            ((254, 2, 1, 14, 2), True),
            ((254, 2, 1, 7, 1), False),
            ((896, 1, 1, 16, 0), True),
            ((896, 1, 1, 16, 1), False),
            ((128, 4, 1, 8, 1), True),
            ((256, 8, 2, 8, 1), True),
            ((384, 8, 1, 8, 0), True),
            ((384, 8, 1, 8, 1), False),
            ((384, 8, 1, 1, 0), False),
            ((64, 1, 1, 8, 0), False),
            ((255, 1, 1, 8, 0), False),
            ((256, 1, 1, 16, 0), False),
            ((256, 1, 1, 8, 8), False),
            ((256, 2, 3, 8, 0), False),
            ((250, 2, 1, 8, 0), False),
            ((256, None, 1, 8, 1), False),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(validated(*args), expected)

    def test_unvalidated_shared_shape_routes_routed_only_and_appends(self):
        for num_experts in (256, 160):
            with self.subTest(num_experts=num_experts):
                gate, route = routing(num_experts)
                weights, ids = route(1, 1, 9, 1, 2.827, True)
                # 8 routed experts go through the validated shape, shared=0.
                self.assertEqual(gate.calls, [(1, 1, 8, 0, 2.827, True)])
                self.assertEqual(ids.shape, (2, 9))
                self.assertEqual(weights.shape, (2, 9))
                self.assertEqual([row[-1] for row in ids.rows], [num_experts] * 2)
                self.assertEqual([row[-1] for row in weights.rows], [1.0] * 2)

    def test_shared_weight_cancels_a_later_routed_scaling(self):
        gate, route = routing(256)
        weights, _ = route(1, 1, 9, 1, 2.827, False)
        self.assertEqual([row[-1] for row in weights.rows], [1.0 / 2.827] * 2)

    def test_two_shared_slots_append_two_columns(self):
        gate, route = routing(256)
        weights, ids = route(1, 1, 10, 2, 2.5, True)
        self.assertEqual(gate.calls, [(1, 1, 8, 0, 2.5, True)])
        self.assertEqual([row[-2:] for row in ids.rows], [[256, 256]] * 2)
        self.assertEqual(weights.shape, (2, 10))

    def test_validated_shapes_reach_the_gate_unchanged(self):
        for tail in ((1, 1, 8, 0, 2.827, True), (1, 1, 8, 1, 2.827, True)):
            with self.subTest(tail=tail):
                gate, route = routing(256)
                _, ids = route(*tail)
                self.assertEqual(gate.calls, [tail])
                self.assertEqual(ids.shape, (2, tail[2]))

    def test_unvalidated_routed_shape_is_left_to_lightop_to_report(self):
        # 64 experts are not a LightOp shape at all: keep the original call so
        # LightOp names the configuration it rejected.
        for tail in ((1, 1, 9, 1, 2.827, True), (1, 1, 8, 1, 2.827, True)):
            with self.subTest(tail=tail):
                gate, route = routing(64)
                _, ids = route(*tail)
                self.assertEqual(gate.calls, [tail])
                self.assertEqual(ids.shape, (2, tail[2]))

    def test_lightop_branch_of_the_gpu_router_goes_through_the_split(self):
        tree = ast.parse((ROOT / "moe/topk_source.py").read_text(encoding="utf-8"))
        gpu = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "biased_grouped_topk_gpu"
        )
        direct = [
            n
            for n in ast.walk(gpu)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "hcu_moe_fused_gate"
        ]
        split = [
            n
            for n in ast.walk(gpu)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_lightop_moe_fused_gate_with_shared"
        ]
        self.assertEqual(direct, [])
        self.assertEqual(len(split), 1)
        # gating_output, correction_bias, groups, topk_group, topk, shared, scale, flag
        self.assertEqual(len(split[0].args), 8)


if __name__ == "__main__":
    sys.exit(unittest.main())
