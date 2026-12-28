from __future__ import annotations

import ast
import functools
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


def _functions(path, *names):
    source = Path(__file__).resolve().parents[1] / "hcu_sglang" / path
    tree = ast.parse(source.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    module = ModuleType(path)
    module.__dict__.update(torch=torch, os=os, functools=functools)
    exec(compile(tree, str(source), "exec"), module.__dict__)
    return module


_backend = "models/deepseek/current_v4/hcu_backend/"
kernels = _functions(
    _backend + "lightop_indexer.py",
    "_skip_k100_fp4_schedule",
    "lightop_paged_indexer_available",
    "get_paged_mqa_logits_schedule",
    "_int32_lens",
    "_num_cus",
    "_lightop_modules",
    "_deepgemm_module",
)
kernels._SCHEDULE_BLOCK_KV = 64
kernels._fp4_paged_logits_backend = lambda: "lightop"
backend = _functions(
    _backend + "backend.py",
    "_gfx928_dense_logits",
    "_unpad_gfx928_logits",
    "_use_gfx928_paged_prefill",
    "_hcu_candidate_logits_available",
)
hip = _functions("models/deepseek/current_v4/execution/hip.py", "hc_post")
hip._is_gfx95_supported = False
hip.mhc_post_split_h = None
kernels._is_hcu = backend._is_hcu = hip._is_hcu = True
ops = _functions("layers/moe/ct_w4a8_triton.py", "_use_k100_route_gemv")
_use_k100_projection = _functions(
    "layers/quantization/dsv41_int8_service.py", "_use_k100_projection"
)._use_k100_projection


class TestOutputBuffer(unittest.TestCase):
    def test_paged_prefill_keeps_request_offsets_and_scales(self):
        def quantize(x, *, rne):
            self.assertTrue(rne)
            return torch.zeros((x.shape[0], 64), dtype=torch.uint8), torch.zeros(
                x.shape[0], dtype=torch.int32
            )

        def paged(
            q, sf, cache, weights, lengths, table, schedule, width, page_size, out
        ):
            self.assertIsNone(schedule)
            self.assertEqual(page_size, 64)
            self.assertEqual(table.tolist(), [[0, 1], [1, 1]])
            self.assertEqual(lengths.tolist(), [66, 6])
            pages = cache.view(2, -1)
            self.assertEqual(pages[1, 0].item(), 64)
            self.assertEqual(
                pages[1, 4096:].view(torch.int32)[:7].tolist(),
                [64, 65, 66, 67, 68, 69, 0x7F7F7F7F],
            )
            return torch.arange(width, dtype=torch.float32).repeat(2, 1)

        module = "hcu_sglang.models.deepseek.current_v4.hcu_backend.fp4_indexer"
        with patch.dict(
            sys.modules,
            {
                module: SimpleNamespace(quantize_fp4_indexer_tensor=quantize),
                "lightop": SimpleNamespace(
                    op=SimpleNamespace(paged_mqa_logits_fp4=paged)
                ),
            },
        ):
            results = backend._gfx928_dense_logits(
                (torch.empty(2, 1, 128), None),
                (
                    torch.arange(70, dtype=torch.uint8)
                    .view(70, 1)
                    .expand(-1, 64)
                    .contiguous(),
                    torch.arange(70, dtype=torch.int32),
                ),
                torch.ones((2, 1)),
                torch.tensor([63, 66]),
                torch.tensor([66, 70]),
                4,
            )
        torch.testing.assert_close(
            results,
            torch.tensor([[63.0, 64.0, 65.0, -torch.inf], [2.0, 3.0, 4.0, 5.0]]),
        )

    def test_padded_workspace_only_writes_the_current_view(self):
        scores = torch.arange(256, dtype=torch.float32).view(2, 128)
        workspace = torch.full((2, 8), -77.0)
        view = workspace[:, :4]
        result = backend._unpad_gfx928_logits(
            scores, torch.tensor([63, 2]), torch.tensor([4, 0]), 4, view
        )
        self.assertIs(result, view)
        torch.testing.assert_close(result[0], scores[0, 63:67])
        self.assertTrue(torch.isneginf(result[1]).all())
        self.assertTrue((workspace[:, 4:] == -77).all())


class TestPagedSchedule(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    def test_default_keeps_lightop_planner_on_k100(self):
        op = Mock()
        with (
            patch.object(torch.cuda, "get_device_properties") as properties,
            patch.object(kernels, "_num_cus", return_value=8),
            patch.object(kernels, "_lightop_modules", return_value=(op, None)),
        ):
            properties.return_value.gcnArchName = "gfx928"
            schedule = kernels.get_paged_mqa_logits_schedule(torch.tensor([64]))
            self.assertIs(schedule, op.get_paged_mqa_logits_fp4_metadata.return_value)
            properties.assert_not_called()

    def test_only_opted_in_k100_can_omit_legacy_metadata(self):
        op = SimpleNamespace(
            paged_mqa_logits_fp4=Mock(),
            get_paged_mqa_logits_fp4_metadata=Mock(),
            dsv41_candidate_block_table=Mock(),
        )
        attention = SimpleNamespace(PAGED_MQA_LOGITS_FP4_ABI=2)
        flags = Mock()
        flags.SGLANG_DSV41_HCU_INT8_INDEXER.get.return_value = False
        flags.SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER.get.return_value = True
        with (
            patch.object(kernels, "envs", flags, create=True),
            patch.object(kernels, "logger", Mock(), create=True),
            patch.object(kernels, "_REQUIRED_ABI", 2, create=True),
            patch.object(kernels, "_lightop_modules", return_value=(op, attention)),
            patch.object(torch.cuda, "get_device_properties") as properties,
        ):
            available = kernels.lightop_paged_indexer_available.__wrapped__
            for arch, flag, expected in (
                ("gfx928", "0", False),
                ("gfx936", "1", False),
                ("gfx928", "1", True),
            ):
                with (
                    self.subTest(arch=arch, flag=flag),
                    patch.dict(os.environ, SGLANG_HCU_K100_SKIP_FP4_SCHEDULE=flag),
                ):
                    properties.return_value.gcnArchName = arch
                    self.assertIs(available(), expected)

    @patch.dict(os.environ, SGLANG_HCU_K100_SKIP_FP4_SCHEDULE="1")
    def test_gfx928_bypasses_unsupported_planner(self):
        with (
            patch.object(kernels, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx928:xnack-"),
            ),
            patch.object(kernels, "_lightop_modules") as planner,
        ):
            self.assertIsNone(kernels.get_paged_mqa_logits_schedule(torch.tensor([1])))
            planner.assert_not_called()

    @patch.dict(os.environ, SGLANG_HCU_K100_SKIP_FP4_SCHEDULE="1")
    def test_explicit_deepgemm_uses_its_own_planner_on_k100(self):
        lens = torch.tensor([11, 23], dtype=torch.int32)
        with (
            patch.object(kernels, "_fp4_paged_logits_backend", return_value="deepgemm"),
            patch.object(kernels, "_deepgemm_module") as deepgemm,
            patch.object(kernels, "_lightop_modules") as lightop,
            patch.object(kernels, "_num_cus", return_value=8),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx928"),
            ),
        ):
            result = kernels.get_paged_mqa_logits_schedule(lens, rows_per_request=2)
            planner = deepgemm.return_value.get_paged_mqa_logits_fp4_metadata
            self.assertIs(result, planner.return_value)
            self.assertTrue(torch.equal(planner.call_args.args[0], lens))
            self.assertEqual(planner.call_args.args[1:], (64, 8, 2))
            lightop.assert_not_called()

    @patch.dict(os.environ, SGLANG_HCU_K100_SKIP_FP4_SCHEDULE="1")
    def test_gfx936_keeps_native_metadata(self):
        lens = torch.tensor([64], dtype=torch.int32)
        with (
            patch.object(kernels, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx936"),
            ),
            patch.object(kernels, "_num_cus", return_value=8),
            patch.object(kernels, "_lightop_modules") as modules,
        ):
            op = modules.return_value.op
            modules.return_value = (op, None)
            self.assertIs(
                kernels.get_paged_mqa_logits_schedule(lens),
                op.get_paged_mqa_logits_fp4_metadata.return_value,
            )
            op.get_paged_mqa_logits_fp4_metadata.assert_called_once()


class TestPagedPrefill(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    def test_default_keeps_dense_prefill_and_candidate_blocks(self):
        attention = ModuleType("lightop.attention")
        attention.fp8_fp4_mqa_logits = SimpleNamespace(supports_candidate_blocks=True)
        with (
            patch.dict(sys.modules, {"lightop.attention": attention}),
            patch.object(torch.cuda, "get_device_properties") as properties,
        ):
            properties.return_value.gcnArchName = "gfx928"
            self.assertFalse(backend._use_gfx928_paged_prefill())
            self.assertTrue(backend._hcu_candidate_logits_available())
            properties.assert_not_called()

    @patch.dict(os.environ, SGLANG_HCU_K100_PAGED_PREFILL="1")
    def test_paged_prefill_does_not_select_other_devices(self):
        with patch.object(torch.cuda, "get_device_properties") as properties:
            for arch in ("gfx936", "gfx938", "gfx950"):
                properties.return_value.gcnArchName = arch
                self.assertFalse(backend._use_gfx928_paged_prefill())

    def test_adjacent_requests_and_chunk_boundary(self):
        scores = torch.arange(257 * 192, dtype=torch.float32).reshape(257, 192)
        offsets = torch.arange(257, dtype=torch.int32) % 64
        offsets[-1] = 1
        lengths = torch.full((257,), 66, dtype=torch.int32)
        lengths[0] = 0
        lengths[-1] = 1
        result = backend._unpad_gfx928_logits(scores, offsets, lengths, 68)
        self.assertEqual(result.shape, (257, 68))
        for row, (offset, length) in enumerate(zip(offsets.tolist(), lengths.tolist())):
            with self.subTest(row=row):
                torch.testing.assert_close(
                    result[row, :length], scores[row, offset : offset + length]
                )
                self.assertTrue(torch.isneginf(result[row, length:]).all())

    @patch.dict(os.environ, SGLANG_HCU_K100_PAGED_PREFILL="1")
    def test_candidate_blocks_are_not_requested_on_k100(self):
        with (
            patch.object(backend, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx928:xnack+"),
            ),
        ):
            self.assertTrue(backend._use_gfx928_paged_prefill())
            self.assertFalse(backend._hcu_candidate_logits_available())


class TestMHCPost(unittest.TestCase):
    def _run(self, arch, rows, width=5120, mult=4):
        x = torch.empty((rows, width))
        residual = torch.empty((rows, mult, width))
        with (
            patch.object(hip, "_is_hcu", True),
            patch.object(hip, "_is_gfx95_supported", False),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=arch),
            ),
            patch.object(hip, "mhc_post_split_h", return_value=residual) as split,
        ):
            result = hip.hc_post(SimpleNamespace(mult=mult), x, residual, None, None)
            return result, split

    @patch.dict(os.environ, clear=True)
    def test_default_keeps_k100_fallback(self):
        result, split = self._run("gfx928", 3)
        self.assertIsNone(result)
        split.assert_not_called()

    @patch.dict(os.environ, SGLANG_HCU_K100_MHC_SPLIT_H="1")
    def test_gfx928_split_and_empty_batch(self):
        result, split = self._run("gfx928:xnack-", 3)
        self.assertEqual(result.shape, (3, 4, 5120))
        self.assertEqual(split.call_args.kwargs["block_size"], 1024)
        result, split = self._run("gfx928", 0)
        self.assertEqual(result.shape, (0, 4, 5120))
        split.assert_not_called()

    @patch.dict(os.environ, SGLANG_HCU_K100_MHC_SPLIT_H="1")
    def test_other_shapes_and_devices_do_not_select_split(self):
        for args in (("gfx936", 3), ("gfx928", 3, 4096), ("gfx928", 3, 5120, 2)):
            result, split = self._run(*args)
            self.assertIsNone(result)
            split.assert_not_called()


class TestK100Projection(unittest.TestCase):
    def _eligible(self, rows, device="gfx928", flag="1", **kwargs):
        x = SimpleNamespace(
            shape=(rows, 1, 4096), is_cuda=True, dtype=torch.bfloat16, device=0
        )
        args = dict(
            groups=1,
            rank=1024,
            output_dtype=torch.bfloat16,
            group_major=False,
            tile_n=None,
            algo_rank=None,
        )
        with (
            patch.dict("os.environ", {"SGLANG_HCU_K100_WO_A": flag}),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=device),
            ),
        ):
            return _use_k100_projection(x, **(args | kwargs))

    def test_measured_shapes_only(self):
        for rows in (1, 64, 512, 8192):
            self.assertTrue(self._eligible(rows))
        for rows in (0, 65, 513, 8193):
            self.assertFalse(self._eligible(rows))

    def test_disabled_other_architecture_and_explicit_tuning(self):
        for opts in (
            dict(flag="0"),
            dict(device="gfx936"),
            dict(tile_n=16),
            dict(algo_rank=0),
            dict(group_major=True),
            dict(rank=512),
            dict(output_dtype=torch.float16),
        ):
            self.assertFalse(self._eligible(8, **opts))


class TestK100RouteGemv(unittest.TestCase):
    def _eligible(
        self, rows=8, down=False, arch="gfx928", enabled="1", channels=1, experts=384
    ):
        top_k, n, k = (1, 5120, 288) if down else (6, 576, 5120)
        m = rows * 6 // top_k
        a = SimpleNamespace(
            is_cuda=True,
            device=0,
            dtype=torch.int8,
            shape=(m, k),
            is_contiguous=lambda: True,
        )
        with (
            patch.dict("os.environ", {"SGLANG_HCU_K100_ROUTE_GEMV": enabled}),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=arch),
            ),
            torch.device("meta"),
        ):
            return ops._use_k100_route_gemv(
                a,
                torch.empty(experts, n, k // 2, dtype=torch.uint8),
                torch.empty(rows, 6, n, dtype=torch.bfloat16),
                torch.empty(m, 1),
                torch.empty(experts, n, channels),
                torch.empty(rows, 6, dtype=torch.int32),
                top_k,
            )

    def test_both_expert_projections(self):
        self.assertTrue(self._eligible(1))
        self.assertTrue(self._eligible(48, down=True))

    def test_no_dispatch_outside_exact_shapes(self):
        for opts in (
            dict(enabled="0"),
            dict(rows=0),
            dict(rows=49),
            dict(channels=2),
            dict(arch="gfx938"),
            dict(experts=512),
        ):
            self.assertFalse(self._eligible(**opts))
