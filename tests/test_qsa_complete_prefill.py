# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "qsa_tp_rows_test_target",
    ROOT / "hcu_sglang/models/qwen/qsa_tp_rows.py",
)
T = importlib.util.module_from_spec(SPEC)
# Mirror the standalone loader in test_pd_trace_tuning.
SPEC.loader.exec_module(T)


class FakeVec:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def numel(self):
        total = 1
        for size in self.shape:
            total *= size
        return total


class CompletePrefillDispatchTests(unittest.TestCase):
    def _indexer(self, block_topk=512, ratio=4, token_topk=2048):
        return SimpleNamespace(
            block_topk=block_topk,
            compress_ratio=ratio,
            token_topk=token_topk,
        )

    def test_complete_prefill_bypasses_original_and_index_select(self):
        sentinel = object()
        expand = Mock(return_value=sentinel)
        qsa_order = ModuleType("hcu_sglang.models.qwen.qsa_order")
        qsa_order.expand_complete_ordered_history = expand

        orig_inputs = Mock(side_effect=AssertionError("index_select fallback must not run"))
        orig_select = Mock(side_effect=AssertionError("select_prefill_tokens must not run"))

        starts = FakeVec((6,))
        ends = FakeVec((6,))
        positions = FakeVec((6,))
        lengths = FakeVec((6,))
        q = FakeVec((6, 4, 128))
        wrapped = T.CompletePrefillInputs(object(), object(), 0, positions, orig_inputs)

        with patch.dict(sys.modules, {"hcu_sglang.models.qwen.qsa_order": qsa_order}):
            result = T.around_select_prefill_tokens(
                orig_select, self._indexer(), q, wrapped, starts, ends, positions, lengths
            )

        self.assertIs(result, sentinel)
        expand.assert_called_once_with(starts, ends, positions, lengths, 4, 2048)
        orig_inputs.assert_not_called()
        orig_select.assert_not_called()

    def test_contract_mismatch_falls_back_to_original_inputs_and_select(self):
        fallback_keys = object()
        fallback_starts = object()
        fallback_ends = object()
        fallback_result = object()
        orig_inputs = Mock(return_value=(fallback_keys, fallback_starts, fallback_ends, None))
        orig_select = Mock(return_value=fallback_result)

        positions = FakeVec((4,))
        lengths = FakeVec((4,))
        q = FakeVec((4, 4, 128))
        meta = object()
        wrapped = T.CompletePrefillInputs(object(), meta, 3, positions, orig_inputs)

        result = T.around_select_prefill_tokens(
            orig_select,
            self._indexer(block_topk=512, ratio=4, token_topk=1024),
            q,
            wrapped,
            FakeVec((4,)),
            FakeVec((4,)),
            positions,
            lengths,
        )

        self.assertIs(result, fallback_result)
        orig_inputs.assert_called_once_with(meta, 3, positions)
        orig_select.assert_called_once_with(
            self._indexer(block_topk=512, ratio=4, token_topk=1024),
            q,
            fallback_keys,
            fallback_starts,
            fallback_ends,
            positions,
            lengths,
        )


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch required")
class CompleteOrderedHistoryParityTests(unittest.TestCase):
    def _reference_descending(self, starts, ends, positions, lengths, ratio, token_topk):
        rows = ends.numel()
        final_topk = token_topk + ratio - 1
        out = torch.full((rows, final_topk), -1, dtype=torch.int32, device=ends.device)
        for r in range(rows):
            cb = max(0, int(ends[r]) - int(starts[r]))
            ct = min(cb * ratio, token_topk)
            seq_len = int(lengths[r])
            visible = int(positions[r]) + 1
            tail_start = (visible // ratio) * ratio
            tail_end = min(visible, seq_len)
            tokens = list(range(min(ct, seq_len)))
            if tail_end > tail_start:
                tokens.extend(range(tail_start, tail_end))
            tokens.sort(reverse=True)
            if tokens:
                out[r, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32, device=ends.device)
        return out

    def _run_parity(self, device):
        from hcu_sglang.models.qwen.qsa_order import expand_complete_ordered_history

        ratio, block_topk = 4, 8
        token_topk = block_topk * ratio
        lengths = torch.tensor([1, 4, 5, 10, 32, 35, 8], dtype=torch.int64, device=device)
        positions = torch.tensor([0, 3, 4, 9, 31, 34, 10], dtype=torch.int64, device=device)
        starts = torch.tensor([0, 0, 1, 2, 4, 12, 20], dtype=torch.int32, device=device)
        visible_blocks = (positions + 1) // ratio
        max_blocks = lengths // ratio
        ends = starts + torch.minimum(visible_blocks, max_blocks).to(torch.int32)

        actual = expand_complete_ordered_history(
            starts, ends, positions, lengths, ratio, token_topk
        )
        expected = self._reference_descending(
            starts, ends, positions, lengths, ratio, token_topk
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        empty = expand_complete_ordered_history(
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            ratio,
            token_topk,
        )
        self.assertEqual(empty.shape, (0, token_topk + ratio - 1))
        self.assertEqual(empty.dtype, torch.int32)

    def test_cpu_parity(self):
        self._run_parity("cpu")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "GPU required")
    def test_gpu_matches_around_expand_blocks(self):
        from hcu_sglang.models.qwen.qsa_order import (
            around_expand_blocks,
            expand_complete_ordered_history,
        )

        self._run_parity("cuda")
        ratio, block_topk = 4, 512
        token_topk = block_topk * ratio
        lengths = torch.tensor([1, 4, 5, 10, 2048, 2051, 8], dtype=torch.int64, device="cuda")
        positions = torch.tensor([0, 3, 4, 9, 2047, 2050, 10], dtype=torch.int64, device="cuda")
        starts = torch.tensor([0, 0, 1, 2, 4, 516, 1028], dtype=torch.int32, device="cuda")
        counts = torch.minimum((positions + 1) // ratio, lengths // ratio).to(torch.int32)
        ends = starts + counts
        blocks = torch.full((lengths.numel(), block_topk), -1, dtype=torch.int32, device="cuda")
        for r in range(lengths.numel()):
            c = int(counts[r])
            if c:
                blocks[r, :c] = torch.arange(c, dtype=torch.int32, device="cuda")

        actual = expand_complete_ordered_history(
            starts, ends, positions, lengths, ratio, token_topk
        )
        expected = around_expand_blocks(None, blocks, positions, lengths, ratio, token_topk)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
