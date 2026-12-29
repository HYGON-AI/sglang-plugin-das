from __future__ import annotations

import ast
import os
from pathlib import Path
import unittest

import torch


@unittest.skipUnless(
    os.environ.get("TRITON_INTERPRET") == "1" or torch.cuda.is_available(),
    "requires Triton interpreter or a GPU",
)
class TestIndexPoolExpand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import triton
        import triton.language as tl

        path = (
            Path(__file__).resolve().parents[1]
            / "hcu_sglang/models/hy4_flash/indexpool.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        tree.body = [
            node
            for node in tree.body
            if getattr(node, "name", "") in {"_expand_kernel", "indexpool_expand"}
        ]
        namespace = dict(
            torch=torch, triton=triton, tl=tl, _PAGE_TABLE_ARGS=("pages_stride", "num_pages"),
            __name__=__name__,
        )
        exec(compile(tree, str(path), "exec"), namespace)
        cls.expand = staticmethod(namespace["indexpool_expand"])

    def test_index_order_paged_and_ragged(self):
        device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
        # Paged kernels expect a unit column stride and may use a padded row stride.
        pages = torch.arange(72, dtype=torch.int32, device=device).reshape(2, 36)[:, 2:]
        rows = [0, 1, 1, 0]
        positions = [65, 64, -1, 2047]
        offsets = [500, 900, 1200, 2000]
        groups = [[15, 2, -1, 16], [0, 15, 20, -1], [1, 0, -1, 4], list(range(510, -1, -1))]
        masked_groups = [{2}, {0}, set(), {37}]
        picked = torch.full((4, 511), -1, dtype=torch.int32)
        values = torch.full((4, 511), float("-inf"), dtype=torch.float32)
        for row, candidates in enumerate(groups):
            picked[row, :len(candidates)] = torch.tensor(candidates, dtype=torch.int32)
            for col, group in enumerate(candidates):
                if group not in masked_groups[row]:
                    values[row, col] = 0.0

        picked = picked.to(device)
        values = values.to(device)
        row_to_batch = torch.tensor(rows, device=device)
        pos_tensor = torch.tensor(positions, device=device)
        offsets_tensor = torch.tensor(offsets, device=device)
        page_table = pages.cpu().tolist()
        for ragged in (False, True):
            for with_values in (False, True):
                with self.subTest(ragged=ragged, with_values=with_values):
                    expected = []
                    for row, (position, candidates) in enumerate(zip(positions, groups)):
                        upper = max(0, position // 4)
                        tokens = [
                            group * 4 + lane
                            for group in candidates
                            if 0 <= group < upper
                            and (not with_values or group not in masked_groups[row])
                            for lane in range(4)
                        ]
                        tokens += list(range(upper * 4, position + 1))
                        if ragged:
                            slots = [offsets[row] + tok for tok in tokens]
                        else:
                            slots = [
                                page_table[rows[row]][tok // 64] * 64 + tok % 64
                                for tok in tokens
                            ]
                        expected.append(slots + [-1] * (2048 - len(slots)))

                    actual = self.expand(
                        picked, values if with_values else None, pos_tensor, pages,
                        row_to_batch, offsets_tensor if ragged else None, 2048,
                    )
                    torch.testing.assert_close(
                        actual.cpu(), torch.tensor(expected, dtype=torch.int32),
                        rtol=0, atol=0,
                    )
