from __future__ import annotations
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
import torch
from unittest.mock import Mock
from hcu_sglang.models.hy4_dfly import hooks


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


_block_accept_tokens = _parts(
    "models/hy4_dfly/worker.py", {"_block_accept_tokens"}, dict(torch=torch)
)._block_accept_tokens
split_dfly_drafts_for_verify = _parts(
    "models/hy4_dfly/draft_utils.py",
    {"split_dfly_drafts_for_verify"},
    dict(torch=torch),
).split_dfly_drafts_for_verify


class TestDFlyPlugin(unittest.TestCase):
    def test_embedded_draft_defaults_and_explicit_batch_limit(self):
        cfg = SimpleNamespace(
            speculative_num_draft_tokens=None,
            speculative_draft_model_path=None,
            max_running_requests=None,
        )
        hooks.resolve_settings(cfg)
        self.assertEqual(cfg.max_running_requests, 48)
        self.assertEqual(cfg.speculative_num_draft_tokens, 6)
        self.assertEqual(cfg.speculative_eagle_topk, 1)
        self.assertEqual(cfg.speculative_num_steps, 1)
        self.assertFalse(cfg.enable_mixed_chunk)
        cfg.max_running_requests = 8
        cfg.speculative_num_draft_tokens = 4
        hooks.resolve_settings(cfg)
        self.assertEqual(cfg.max_running_requests, 8)
        self.assertEqual(cfg.speculative_num_draft_tokens, 4)

    def test_reject_incompatible_external_draft_and_empty_block(self):
        cfg = SimpleNamespace(
            speculative_num_draft_tokens=1, speculative_draft_model_path=None
        )
        with self.assertRaisesRegex(ValueError, "at least two"):
            hooks.resolve_settings(cfg)
        cfg.speculative_num_draft_tokens = 4
        cfg.speculative_draft_model_path = "/other"
        with self.assertRaisesRegex(ValueError, "embedded"):
            hooks.resolve_settings(cfg)

    def test_only_dfly_bypasses_external_draft_accounting_and_capture(self):
        delegate = Mock(return_value=True)
        algo = SimpleNamespace(name="DFLY")
        kvc = SimpleNamespace(spec_algorithm=algo)
        self.assertFalse(hooks.around_charge(delegate, kvc))
        self.assertIsNone(
            hooks.around_capture(delegate, spec_algorithm=algo, config=12)
        )
        delegate.assert_not_called()
        algo.name = "DFLASH"
        self.assertTrue(hooks.around_charge(delegate, kvc))
        delegate.assert_called_once_with(kvc)
        self.assertTrue(hooks.around_capture(delegate, spec_algorithm=algo, config=12))
        delegate.assert_called_with(spec_algorithm=algo, config=12)

    def test_prepare_verify_writes_target_slots_and_restores_lengths_on_error(self):
        path = (
            Path(__file__).resolve().parents[1] / "hcu_sglang/models/hy4_dfly/worker.py"
        )
        tree = ast.parse(path.read_text())
        tree.body = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_prepare_verify"
        ]
        self.assertEqual(len(tree.body), 1)
        verify = Mock()
        lens = torch.tensor([5, 11])
        batch = SimpleNamespace(seq_lens=lens, seq_lens_cpu=lens, seq_lens_sum=16)

        def fail_on_verify(b, worker, defer_metadata_init):
            self.assertEqual(b.seq_lens_cpu.tolist(), [8, 14])
            self.assertEqual(b.seq_lens_sum, 22)
            self.assertEqual(b.out_cache_loc.tolist(), [1, 2, 3, 7, 8, 9])
            raise RuntimeError("verify failed")

        verify.return_value.prepare_for_verify.side_effect = fail_on_verify
        env = dict(
            torch=torch,
            DFlashVerifyInput=verify,
            CaptureHiddenMode=SimpleNamespace(FULL=1),
            get_parallel=lambda: SimpleNamespace(attn_dp_enabled=False),
        )
        exec(compile(tree, str(path), "exec"), env)
        worker = SimpleNamespace(
            block_size=3,
            dfly_config=SimpleNamespace(mask_token_id=10),
            device="cpu",
            _block_offsets=torch.arange(3),
            _allocate_verify_slots=lambda b: torch.tensor([[1, 2, 3], [7, 8, 9]]),
            target_worker=object(),
        )
        with self.assertRaisesRegex(RuntimeError, "verify failed"):
            env["_prepare_verify"](
                worker, batch, SimpleNamespace(bonus_tokens=torch.tensor([2, 4]))
            )
        self.assertIs(batch.seq_lens_cpu, lens)
        self.assertEqual(batch.seq_lens_sum, 16)
        self.assertEqual(
            verify.call_args.kwargs["positions"].tolist(), [5, 6, 7, 11, 12, 13]
        )
        self.assertEqual(
            verify.call_args.kwargs["draft_token"].tolist(), [2, 10, 10, 4, 10, 10]
        )


class TestHy4DFlyVerify(unittest.TestCase):
    def test_inactive_slots_remain_unacceptable_but_never_index_embeddings(self):
        candidates, ids = split_dfly_drafts_for_verify(
            bonus_tokens=torch.tensor([2, 4]),
            draft_tokens=torch.tensor([[9, -1], [8, 7]]),
        )
        self.assertEqual(candidates.tolist(), [[2, 9, -1], [4, 8, 7]])
        self.assertEqual(ids.tolist(), [2, 9, 0, 4, 8, 7])

    def test_bonus_token_follows_only_accepted_prefix(self):
        rows = torch.tensor([[2, 9, -1], [4, 8, 7], [1, 2, 3]])
        tokens, lens = _block_accept_tokens(
            rows, torch.tensor([1, 2, 0]), torch.tensor([50, 51, 52])
        )
        self.assertEqual(lens.tolist(), [2, 3, 1])
        self.assertEqual(
            [row[:n].tolist() for row, n in zip(tokens, lens)],
            [[9, 50], [8, 7, 51], [52]],
        )
