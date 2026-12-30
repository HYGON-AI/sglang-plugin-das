import os
import statistics
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from hcu_sglang import jit_overlay_loader
from hcu_sglang.environ import register_plugin_fields
from hcu_sglang.models.qwen import qsa_select, qsa_tp_rows, qwen38_qsa


def pick(scores, lengths, starts, low=True):
    from sglang.kernels.ops.attention.fast_topk import fast_topk

    if low:
        return qwen38_qsa.select(fast_topk, scores, lengths, 512, starts)
    return fast_topk(scores, lengths, 512, starts)


def expected(scores, lengths, starts, low=True):
    rows = scores.shape[0]
    result = torch.full((rows, 512), -1, dtype=torch.int32)
    for i, (offset, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
        values = scores[i, offset : offset + length]
        if low:
            chosen = values.argsort(descending=True, stable=True)[:512]
        else:
            chosen = length - 1 - values.flip(0).argsort(descending=True, stable=True)[:512]
        result[i, : chosen.numel()] = chosen.int()
    return result.sort().values


def bench(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(50):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 50)
    return round(statistics.median(times), 2)


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "GPU lane disabled")
class TestQwen38Ties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_plugin_fields()
        HookRegistry.reset()
        jit_overlay_loader.register_hooks()
        qwen38_qsa.register_hooks()
        for name, hook in (
            ("select_prefill_tokens", qsa_tp_rows.around_select_prefill_tokens),
            ("select_decode_tokens", qsa_select.around_select_decode_tokens),
        ):
            HookRegistry.register(
                f"sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.{name}",
                hook,
                HookType.AROUND,
            )
        HookRegistry.apply_hooks()

    def test_ranges(self):
        torch.manual_seed(38)
        groups = [(1296, 1024), (6480, 4096), (7840, 4097), (160, 65536)]
        for count, length in groups:
            changed = 0
            for first in range(0, count, 80):
                rows = min(80, count - first)
                starts = torch.arange(rows, dtype=torch.int32) % 11
                lengths = torch.full((rows,), length, dtype=torch.int32)
                lengths[:4] = torch.tensor([0, 511, 512, 513])
                scores = torch.ones((rows, length + 16))
                scores[::4, ::2] = -0.0
                scores[::4, 1::2] = 0.0
                scores[1::4] = torch.randint(-4, 4, scores[1::4].shape).float()
                scores[2::4] += torch.rand_like(scores[2::4]) * 0.0001
                scores[3::4, length - 16 : length] = 2.0
                args = (scores.cuda()[:, :-1], lengths.cuda(), starts.cuda())
                both = []
                for low in (False, True):
                    out = pick(*args, low=low).cpu()
                    self.assertTrue(torch.equal((out >= 0).sum(-1), lengths.clamp(max=512)))
                    self.assertTrue(torch.all(out[:, 1:].ge(0) <= out[:, :-1].ge(0)))
                    actual = out.sort().values
                    torch.testing.assert_close(actual, expected(scores, lengths, starts, low))
                    both.append(actual)
                changed += int((both[0] != both[1]).any(-1).sum())
            print("width", length, "rows", count, "different tie sets", changed)

    def test_replay(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            lengths = torch.full((32,), 16384, device="cuda", dtype=torch.int32)
            starts = torch.zeros_like(lengths)
            scores = torch.ones((32, 16400), device="cuda")
            for low in (False, True):
                for _ in range(5):
                    pick(scores, lengths, starts, low=low)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    y = pick(scores, lengths, starts, low=low)
                for offset, width in ((0, 16384), (5, 4096), (8, 4097), (10, 511)):
                    starts.fill_(offset)
                    lengths.fill_(width)
                    scores.fill_(1.0)
                    scores[:, offset + width - 1] = 2.0
                    graph.replay()
                    torch.testing.assert_close(
                        y.cpu().sort().values,
                        expected(scores.cpu(), lengths.cpu(), starts.cpu(), low),
                    )
                starts.zero_()
                lengths.fill_(16384)
                scores.fill_(1.0)
                print("low", low, "32x16384 uniform replay us", bench(graph.replay))
                del graph, y

    def test_indexer(self):
        config = SimpleNamespace(
            qwen38_flash_low_index_ties=True,
            model_type="qwen4_exp_text",
            num_experts=512,
            hidden_size=2560,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
        )
        with (
            patch.object(qsa_indexer, "ReplicatedLinear", return_value=torch.nn.Identity()),
            patch.object(qsa_indexer, "GemmaRMSNorm", return_value=torch.nn.Identity()),
        ):
            indexer = qsa_indexer.QSAIndexer(
                config, 0, rotary_emb=SimpleNamespace(rotary_dim=64)
            )
        self.assertTrue(qwen38_qsa.prefer_low_index(indexer))
        q = torch.zeros((1, 4, 128), dtype=torch.bfloat16, device="cuda")
        logits = torch.ones(1, 8192, device="cuda")
        lengths = torch.tensor([8192], dtype=torch.int32, device="cuda")
        starts = torch.zeros_like(lengths)
        keys = q.new_empty(8192, 1, 128)
        seqlen = lengths * 4
        positions = seqlen - 1
        with patch.object(qsa_indexer, "qsa_mqa_decode", return_value=logits):
            blocks = indexer.select_decode_tokens(
                q,
                keys,
                None,
                lengths,
                32768,
                positions,
                seqlen,
                defer_expansion=True,
            )
        torch.testing.assert_close(
            blocks.cpu().sort().values, torch.arange(512, dtype=torch.int32)[None]
        )
        with patch.object(qsa_indexer, "qsa_mqa_prefill", return_value=logits):
            paged = qsa_select.PagedPrefillInputs(
                None, None, 0, positions, lambda *args: (keys, starts, lengths, seqlen)
            )
            for data in (keys, paged):
                tokens = indexer.select_prefill_tokens(
                    q, data, starts, lengths, positions, seqlen
                )
                valid = tokens[tokens >= 0].cpu().sort().values
                torch.testing.assert_close(valid, torch.arange(2048, dtype=torch.int32))
        with (
            patch.object(qsa_indexer, "HAS_TILELANG", True),
            patch.object(
                qsa_indexer, "qsa_mqa_prefill_relative", return_value=logits
            ) as relative,
        ):
            tokens = indexer.select_prefill_tokens(
                q,
                keys,
                starts,
                lengths,
                positions,
                seqlen,
                max_row_keys=8192,
            )
            relative.assert_called_once()
            torch.testing.assert_close(
                tokens[tokens >= 0].cpu().sort().values, torch.arange(2048, dtype=torch.int32)
            )
        other = pick(logits, lengths, None, low=False).cpu().sort().values
        torch.testing.assert_close(other, torch.arange(7680, 8192, dtype=torch.int32)[None])


if __name__ == "__main__":
    unittest.main()
