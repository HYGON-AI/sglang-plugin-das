# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch

from hcu_sglang import environ as hcu_environ
from hcu_sglang.models.deepseek.current_v4.hcu_backend import (
    fp4_indexer,
    fp4_indexer_rope_hip,
)
from hcu_sglang.utils import detection
# sglang v1.0.1 moved deepseek_v4_rope.py under the dsv4 package
from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis

_RUN_GPU = os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1" and torch.cuda.is_available()
# The FP4 index-k cache and its split JIT are the gfx946 (no native FP8)
# route; the split kernel refuses to build its wave64 tiling elsewhere.
_GFX946 = _RUN_GPU and detection.get_gcn_arch().split(":")[0] == "gfx946"
_GFX946_ONLY = unittest.skipUnless(_GFX946, "gfx946-only probe")
_CODES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _dequantize_slot_fp4(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_CODES, device=payload.device, dtype=torch.float64)
    codes = torch.stack((payload & 0x0F, payload >> 4), dim=-1).flatten(-2).long()
    sf = torch.exp2(scales.double() - 127.0).repeat_interleave(32, dim=-1)
    return (lut[codes] * sf).to(torch.float32)


@unittest.skipUnless(_RUN_GPU, "requires HCU_PLUGIN_RUN_GPU_TESTS=1 and an idle HCU GPU")
class Dsv41Fp4PluginRuntimeGpuTests(unittest.TestCase):
    @_GFX946_ONLY
    def test_quantize_store_gather_fp4_index_k_roundtrip_and_extremes(self):
        torch.manual_seed(20261203)
        page_size = 64
        num_pages = 4
        total_slots = num_pages * page_size
        x = torch.randn((total_slots, 128), device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        x[1].fill_(1e-6)
        x[2].clamp_(-6.0, 6.0)

        cache = torch.zeros((num_pages, page_size * 68), device="cuda", dtype=torch.uint8)
        loc = torch.arange(total_slots, device="cuda", dtype=torch.int64)
        fp4_indexer.store_fp4_index_k_cache(x, cache, loc, page_size=page_size, rne=True)

        gathered_payload, gathered_scales = fp4_indexer.gather_fp4_index_k(
            cache, loc, page_size=page_size
        )
        recon = _dequantize_slot_fp4(gathered_payload, gathered_scales)
        self.assertTrue(torch.isfinite(recon).all())
        self.assertEqual(float(recon[0].abs().max()), 0.0)

        valid = x[3:].float().reshape(-1)
        recon_valid = recon[3:].reshape(-1)
        cos = float(torch.dot(valid, recon_valid) / (valid.norm() * recon_valid.norm()))
        self.assertGreaterEqual(cos, 0.985)

    def test_finish_paged_indexer_topk_ratios_and_3wave_graph_replay(self):
        for ratio in (1, 2):
            with self.subTest(ratio=ratio):
                batch, k, width = 4, 8, 32
                indices = torch.tensor(
                    [
                        [5, 2, 7, 30, -1, 0, 12, 3],
                        [1, 0, -1, -1, -1, -1, -1, -1],
                        [8, 6, 4, 2, 0, 9, 11, 15],
                        [0, 1, 2, 3, 4, 5, 6, 7],
                    ],
                    device="cuda",
                    dtype=torch.int32,
                )
                scores = torch.zeros((batch, width), device="cuda", dtype=torch.float32)
                scores[0, 30] = -float("inf")
                lengths = torch.tensor([16, 2, 12, 4], device="cuda", dtype=torch.int32)
                req = torch.arange(batch, device="cuda", dtype=torch.int32)
                req_table = (
                    torch.arange(batch * width * ratio, device="cuda", dtype=torch.int32)
                    .reshape(batch, width * ratio)
                )
                pages = torch.full((batch, k), -99, device="cuda", dtype=torch.int64)
                raw = torch.full((batch, k), -99, device="cuda", dtype=torch.int32)

                fp4_indexer.finish_paged_indexer_topk(
                    indices, scores, lengths, req, req_table, pages, raw, ratio=ratio, mask_scores=True
                )
                torch.cuda.synchronize()
                self.assertEqual(int(raw[0, -1]), -1)
                self.assertTrue((pages[1, 2:] == -1).all())

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fp4_indexer.finish_paged_indexer_topk(
                        indices, scores, lengths, req, req_table, pages, raw, ratio=ratio, mask_scores=True
                    )
                for wave_len in ([8, 1, 16, 8], [32, 0, 4, 2], [14, 2, 10, 6]):
                    lengths.copy_(torch.tensor(wave_len, device="cuda", dtype=torch.int32))
                    pages.fill_(-99)
                    raw.fill_(-99)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue((pages[lengths == 0] == -1).all())

    def test_fp4_index_logits_decode_triton_and_optional_lightop_parity(self):
        hcu_environ.register_envs()
        torch.manual_seed(20261204)
        batch, heads, page_size, max_len = 2, 32, 64, 128
        num_pages = 4
        cache = torch.zeros((num_pages, page_size * 68), device="cuda", dtype=torch.uint8)
        kv = torch.randn((num_pages * page_size, 128), device="cuda", dtype=torch.bfloat16)
        fp4_indexer.store_fp4_index_k_cache(
            kv, cache, torch.arange(num_pages * page_size, device="cuda"), page_size=page_size, rne=True
        )
        q = torch.randn((batch, heads, 128), device="cuda", dtype=torch.bfloat16)
        weights = torch.rand((batch, heads), device="cuda", dtype=torch.bfloat16)
        slots = torch.arange(batch * max_len, device="cuda", dtype=torch.int32).reshape(batch, max_len)
        lens = torch.tensor([96, 128], device="cuda", dtype=torch.int32)

        saved_op = fp4_indexer._lightop_fp4_op
        saved_resolved = fp4_indexer._lightop_fp4_op_resolved
        try:
            fp4_indexer._lightop_fp4_op = None
            fp4_indexer._lightop_fp4_op_resolved = False
            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=False,
            ):
                triton_scores = fp4_indexer.fp4_index_logits_decode(
                    q, weights, slots, lens, cache, page_size=page_size
                )
            self.assertTrue(torch.isfinite(triton_scores[:, :96]).all())

            fp4_indexer._lightop_fp4_op = None
            fp4_indexer._lightop_fp4_op_resolved = False
            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=True,
            ):
                op = fp4_indexer._get_lightop_fp4_op()
                if op is not None:
                    lightop_scores = fp4_indexer.fp4_index_logits_decode(
                        q, weights, slots, lens, cache, page_size=page_size
                    )
                    valid_a = triton_scores[0, :96].float()
                    valid_b = lightop_scores[0, :96].float()
                    cos = float(torch.dot(valid_a, valid_b) / (valid_a.norm() * valid_b.norm()))
                    self.assertGreaterEqual(cos, 0.995)
        finally:
            fp4_indexer._lightop_fp4_op = saved_op
            fp4_indexer._lightop_fp4_op_resolved = saved_resolved

    @_GFX946_ONLY
    def test_jit_overlay_index_k_split_compile_and_store_smoke(self):
        torch.manual_seed(20261205)
        tokens, head_dim, rope_dim, page_size = 8, 128, 64, 64
        num_pages = 2
        x = torch.randn((tokens, head_dim), device="cuda", dtype=torch.bfloat16)
        norm_weight = torch.ones((head_dim,), device="cuda", dtype=torch.float32)
        freqs = precompute_freqs_cis(rope_dim, 256, 0, 10000.0, 1.0, 32, 1).to("cuda")
        positions = torch.arange(tokens, device="cuda", dtype=torch.int64)
        loc = torch.arange(tokens, device="cuda", dtype=torch.int64)
        payload = torch.zeros((num_pages, 1, 4, page_size, 16), device="cuda", dtype=torch.uint8)
        scale = torch.zeros((num_pages, 1, 4, page_size), device="cuda", dtype=torch.uint8)

        fp4_indexer_rope_hip.index_k_norm_rope_pack_store_split(
            x, norm_weight, 1e-6, freqs, positions, loc, payload, scale, ratio=1, page8=False
        )
        torch.cuda.synchronize()
        self.assertGreater(int(scale.max()), 0)


if __name__ == "__main__":
    unittest.main()
