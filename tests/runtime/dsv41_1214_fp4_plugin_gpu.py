# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch

from hcu_sglang import kernel_compat
from hcu_sglang.utils import detection

_RUN_GPU = os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1" and torch.cuda.is_available()
# The FP4 index-k split kernel and the FNUZ macro are the gfx946 (no native
# FP8) route; the split JIT refuses to build its wave64 tiling elsewhere.
_GFX946 = _RUN_GPU and detection.get_gcn_arch().split(":")[0] == "gfx946"
_GFX946_ONLY = unittest.skipUnless(_GFX946, "gfx946-only probe")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


@unittest.skipUnless(_RUN_GPU, "requires HCU_PLUGIN_RUN_GPU_TESTS=1 and an idle HCU GPU")
class Dsv411214Fp4PluginGpuTests(unittest.TestCase):
    @_GFX946_ONLY
    def test_live_gfx946_detection_and_fnuz_jit_macro(self):
        props = torch.cuda.get_device_properties(0)
        arch = props.gcnArchName.split(":")[0]
        self.assertEqual(arch, "gfx946")
        self.assertTrue(detection.is_hcu())
        self.assertTrue(detection.is_hcu_native_fp8_supported())
        flags = kernel_compat.after_get_default_target_flags(["-DUSE_ROCM", "-DHIP_FP8_TYPE_E4M3=1"])
        self.assertTrue(
            any("HIP_FP8_TYPE_FNUZ=1" in str(f) for f in flags),
            f"expected -DHIP_FP8_TYPE_FNUZ=1 in {flags!r}",
        )

    def test_fp4_index_logits_paged_ratios_1_and_2_dsv41_1214(self):
        from hcu_sglang import environ as hcu_environ
        try:
            from hcu_sglang.models.deepseek.current_v4.hcu_backend import fp4_indexer
        except ImportError as exc:
            self.skipTest(f"SGLang host API drift: {exc}")
        hcu_environ.register_envs()
        torch.manual_seed(20261228)
        batch, heads, page_size, max_len = 2, 32, 64, 128
        for ratio in (1, 2):
            with self.subTest(ratio=ratio):
                num_pages = 8
                cache = torch.zeros((num_pages, page_size * 68), device="cuda", dtype=torch.uint8)
                kv = torch.randn((num_pages * page_size, 128), device="cuda", dtype=torch.bfloat16)
                fp4_indexer.store_fp4_index_k_cache(
                    kv,
                    cache,
                    torch.arange(num_pages * page_size, device="cuda", dtype=torch.int64),
                    page_size=page_size,
                    rne=True,
                )
                q = torch.randn((batch, heads, 128), device="cuda", dtype=torch.bfloat16)
                weights = torch.rand((batch, heads), device="cuda", dtype=torch.bfloat16)
                req = torch.arange(batch, device="cuda", dtype=torch.int32)
                req_table = (
                    torch.arange(batch * max_len * ratio, device="cuda", dtype=torch.int32)
                    .reshape(batch, max_len * ratio)
                ) % (num_pages * page_size)
                lens = torch.tensor([64, 112], device="cuda", dtype=torch.int32)
                out = fp4_indexer.fp4_index_logits_paged(
                    q,
                    weights,
                    req,
                    req_table,
                    lens,
                    cache,
                    page_size=page_size,
                    max_len=max_len,
                    ratio=ratio,
                    candidate_mask=None,
                )
                torch.cuda.synchronize()
                self.assertEqual(out.shape, (batch, max_len))
                self.assertTrue(torch.isfinite(out[0, :64]).all())
                self.assertTrue(torch.isfinite(out[1, :112]).all())

    def test_fp4_index_logits_decode_triton_vs_lightop_h32_d128(self):
        from hcu_sglang import environ as hcu_environ
        try:
            from hcu_sglang.models.deepseek.current_v4.hcu_backend import fp4_indexer
        except ImportError as exc:
            self.skipTest(f"SGLang host API drift: {exc}")
        hcu_environ.register_envs()
        torch.manual_seed(20261229)
        batch, heads, page_size, max_len = 2, 32, 64, 128
        num_pages = 4
        cache = torch.zeros((num_pages, page_size * 68), device="cuda", dtype=torch.uint8)
        kv = torch.randn((num_pages * page_size, 128), device="cuda", dtype=torch.bfloat16)
        fp4_indexer.store_fp4_index_k_cache(
            kv,
            cache,
            torch.arange(num_pages * page_size, device="cuda", dtype=torch.int64),
            page_size=page_size,
            rne=True,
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
                triton_out = fp4_indexer.fp4_index_logits_decode(
                    q, weights, slots, lens, cache, page_size=page_size
                )
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(triton_out[0, :96]).all())
            self.assertTrue(torch.isfinite(triton_out[1, :128]).all())

            fp4_indexer._lightop_fp4_op = None
            fp4_indexer._lightop_fp4_op_resolved = False
            with patch.object(
                fp4_indexer.envs.SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4,
                "get",
                return_value=True,
            ):
                op = fp4_indexer._get_lightop_fp4_op()
                if op is not None:
                    lightop_out = fp4_indexer.fp4_index_logits_decode(
                        q, weights, slots, lens, cache, page_size=page_size
                    )
                    torch.cuda.synchronize()
                    self.assertGreaterEqual(_cos(triton_out[0, :96], lightop_out[0, :96]), 0.995)
        finally:
            fp4_indexer._lightop_fp4_op = saved_op
            fp4_indexer._lightop_fp4_op_resolved = saved_resolved

    @_GFX946_ONLY
    def test_flydsl_split_k_jit_compile_and_graph_safe_store(self):
        try:
            from hcu_sglang.models.deepseek.current_v4.hcu_backend import fp4_indexer_rope_hip
            from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
        except ImportError as exc:
            self.skipTest(f"SGLang host API drift: {exc}")
        torch.manual_seed(20261230)
        tokens, head_dim, rope_dim, page_size, num_pages = 16, 128, 64, 64, 2
        x = torch.randn((tokens, head_dim), device="cuda", dtype=torch.bfloat16)
        norm_w = torch.ones((head_dim,), device="cuda", dtype=torch.bfloat16)
        freqs_c = precompute_freqs_cis(rope_dim, 256, 0, 10000.0, 1.0, 32, 1)
        freqs = torch.view_as_real(freqs_c).reshape(256, rope_dim).contiguous().to(device="cuda", dtype=torch.float32)
        positions = torch.arange(tokens, device="cuda", dtype=torch.int64)
        loc = torch.arange(tokens, device="cuda", dtype=torch.int64)
        payload = torch.zeros((num_pages, 1, 4, page_size, 16), device="cuda", dtype=torch.uint8)
        scale = torch.zeros((num_pages, 1, 4, page_size), device="cuda", dtype=torch.uint8)

        from hcu_sglang import jit_overlay_loader
        from sglang.kernels.jit.utils.compile import loader as jit_loader
        wrapped_load = lambda *a, **kw: jit_overlay_loader.around_load_jit(jit_loader.load_jit, *a, **kw)
        with patch.object(jit_overlay_loader, "is_hcu", return_value=True), patch.object(
            fp4_indexer_rope_hip, "load_jit", side_effect=wrapped_load
        ):
            fp4_indexer_rope_hip.index_k_norm_rope_pack_store_split(
                x, norm_w, 1e-20, freqs, positions, loc, payload, scale, ratio=2, page8=False
            )
        torch.cuda.synchronize()
        self.assertGreater(int(scale.max()), 0)
        self.assertFalse((scale[:, :, :, :tokens] == 255).any())


if __name__ == "__main__":
    unittest.main()
