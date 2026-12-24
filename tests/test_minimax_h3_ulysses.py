# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import attention as backends
from hcu_sglang.multimodal_gen import minimax_h3_ulysses as overlap
from hcu_sglang.multimodal_gen import ulysses_overlap as pipeline


class MiniMaxH3OverlapTests(unittest.TestCase):
    @torch.inference_mode()
    def test_issue_order_head_layout_and_explicit_packer(self):
        group = object()
        tokens = torch.randn(8, 3, 56, 128, dtype=torch.bfloat16)
        tokens[0, 0, 0, 0] = 1024
        tokens[0, 1, 6, 0] = -1024
        before = tokens.clone()
        events = []

        def exchange(dst, src, *, group, async_op):
            self.assertTrue(async_op)
            self.assertTrue(src.is_contiguous())
            key = ("in" if src.dtype == torch.uint8 else "out", src.shape[2])
            events.append(("send", *key))

            def wait():
                events.append(("wait", *key))
                dst.copy_(src)

            return SimpleNamespace(wait=wait)

        def attend(q, k, v):
            events.append(("attend", q.shape[1]))
            self.assertEqual(q.shape[0], 64)
            self.assertEqual(q.dtype, torch.float8_e4m3fn)
            return (q.float() + 2 * k.float() + 3 * v.float()).bfloat16()

        def pack(*args):
            return pipeline.pack_qkv(*args).clamp_(-448, 448).to(torch.float8_e4m3fn)

        with (
            patch.object(pipeline.dist, "get_world_size", return_value=8),
            patch.object(pipeline.dist, "all_to_all_single", side_effect=exchange) as send,
        ):
            result = pipeline.pipelined_attention(*tokens.unbind(1), group, attend, pack=pack)
        self.assertTrue(all(c.kwargs["group"] is group for c in send.call_args_list))
        self.assertEqual(events, [
            ("send", "in", 3), ("send", "in", 4),
            ("wait", "in", 3), ("attend", 3), ("send", "out", 3),
            ("wait", "in", 4), ("attend", 4), ("send", "out", 4),
            ("wait", "out", 3), ("wait", "out", 4),
        ])
        q, k, v = before.clamp(-448, 448).to(torch.float8_e4m3fn).float().unbind(1)
        self.assertTrue(torch.equal(result, (q + 2 * k + 3 * v).bfloat16()))
        self.assertTrue(result.is_contiguous())
        self.assertTrue(torch.equal(tokens, before))

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.inference_mode()
    def test_gfx938_pack_and_merge(self):
        from hcu_sglang.utils.detection import get_gcn_arch

        if get_gcn_arch(torch.cuda.current_device()).partition(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        from hcu_sglang.multimodal_gen import ulysses_triton as kernels

        bits = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
        values = torch.nan_to_num(bits, nan=0.0, posinf=1024, neginf=-1024)
        for rows in (8, 24):
            x = values.repeat(8)[:rows * 3 * 56 * 128].view(rows, 3, 56, 128)
            q, k, v = x.unbind(1)
            for inputs in ((q, k, v), (q.contiguous(), k.contiguous(), v)):
                for start, count in ((0, 3), (3, 4)):
                    actual = kernels.pack_fp8(*inputs, 8, start, count)
                    part = x.view(rows, 3, 8, 7, 128)[:, :, :, start:start + count]
                    expected = part.permute(2, 0, 3, 1, 4).flatten(3).clamp(-448, 448)
                    expected = expected.to(torch.float8_e4m3fn)
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
            first = torch.randn(8, rows, 3, 128, device="cuda", dtype=torch.bfloat16)
            second = torch.randn(8, rows, 4, 128, device="cuda", dtype=torch.bfloat16)
            expected = torch.cat((first, second), 2).transpose(0, 1).reshape(rows, 56, 128)
            self.assertTrue(torch.equal(kernels.merge(first, second), expected))

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.inference_mode()
    def test_native_triton_with_tails_and_nonstandard_shapes(self):
        from hcu_sglang.multimodal_gen import ulysses_triton as kernels

        for world, rows, heads, dim, dtype in (
            (2, 5, 10, 48, torch.float16),
            (4, 7, 24, 64, torch.float32),
            (8, 9, 56, 128, torch.bfloat16),
        ):
            x = torch.randn(rows, 3, heads, dim, device="cuda", dtype=dtype)
            x[0, 0, 0, 0] = 2048
            parts = []
            for start, count in pipeline.head_groups(heads, world, 2):
                actual = pipeline.pack_qkv(*x.unbind(1), world, start, count)
                part = x.view(rows, 3, world, -1, dim)[:, :, :, start:start + count]
                expected = part.permute(2, 0, 3, 1, 4).flatten(3)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.equal(actual, expected))
                parts.append(actual[..., :dim].contiguous())
            self.assertTrue(torch.equal(kernels.merge(*parts), x[:, 0]))

    def test_invalid_splits_and_mismatched_qkv_never_launch_collectives(self):
        self.assertEqual(pipeline.head_groups(56, 8, -1), [(0, 3), (3, 4)])
        self.assertEqual(pipeline.head_groups(56, 8, 2), [(0, 3), (3, 4)])
        self.assertEqual(pipeline.head_groups(56, 8, 3), [(0, 2), (2, 2), (4, 3)])
        self.assertEqual(pipeline.head_groups(56, 8, 7), [(i, 1) for i in range(7)])
        self.assertEqual(pipeline.head_groups(10, 2, 3), [(0, 1), (1, 2), (3, 2)])
        for args in ((7, 1, 2), (10, 3, 2), (8, 8, 2), (8, 2, 1), (8, 2, 5)):
            self.assertEqual(pipeline.head_groups(*args), [])
        q = torch.zeros(4, 10, 8)
        with (
            patch.object(pipeline.dist, "get_world_size", return_value=3),
            patch.object(pipeline.dist, "all_to_all_single") as send,
        ):
            for k in (q[:, :2], q.half(), q):
                with self.assertRaises(ValueError):
                    pipeline.pipelined_attention(q, k, q, object(), Mock())
            send.assert_not_called()

    @torch.inference_mode()
    def test_native_layout_and_arbitrary_headwise_callback(self):
        def exchange(dst, src, **kwargs):
            return SimpleNamespace(wait=lambda: dst.copy_(src))

        with (
            patch.object(pipeline.dist, "get_world_size", return_value=2),
            patch.object(pipeline.dist, "all_to_all_single", side_effect=exchange),
        ):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                x = torch.randn(5, 3, 10, 24, dtype=dtype)[..., ::2]
                x[0, 0, 0, 0] = 4096

                def attend(q, k, v):
                    self.assertEqual(q.dtype, dtype)
                    return (q.float() + k.float() - v.float())[..., :7]

                q, k, v = x.unbind(1)
                out = pipeline.pipelined_attention(q, k, v, object(), attend, groups=3)
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.equal(out, attend(q, k, v)))
                self.assertTrue(out.is_contiguous())

    @torch.inference_mode()
    def test_aiter_callback_uses_triton_only_on_hcu_without_ck_api(self):
        selected = SimpleNamespace(name="AITER")
        original = Mock()
        core = SimpleNamespace(ENABLE_CK=False)
        native = "sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend"
        modules = {
            "aiter.jit.core": core,
            "sglang.multimodal_gen.runtime.platforms": SimpleNamespace(
                AttentionBackendEnum=SimpleNamespace(AITER=selected)
            ),
            native: SimpleNamespace(AttentionBackend=object, AttentionImpl=object, AttentionMetadata=object),
        }
        kernel = Mock(side_effect=lambda **kw: (kw["q"], None))
        modules["aiter.ops.triton.mha"] = SimpleNamespace(flash_attn_varlen_func=kernel)

        def select():
            return backends.around_rocm_backend_selection(
                original, None, selected, 128, torch.bfloat16
            )

        with (
            patch.dict("sys.modules", modules),
            patch.object(backends, "is_hcu", return_value=True) as hcu,
        ):
            self.assertIs(select(), original.return_value)
            del core.ENABLE_CK
            module, name = select().rsplit(".", 1)
            backend = getattr(importlib.import_module(module), name)
            self.assertIs(backend.get_enum(), selected)
            impl = backend.get_impl_cls()(56, 128, 0.125)
            for heads in (3, 4, 7):
                q, k, v = torch.randn(64, heads, 384).split(128, -1)
                result = impl.forward_varlen(
                    q, k, v, cu_seqlens=torch.tensor([0, 56, 64]),
                    cu_seqlens_host=(0, 56, 64), max_seqlen=56,
                )
                self.assertTrue(torch.equal(result, q))
                args = kernel.call_args.kwargs
                self.assertTrue(all(args[key].is_contiguous() for key in ("q", "k", "v")))
                self.assertEqual(args["cu_seqlens_q"].dtype, torch.int32)
                self.assertEqual(args["max_seqlen_k"], 56)
                self.assertEqual(args["softmax_scale"], 0.125)
            hcu.return_value = False
            self.assertIs(select(), original.return_value)

    @torch.inference_mode()
    def test_only_dense_independent_heads_are_selected(self):
        q = torch.empty(5, 10, 48)
        impl = SimpleNamespace(forward_varlen=Mock())
        backend = SimpleNamespace(is_sparse=False)
        attention = SimpleNamespace(_attention_impl=impl, _attention_backend_enum=backend)

        class AttentionImpl:
            def forward_varlen(self, *args, **kwargs):
                raise NotImplementedError

        modules = {
            "sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend":
                SimpleNamespace(AttentionImpl=AttentionImpl),
        }
        with (
            patch.dict("sys.modules", modules),
            patch.object(overlap, "is_hcu", return_value=True) as hcu,
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capturing,
        ):
            self.assertTrue(overlap._supported(attention, q, q, q))
            for obj, name, value in (
                (backend, "is_sparse", True),
                (impl, "causal", True),
                (impl, "dropout", 0.1),
                (impl, "dropout_p", 0.1),
                (impl, "forward_varlen", None),
                (attention, "_attention_impl", AttentionImpl()),
                (impl, "_request_skip_softmax_threshold", lambda: (True, 0.5)),
            ):
                with patch.object(obj, name, value, create=True):
                    self.assertFalse(overlap._supported(attention, q, q, q))
            capturing.return_value = True
            self.assertFalse(overlap._supported(attention, q, q, q))
            capturing.return_value = False
            hcu.return_value = False
            self.assertFalse(overlap._supported(attention, q, q, q))

    @torch.inference_mode()
    def test_disabled_or_unsupported_preserves_original(self):
        original = Mock()
        q = torch.zeros(8, 56, 128, dtype=torch.bfloat16)
        attention = SimpleNamespace(_attention_impl=object())
        envs = SimpleNamespace()
        with (
            patch.dict("sys.modules", {"sglang.multimodal_gen": SimpleNamespace(envs=envs)}),
            patch.object(overlap, "_supported", return_value=False) as supported,
            patch.object(overlap, "pipelined_attention") as run,
        ):
            for groups in (0, 1, 2):
                envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = groups
                out = overlap.around_collective_pipelined_attention(
                    original, attention, q, q, q, max_seqlen=64
                )
                self.assertIs(out, original.return_value)
                original.assert_called_with(attention, q, q, q, max_seqlen=64)
            supported.assert_called_once()
            run.assert_not_called()

    @torch.inference_mode()
    def test_verify_once_recheck_signature_and_honor_peer_mismatch(self):
        group = object()
        impl = SimpleNamespace(forward_varlen=Mock())
        attention = SimpleNamespace(_attention_impl=impl)
        original = Mock()
        q = torch.randn(8, 56, 128, dtype=torch.bfloat16)
        reference = Mock(return_value=q.clone())
        make_attend = Mock(return_value=impl.forward_varlen)
        envs = SimpleNamespace(SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=-1)
        modules = {
            "sglang.multimodal_gen": SimpleNamespace(envs=envs),
            "sglang.multimodal_gen.runtime.distributed.parallel_state": SimpleNamespace(
                get_sp_group=lambda: SimpleNamespace(ulysses_group=group)
            ),
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3": SimpleNamespace(
                _minimax_h3_group_attend=make_attend,
                _minimax_h3_sequential_dense_attention=reference,
            ),
        }

        def call(length):
            return overlap.around_collective_pipelined_attention(
                original, attention, q, q, q,
                cu_seqlens=torch.tensor([0, length, 64]),
                cu_seqlens_host=(0, length, 64), max_seqlen=length,
            )

        with (
            patch.dict("sys.modules", modules),
            patch.object(overlap, "_supported", return_value=True),
            patch.object(overlap.dist, "get_world_size", return_value=8),
            patch.object(overlap, "pipelined_attention", return_value=q) as run,
            patch.object(overlap.dist, "all_reduce") as agree,
        ):
            self.assertIs(call(60), q)
            self.assertEqual(run.call_args.kwargs["groups"], 2)
            envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = 2
            self.assertIs(call(60), q)
            reference.assert_called_once()
            agree.assert_called_once()
            self.assertIs(run.call_args.args[4], impl.forward_varlen)
            self.assertIs(run.call_args.kwargs["pack"], pipeline.pack_qkv)
            self.assertIs(agree.call_args.kwargs["group"], group)
            self.assertEqual(agree.call_args.kwargs["op"], overlap.dist.ReduceOp.MIN)
            for groups in (0, 1, 8):
                envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = groups
                self.assertIs(call(60), original.return_value)
            envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = 3
            self.assertIs(call(60), q)
            self.assertEqual(run.call_args.kwargs["groups"], 3)
            self.assertEqual(reference.call_count, 2)
            impl.get_ulysses_packer = Mock(return_value=NotImplemented)
            self.assertIs(call(60), original.return_value)
            impl.get_ulysses_packer.return_value = None
            agree.side_effect = lambda flag, **kw: flag.zero_()
            with self.assertLogs(overlap.logger, level="WARNING"):
                self.assertIs(call(58), reference.return_value)
            self.assertTrue(attention._hcu_ulysses_disabled)
            original.reset_mock()
            self.assertIsNone(call(58))
            original.assert_not_called()
            self.assertEqual(run.call_count, 4)
            self.assertEqual(reference.call_count, 3)
