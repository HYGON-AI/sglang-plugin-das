import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.models import minimax_m31_dspark as plugin
from hcu_sglang.models import minimax_m31_dspark_heads as heads


class TestDraftHeads(unittest.TestCase):
    def draft(self):
        linear = torch.nn.Linear(256, 200064, bias=False, device="meta", dtype=torch.bfloat16)
        return SimpleNamespace(
            gamma=7,
            lm_head=SimpleNamespace(tp_size=1, org_vocab_size=200064, weight=object(), quant_method=None),
            markov_head=SimpleNamespace(
                markov_rank=256, _w2_rows=None, vocab_shard=None, markov_w2=linear
            ),
        )

    def test_full_and_sharded(self):
        model = self.draft()
        heads.bind_heads(model)
        self.assertEqual(model.markov_head._m31_w16_bias.schedule, 7)
        self.assertEqual(model.lm_head._m31_w16_draft.schedule, 12)
        model = self.draft()
        model.lm_head.tp_size = 8
        heads.bind_heads(model)
        self.assertFalse(hasattr(model.lm_head, "_m31_w16_draft"))
        model = self.draft()
        model.markov_head._w2_rows = slice(0, 25008)
        heads.bind_heads(model)
        self.assertFalse(hasattr(model.markov_head, "_m31_w16_bias"))

    def test_original_unmodified_for_empty_cpu_and_other_sizes(self):
        model = self.draft()
        heads.bind_heads(model)
        original = Mock(return_value=object())
        for rows in (0, 8, 9):
            x = torch.empty(rows, 256, dtype=torch.bfloat16)
            self.assertIs(heads.project_bias(original, model.markov_head, x), original.return_value)
            original.assert_called_with(model.markov_head, x)
        self.assertEqual(original.call_count, 3)

    def test_exact_markov_shape(self):
        model = self.draft()
        heads.bind_heads(model)
        original = Mock()
        state = torch.empty((9, 256), dtype=torch.bfloat16)
        layer = model.markov_head
        layer._m31_w16_bias = Mock(return_value=object())
        self.assertIs(heads.project_bias(original, layer, state), layer._m31_w16_bias.return_value)
        layer._m31_w16_bias.assert_called_once_with(state, layer.markov_w2.weight)
        original.assert_not_called()
        layer._w2_rows = slice(0, 25008)
        self.assertIs(heads.project_bias(original, layer, state), original.return_value)

    def test_quantized_and_fp8_lm_head(self):
        layer = self.draft().lm_head
        original = Mock()
        layer._m31_w16_draft = Mock()
        dspark = SimpleNamespace(_DSPARK_FP8_LM_HEAD=False, should_apply_lm_head_quant_method=Mock())
        x = torch.empty(63, 6144, dtype=torch.bfloat16)
        with patch.dict(sys.modules, {"sglang.srt.models": SimpleNamespace(dspark=dspark)}):
            for fp8, quant in ((True, False), (False, True), (False, False)):
                dspark._DSPARK_FP8_LM_HEAD = fp8
                dspark.should_apply_lm_head_quant_method.return_value = quant
                y = heads.project_lm_head(original, x, layer)
                expected = original.return_value if fp8 or quant else layer._m31_w16_draft.return_value
                self.assertIs(y, expected)
        layer._m31_w16_draft.assert_called_once_with(x, layer.weight)
        self.assertEqual(original.call_count, 2)

    def test_pack_guards_and_allocation_failure(self):
        props = SimpleNamespace(gcnArchName="gfx938:sramecc+", multi_processor_count=64)
        backend = Mock()
        backend.can_pack_w16a16_n32.return_value = True
        weight = torch.empty(200064, 256, dtype=torch.bfloat16, device="meta")
        with patch.dict(sys.modules, {"humming.ops.hip_w16a16": backend}), patch.object(
            torch.cuda, "get_device_properties", return_value=props
        ), patch.object(torch.cuda, "mem_get_info") as free:
            for cu, space in ((128, 4 << 30), (64, 1 << 30)):
                props.multi_processor_count = cu
                free.return_value = (space, 96 << 30)
                item = heads._PackedProjection(9, 256, 7)
                self.assertFalse(item._pack(weight, ("key",), Mock()))
                self.assertTrue(item.disabled)
            backend.pack_w16a16_n32.assert_not_called()
            free.return_value = (4 << 30, 96 << 30)
            backend.pack_w16a16_n32.side_effect = torch.cuda.OutOfMemoryError()
            item = heads._PackedProjection(9, 256, 7)
            self.assertFalse(item._pack(weight, ("key",), Mock()))
            self.assertTrue(item.disabled)
            backend.pack_w16a16_n32.assert_called_once_with(weight)

    def test_cached_projection_stream_and_weight_version(self):
        projection = heads._PackedProjection(9, 256, 7)
        x = Mock(shape=(9, 256), is_cuda=True, dtype=torch.bfloat16, device="cuda:0")
        weight = Mock(shape=(200064, 256), dtype=x.dtype, device=x.device, nbytes=102432768)
        weight.is_inference.return_value = False
        weight._version = 0
        props = SimpleNamespace(gcnArchName="gfx938", multi_processor_count=64)
        backend = Mock()
        packed = backend.pack_w16a16_n32.return_value
        packed.nbytes = weight.nbytes
        stream, consumer = Mock(), Mock()
        with torch.no_grad(), patch.dict(sys.modules, {"humming.ops.hip_w16a16": backend}), patch.object(
            torch.cuda, "get_device_properties", return_value=props
        ), patch.object(torch.cuda, "mem_get_info", return_value=(5 << 30, 96 << 30)), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ) as capturing, patch.object(torch.cuda, "Event") as event, patch.object(
            torch.cuda, "current_stream", side_effect=[stream, consumer, consumer]
        ):
            self.assertIs(projection(x, weight), backend.hip_w16a16_gemm.return_value)
            event.return_value.record.assert_called_once_with(stream)
            projection(x, weight)
            backend.pack_w16a16_n32.assert_called_once_with(weight)
            consumer.wait_event.assert_called_once_with(event.return_value)
            packed.record_stream.assert_called_once_with(consumer)
            weight._version += 1
            projection(x, weight)
            self.assertEqual(backend.pack_w16a16_n32.call_count, 2)
            capturing.return_value = True
            self.assertIsNone(projection(x, weight))
            self.assertEqual(backend.hip_w16a16_gemm.call_count, 3)

    def test_expanded_sizes_are_opt_in_and_bounded(self):
        for mode in ("0", "1"):
            model = self.draft()
            with patch.dict(os.environ, {"SGLANG_M31_BF16_DSPARK_EXPAND": mode}):
                heads.bind_heads(model)
            bias = model.markov_head._m31_w16_bias
            head = model.lm_head._m31_w16_draft
            for b in range(12):
                self.assertEqual(
                    bias.supports(SimpleNamespace(shape=torch.Size((b, 256)))),
                    b == 9 or (mode == "1" and 6 <= b <= 8),
                )
                self.assertEqual(
                    head.supports(SimpleNamespace(shape=torch.Size((b * 7, 6144)))),
                    b == 9 or (mode == "1" and 5 <= b <= 8),
                )
            self.assertFalse(head.supports(SimpleNamespace(shape=(61, 6144))))
            self.assertFalse(bias.supports(SimpleNamespace(shape=(7, 128))))

    def test_one_pack_for_multiple_batches(self):
        item = heads._PackedProjection(9, 256, 7, (6, 7, 8))
        weight = Mock(shape=(200064, 256), device="cuda:0", dtype=torch.bfloat16)
        weight.is_inference.return_value = True
        backend = Mock()
        backend.pack_w16a16_n32.return_value.nbytes = weight.nbytes = 102432768
        props = SimpleNamespace(gcnArchName="gfx938", multi_processor_count=64)
        with patch.dict(sys.modules, {"humming.ops.hip_w16a16": backend}), torch.no_grad(), patch.object(
            torch.cuda, "get_device_properties", return_value=props
        ), patch.object(torch.cuda, "mem_get_info", return_value=(6 << 30, 96 << 30)), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ), patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "Event"):
            for m in (6, 7, 8, 9, 7):
                x = Mock(shape=torch.Size((m, 256)), is_cuda=True, dtype=weight.dtype, device=weight.device)
                self.assertIs(item(x, weight), backend.hip_w16a16_gemm.return_value)
            self.assertEqual(backend.hip_w16a16_gemm.call_count, 5)
            backend.pack_w16a16_n32.assert_called_once_with(weight)
            self.assertFalse(item.pending)

    def test_opt_in_hooks_only(self):
        for mode in ("0", "1"):
            backend = SimpleNamespace(
                HookRegistry=Mock(), HookType=SimpleNamespace(AROUND="around", AFTER="after")
            )
            with patch.dict(os.environ, {"SGLANG_M31_BF16_DSPARK": mode}), patch.dict(
                sys.modules, {"sglang.srt.plugins.hook_registry": backend}
            ):
                plugin.register_hooks()
            observed = [c.args[0] for c in backend.HookRegistry.register.call_args_list
                        if c.args[0].startswith("sglang.srt.models.dspark.")]
            self.assertEqual(len(observed), 2 if mode == "1" else 0)


if __name__ == "__main__":
    unittest.main()
