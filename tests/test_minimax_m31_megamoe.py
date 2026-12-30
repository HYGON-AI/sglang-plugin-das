# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


def _load(name):
    path = Path(__file__).parents[1] / "hcu_sglang/layers" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw(width):
    return torch.empty(16, 6144, width, device="meta", dtype=torch.int8)


class TestNativeMiniMax(unittest.TestCase):
    def setUp(self):
        self.native = _load("moe/minimax_m31_megamoe.py")
        self.quant = _load("quantization/minimax_m31_humming.py")
        self.group = SimpleNamespace(world_size=8, device_group=object(), cpu_group=object())
        self.parallel = SimpleNamespace(moe_ep_group=self.group, attn_cp_size=8, attn_dp_size=1)
        self.cfg = SimpleNamespace(
            num_experts=128, num_local_experts=16, top_k=4, gate_up_interleaved=False,
            gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0,
        )
        self.layer = SimpleNamespace(
            is_draft=False, layer_id=3,
            quant_config=SimpleNamespace(get_name=lambda: "slimquant_w4a8_marlin"),
            moe_runner_config=self.cfg, _minimax_activation="swigluoai",
            w13_weight=_raw(3072), w2_weight=_raw(1536),
            w13_weight_scale=torch.full((16, 6144, 1), 0.125),
            w2_weight_scale=torch.full((16, 6144, 1), 0.0625),
        )
        self.moe = Mock(
            experts=self.layer, num_fused_shared_experts=0,
            shared_experts=SimpleNamespace(
                gate_up_proj=SimpleNamespace(parallel_group="replicated"),
                down_proj=SimpleNamespace(parallel_group="replicated"),
            ),
        )
        self.moe.topk.topk_config = SimpleNamespace(
            apply_routed_scaling_factor_on_output=True, routed_scaling_factor=2.0,
        )
        self.moe.topk.is_draft = False
        self.ops = Mock()
        self.ops.enabled.return_value = True
        self.ops.pack_w4a8.side_effect = lambda w, s: (w.to(torch.int32), s.squeeze(-1) * 16)
        self.runner = self.ops.build_runner.return_value
        modules = {
            "hcu_adapter.kernels": SimpleNamespace(humming_megamoe_dtk=self.ops),
            "sglang.srt.runtime_context": SimpleNamespace(get_parallel=lambda: self.parallel),
            "sglang.srt.layers.moe.utils": SimpleNamespace(
                get_moe_a2a_backend=lambda: SimpleNamespace(is_deepep=lambda: True),
                is_tbo_enabled=lambda: False, is_sbo_enabled=lambda: False,
            ),
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(patch.dict(os.environ, {
            "X3_P_HUMMING_MEGAMOE": "1", "SGLANG_HCU_W4A8_SHARED_OVERLAP": "1",
            "HCU_PLUGIN_MINIMAX_M31_HUMMING": "off",
        }))

    def _load_layer(self):
        self.native._attach(None, self.moe)
        self.assertTrue(self.quant.prepare_experts(self.layer))

    def test_default_fallback_and_kill_switch(self):
        original = Mock()
        x, batch = object(), object()
        with patch.dict(os.environ, X3_P_HUMMING_MEGAMOE="0"):
            self.native._attach(None, self.moe)
            self.assertFalse(hasattr(self.layer, "_minimax_humming_native"))
        self.ops.enabled.return_value = False
        self.native._attach(None, self.moe)
        self.assertFalse(self.quant.prepare_experts(self.layer))
        self.assertIs(self.native._forward_deepep(original, self.moe, x, batch), original.return_value)
        original.assert_called_once_with(self.moe, x, batch)
        self.ops.pack_w4a8.assert_not_called()

    def test_draft_and_unrouted_layers_keep_original_forward(self):
        for draft, topk_draft, layer_id in (
            (True, False, 3), (False, True, 3), (False, False, 2), (False, False, 60),
        ):
            self.layer.is_draft = draft
            self.moe.topk.is_draft = topk_draft
            self.layer.layer_id = layer_id
            self.native._attach(None, self.moe)
            self.assertFalse(hasattr(self.layer, "_minimax_humming_native"))
        self.ops.enabled.assert_not_called()

    def test_prefill_packs_once_and_applies_routed_scale_only_in_topk(self):
        self._load_layer()
        self.assertEqual(self.ops.pack_w4a8.call_count, 2)
        self.assertTrue(torch.all(self.layer.w13_weight_scale == 2))
        self.assertTrue(torch.all(self.layer.w2_weight_scale == 1))
        self.ops.build_runner.assert_called_once_with(
            group=self.group.device_group, control_group=self.group.cpu_group,
            role="prefill", capacity=4096,
            activation_limit=7.0, activation_alpha=1.702, activation_beta=1.0,
        )
        with self.assertRaisesRegex(RuntimeError, "already packed"):
            self.quant.prepare_experts(self.layer)
        x = torch.ones(2, 4)
        topk = SimpleNamespace(topk_ids=torch.arange(4).repeat(2, 1), topk_weights=x * 0.5)
        self.moe.topk.return_value = topk
        self.moe._forward_shared_experts.return_value = x * 3
        self.runner.side_effect = lambda hidden, ids, weights, w13, w2, **kw: (
            hidden * weights.sum(1, keepdim=True) + kw["shared_out"]
        )
        batch = SimpleNamespace(attn_cp_metadata=SimpleNamespace(per_rank_actual_token=[5000] + [2] * 7))
        result = self.native._forward_deepep(Mock(), self.moe, x, batch)
        self.assertTrue(torch.equal(result, x * 5))
        self.assertIs(self.runner.call_args.args[1], topk.topk_ids)
        self.assertIs(self.runner.call_args.args[2], topk.topk_weights)
        self.assertEqual(self.runner.call_args.kwargs["global_max_tokens"], 5000)
        self.assertIs(self.runner.call_args.kwargs["shared_out"], self.moe._forward_shared_experts.return_value)
        self.moe._forward_shared_experts.assert_called_once_with(x)

    def test_decode_fuses_shared_and_rejects_uncoordinated_overflow(self):
        self.parallel.attn_cp_size = 1
        self.parallel.attn_dp_size = 8
        self.layer.layer_id = 59
        self._load_layer()
        x = torch.ones(129, 4)
        batch = SimpleNamespace(global_num_tokens_cpu=[129] * 8)
        with self.assertLogs(self.native._LOG, level="INFO") as log:
            result = self.native._forward_deepep(Mock(), self.moe, x, batch)
        self.assertIn("role=decode capacity=128", log.output[0])
        self.assertIn("layer=59", log.output[0])
        self.assertIs(result, self.runner.return_value)
        self.assertEqual(self.runner.call_args.kwargs["rounds"], 2)
        self.assertIs(self.runner.call_args.kwargs["shared_out"], self.moe._forward_shared_experts.return_value)
        with self.assertRaisesRegex(ValueError, "synchronized"):
            self.native._decode_rounds(None, 129, 128)

    def test_prefill_side_stream_joins_before_adding_shared_once(self):
        self._load_layer()
        x = Mock(is_cuda=True, shape=(3, 6144))
        main, side = Mock(), Mock()
        self.runner.return_value = torch.full((3, 1), 2.0)
        shared = torch.full((3, 1), 3.0)
        self.moe._forward_shared_experts.return_value = shared
        context = sys.modules["sglang.srt.runtime_context"]
        context.get_stream = Mock(return_value=side)
        with (
            patch.object(self.native, "_can_overlap", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=main),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.Tensor, "record_stream") as record,
        ):
            result = self.native._forward_deepep(Mock(), self.moe, x, None)
        side.wait_stream.assert_called_once_with(main)
        main.wait_stream.assert_called_once_with(side)
        x.record_stream.assert_called_once_with(side)
        record.assert_called_once_with(main)
        self.assertIsNone(self.runner.call_args.kwargs["shared_out"])
        self.assertIsNone(self.runner.call_args.kwargs["global_max_tokens"])
        self.assertTrue(torch.equal(result, torch.full((3, 1), 5.0)))

    def test_decode_idle_rank_still_participates_in_every_round(self):
        self.parallel.attn_cp_size = 1
        self.parallel.attn_dp_size = 8
        self._load_layer()
        self.assertEqual(self.ops.build_runner.call_args.kwargs["capacity"], 128)
        self.assertEqual(self.ops.build_runner.call_args.kwargs["role"], "decode")
        x = torch.empty(0, 6144)
        self.moe.topk.empty_topk_output.return_value = SimpleNamespace(
            topk_ids=torch.empty(0, 4, dtype=torch.int32), topk_weights=torch.empty(0, 4),
        )
        self.runner.return_value = x
        for peak, rounds in ((0, 1), (128, 1), (129, 2)):
            batch = SimpleNamespace(global_num_tokens_cpu=[0] * 7 + [peak])
            self.assertIs(self.native._forward_deepep(Mock(), self.moe, x, batch), x)
            self.assertEqual(self.runner.call_args.kwargs["rounds"], rounds)
        self.assertEqual(self.runner.call_count, 3)
        self.moe._compute_router_logits.assert_not_called()
        self.moe._forward_shared_experts.assert_not_called()

    def test_invalid_layout_or_missing_scale_is_rejected_before_pack(self):
        self.cfg.gate_up_interleaved = True
        with self.assertRaisesRegex(ValueError, "non-interleaved"):
            self.native._attach(None, self.moe)
        self.cfg.gate_up_interleaved = False
        self.moe.topk.topk_config.apply_routed_scaling_factor_on_output = False
        with self.assertRaisesRegex(ValueError, "routed scale"):
            self.native._attach(None, self.moe)
        self.ops.pack_w4a8.assert_not_called()

    def test_release_before_destroying_the_ep_group(self):
        self._load_layer()
        events = []
        self.ops.close_runners.side_effect = lambda: events.append("close")
        def destroy(group):
            events.append("destroy")

        self.native._destroy_group(destroy, self.group)
        self.native._destroy_group(destroy, self.group)
        self.assertEqual(events, ["close", "destroy", "destroy"])
