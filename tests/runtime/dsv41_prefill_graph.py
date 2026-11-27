# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from hcu_sglang.layers.moe import deepep_current as D
from hcu_sglang.layers.moe import dsv41_prefill_graph as G


class UnifiedPrefillGraphTests(unittest.TestCase):
    def test_installed_loader_reaches_registered_arena_reservation(self):
        from hcu_sglang.models.deepseek.deepseek_v4.hooks import causal_lm
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            maybe_precompile_model_kernels_after_loading,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.plugins.hook_registry import HookRegistry

        model = object.__new__(DeepseekV4ForCausalLM)
        events = []
        with (
            patch.object(causal_lm, "is_hcu", return_value=True),
            patch.object(causal_lm, "get_bool_env_var", return_value=True),
            patch.object(G, "reserve_for_model", side_effect=lambda value: events.append(("arena", id(value)))),
            patch.object(DeepseekV4ForCausalLM, "precompile_kernels_after_loading",
                         lambda value: events.append(("base", id(value)))),
        ):
            HookRegistry.reset()
            try:
                causal_lm.register_hooks()
                HookRegistry.apply_hooks()
                maybe_precompile_model_kernels_after_loading(model, "cpu")
            finally:
                HookRegistry.reset()
        self.assertEqual(events, [("base", id(model)), ("arena", id(model))])

    def test_model_layer_boundary_and_shape_fallback(self):
        inner = NS(_dsv41_prefill_graphs=True)
        module = NS(
            experts=NS(dispatcher=NS(_inners=[inner])),
            gate=NS(e_score_correction_bias_vl=None),
            is_hash=False,
        )
        cp = NS(ranks=list(range(8)))
        parallel = NS(attn_cp_size=8, moe_ep_size=8, tp_group=cp,
                      attn_cp_group=cp, moe_ep_group=cp)
        batch = NS(batch_size=1, extend_seq_lens_cpu=[32768],
                   forward_mode=NS(is_context_parallel_extend=lambda: True),
                   moe_num_token_non_padded=lambda: None)
        x = NS(is_cuda=True, dtype=torch.bfloat16, device=NS(index=0),
               is_contiguous=lambda: True)
        with ExitStack() as stack:
            stack.enter_context(patch.object(G, "get_parallel", return_value=parallel))
            stack.enter_context(patch.object(G, "get_exec", return_value=NS(moe=NS(enable_eplb=False))))
            recorder_type = type("Noop", (), {})
            stack.enter_context(patch.object(G, "_ExpertDistributionRecorderNoop", recorder_type))
            stack.enter_context(patch.object(G, "get_global_expert_distribution_recorder",
                                             return_value=recorder_type()))
            stack.enter_context(patch.object(G, "is_capturing", return_value=False))
            stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
            stack.enter_context(patch.dict(G._arenas, {0: NS()}))
            stack.enter_context(patch.object(G, "_normal_forward", return_value="normal"))
            stack.enter_context(patch.object(G, "_tail_forward", return_value="ll"))
            for layer in range(40):
                module.layer_id = layer
                x.shape = (4096 if layer < 21 else 16, 5120)
                self.assertEqual(G.maybe_forward(module, x, batch), "normal" if layer < 21 else "ll")
                x.shape = (17, 5120)
                self.assertIsNone(G.maybe_forward(module, x, batch))
            module.layer_id = 21
            x.shape = (16, 5120)
            batch.batch_size = 2
            self.assertIsNone(G.maybe_forward(module, x, batch))
            batch.batch_size = 1
            module._dsv41_graph_active = True
            self.assertIsNone(G.maybe_forward(module, x, NS()))
            module._dsv41_graph_active = False
            parallel.moe_ep_group = NS(ranks=list(range(1, 9)))
            self.assertIsNone(G.maybe_forward(module, x, batch))

    def test_tail_restores_dispatcher_on_failure(self):
        low = NS(num_max_dispatch_tokens_per_rank=32, _get_buffer=Mock())
        normal = object()
        dispatcher = object.__new__(D.DeepEPDispatcher)
        dispatcher._dsv41_prefill_graphs = True
        dispatcher._normal_dispatcher, dispatcher._low_latency_dispatcher = normal, low
        module = NS(experts=NS())
        self.assertIs(dispatcher._get_impl(), normal)
        with self.assertRaisesRegex(ValueError, "capture"):
            with G._tail_context(module, dispatcher):
                self.assertIs(dispatcher._get_impl(), low)
                self.assertEqual(low.num_max_dispatch_tokens_per_rank, 16)
                self.assertTrue(module.experts._dsv41_tail_graph)
                raise ValueError("capture")
        self.assertIs(dispatcher._get_impl(), normal)
        self.assertEqual(low.num_max_dispatch_tokens_per_rank, 32)
        self.assertFalse(module._dsv41_graph_active)
        self.assertFalse(module.experts._dsv41_tail_graph)
        low._get_buffer.assert_called_once()

    def test_constructor_scope_allocates_both_dispatchers(self):
        with (
            patch.object(D, "_is_hcu", True),
            patch.object(D, "should_use_aiter_runner", return_value=False),
            patch.object(D, "_DeepEPDispatcherImplNormal"),
            patch.object(D, "_DeepEPDispatcherImplLowLatency"),
        ):
            kwargs = dict(
                group=NS(), router_topk=6, num_experts=384,
                num_local_experts=48, hidden_size=5120, deepep_mode=D.DeepEPMode.NORMAL,
            )
            with D.dsv41_prefill_dispatchers():
                graph = D.DeepEPDispatcher(**kwargs)
                wrong_width = D.DeepEPDispatcher(**{**kwargs, "hidden_size": 2048})
            plain = D.DeepEPDispatcher(**kwargs)
        self.assertIs(graph.deepep_mode, D.DeepEPMode.AUTO)
        self.assertTrue(hasattr(graph, "_low_latency_dispatcher"))
        self.assertIs(wrong_width.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertIs(plain.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertFalse(hasattr(plain, "_low_latency_dispatcher"))

    def test_fixed_dispatch_rejects_host_counts(self):
        arena = object.__new__(G._NormalArena)
        arena.a, arena.oi, arena.scale, arena.mi = (object() for _ in range(4))
        buffer = Mock()
        buffer.get_dispatch_layout.return_value = (None, None, None, None, None)
        buffer.dispatch_scatter.return_value = (1, 2, 3, [], 4, 5)
        normal = NS(_get_buffer=lambda: buffer, async_finish=True)
        x = (torch.empty((4096, 5120), dtype=torch.int8, device="meta"),
             torch.empty((4096, 1), dtype=torch.float32, device="meta"))
        ids = torch.empty((4096, 6), dtype=torch.int64, device="meta")
        with patch.object(D.DeepEPConfig, "get_instance", return_value=NS(normal_dispatch_config=None)):
            self.assertEqual(arena.dispatch(normal, x, ids, None, None), (1, 2, 3, [], 5))
            self.assertEqual(normal.handle, 4)
            args = buffer.dispatch_scatter.call_args.kwargs
            self.assertEqual((args["expert_alignment"], args["num_worst_tokens"]), (64, 32768))
            buffer.dispatch_scatter.return_value = (1, 2, 3, [64], 4, 5)
            with self.assertRaisesRegex(RuntimeError, "host expert counts"):
                arena.dispatch(normal, x, ids, None, None)


if __name__ == "__main__":
    unittest.main()
