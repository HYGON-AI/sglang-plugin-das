import os
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from hcu_sglang.environ import register_envs

register_envs()


class TestDsv41DecodeOpt5Cpu(unittest.TestCase):
    def test_parse_lplb_layers_and_hybrid_downgrade(self):
        from hcu_sglang.config import get_lplb_selected_layers, parse_lplb_layers
        from hcu_sglang.eplb import expert_location_dispatch as eld
        from hcu_sglang.eplb import integration

        self.assertIsNone(parse_lplb_layers(None))
        self.assertIsNone(parse_lplb_layers(""))
        self.assertEqual(parse_lplb_layers("5, 9-11, 14"), frozenset({5, 9, 10, 11, 14}))
        with self.assertRaises(ValueError):
            parse_lplb_layers("-1")
        with self.assertRaises(ValueError):
            parse_lplb_layers("11-9")

        fake_meta = SimpleNamespace(
            num_layers=16,
            ep_size=32,
            num_physical_experts=416,
            physical_to_logical_map=torch.zeros((16, 416), dtype=torch.int32),
            logical_to_all_physical_map=torch.zeros((16, 384, 4), dtype=torch.int32),
            logical_to_all_physical_map_num_valid=torch.ones((16, 384), dtype=torch.int32),
            logical_to_rank_dispatch_physical_map=torch.zeros((16, 384), dtype=torch.int32),
        )
        fake_exec = SimpleNamespace(
            moe=SimpleNamespace(ep_dispatch_algorithm="lp", moe_a2a_backend="megamoe")
        )
        fake_parallel = SimpleNamespace(moe_ep_rank=3, moe_ep_group="ep_group")

        with mock.patch.dict(os.environ, {"SGLANG_LPLB_LAYERS": "5,9-11"}, clear=False):
            self.assertEqual(get_lplb_selected_layers(), frozenset({5, 9, 10, 11}))
            with (
                mock.patch.object(eld, "get_exec", return_value=fake_exec),
                mock.patch.object(eld, "get_parallel", return_value=fake_parallel),
                mock.patch.object(
                    eld, "get_global_expert_location_metadata", return_value=fake_meta
                ),
            ):
                info_hot = eld.ExpertLocationDispatchInfo.init_new(9)
                info_cold = eld.ExpertLocationDispatchInfo.init_new(2)
                self.assertEqual(info_hot.ep_dispatch_algorithm, "lp")
                self.assertEqual(info_cold.ep_dispatch_algorithm, "static")

            recorded_layers = []
            with (
                mock.patch("sglang.srt.runtime_context.get_exec", return_value=fake_exec),
                mock.patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
                mock.patch.object(
                    integration,
                    "get_global_expert_location_metadata",
                    return_value=fake_meta,
                ),
                mock.patch.object(integration, "assert_lplb_supported_model"),
                mock.patch.object(integration, "clear_global_lplb_solvers"),
                mock.patch.object(
                    integration,
                    "LPLBSolver",
                    side_effect=lambda **kw: SimpleNamespace(**kw),
                ),
                mock.patch.object(
                    integration,
                    "set_global_lplb_solver",
                    side_effect=lambda lid, _s: recorded_layers.append(lid),
                ),
            ):
                integration.init_lplb_solvers(
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
                    )
                )
            self.assertEqual(recorded_layers, [5, 9, 10, 11])

    def test_striped_static_dispatch_spreads_across_tokens_and_ranks(self):
        from hcu_sglang.config import (
            EP_STATIC_DISPATCH_POLICY_ENV,
            configure_ep_static_dispatch_policy,
            ep_static_dispatch_policy,
        )
        from hcu_sglang.eplb import expert_location_dispatch as eld

        configure_ep_static_dispatch_policy("striped")
        try:
            self.assertEqual(ep_static_dispatch_policy(), "striped")
            all_map = torch.tensor(
                [[10, 20, 30, -1], [40, -1, -1, -1]], dtype=torch.int32
            )
            num_valid = torch.tensor([3, 1], dtype=torch.int32)
            rank_map = torch.tensor([10, 40], dtype=torch.int32)
            topk_ids = torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=torch.int32)

            info_r0 = eld.ExpertLocationDispatchInfo(
                ep_dispatch_algorithm="static",
                partial_logical_to_rank_dispatch_physical_map=rank_map,
                partial_logical_to_all_physical_map=all_map,
                partial_logical_to_all_physical_map_num_valid=num_valid,
                num_physical_experts=64,
                rank_invariant=False,
                layer_id=0,
                source_rank=0,
            )
            out_r0 = eld.topk_ids_logical_to_physical(topk_ids, info_r0)
            self.assertTrue(
                torch.equal(
                    out_r0,
                    torch.tensor([[10, 40], [20, 40], [30, 40]], dtype=torch.int32),
                )
            )

            info_r1 = eld.ExpertLocationDispatchInfo(
                ep_dispatch_algorithm="static",
                partial_logical_to_rank_dispatch_physical_map=rank_map,
                partial_logical_to_all_physical_map=all_map,
                partial_logical_to_all_physical_map_num_valid=num_valid,
                num_physical_experts=64,
                rank_invariant=False,
                layer_id=0,
                source_rank=1,
            )
            out_r1 = eld.topk_ids_logical_to_physical(topk_ids, info_r1)
            self.assertTrue(
                torch.equal(
                    out_r1,
                    torch.tensor([[20, 40], [30, 40], [10, 40]], dtype=torch.int32),
                )
            )

            info_inv = eld.ExpertLocationDispatchInfo(
                ep_dispatch_algorithm="static",
                partial_logical_to_rank_dispatch_physical_map=rank_map,
                partial_logical_to_all_physical_map=all_map,
                partial_logical_to_all_physical_map_num_valid=num_valid,
                num_physical_experts=64,
                rank_invariant=True,
                layer_id=0,
                source_rank=1,
            )
            out_inv = eld.topk_ids_logical_to_physical(topk_ids, info_inv)
            self.assertTrue(
                torch.equal(
                    out_inv,
                    torch.tensor([[10, 40], [10, 40], [10, 40]], dtype=torch.int32),
                )
            )
        finally:
            os.environ.pop(EP_STATIC_DISPATCH_POLICY_ENV, None)

    def test_try_small_copy_bypass_toggle(self):
        from hcu_sglang import kernel_compat

        orig = mock.Mock(return_value=True)
        with (
            mock.patch.object(kernel_compat, "is_hcu", return_value=True),
            mock.patch.dict(
                os.environ, {"SGLANG_HCU_DISABLE_TRITON_SMALL_COPY": "1"}, clear=False
            ),
        ):
            self.assertFalse(kernel_compat.around_try_small_copy(orig, [], []))
            orig.assert_not_called()

        with (
            mock.patch.object(kernel_compat, "is_hcu", return_value=True),
            mock.patch.dict(
                os.environ, {"SGLANG_HCU_DISABLE_TRITON_SMALL_COPY": "0"}, clear=False
            ),
        ):
            self.assertTrue(kernel_compat.around_try_small_copy(orig, [], []))
            orig.assert_called_once()

    def test_dspark_draft_fast_metadata_ring_buffer_and_reuse(self):
        from hcu_sglang import speculative_compat

        proposer = SimpleNamespace(
            draft_model_runner=SimpleNamespace(device="cpu"),
            _num_token_non_padded=torch.zeros((), dtype=torch.int32),
            _dp_moe_sync=True,
            _draft_block_spec_info="spec",
        )
        batch = SimpleNamespace(
            can_run_decode_cuda_graph=True,
            is_extend_in_batch=False,
            dp_spec_prefill_coordination_applied=False,
            global_num_tokens=[1, 2, 3, 4],
            global_num_tokens_for_logprob=[1, 2, 3, 4],
        )
        cached_nt = torch.tensor(70, dtype=torch.int32)
        fb = SimpleNamespace(
            input_ids=torch.zeros(70, dtype=torch.int32),
            global_num_token_non_padded=cached_nt,
            global_num_token_non_padded_cpu=70,
        )
        with (
            mock.patch.object(speculative_compat, "is_hcu", return_value=True),
            mock.patch.dict(
                os.environ, {"SGLANG_HCU_FAST_DSPARK_DRAFT_META": "1"}, clear=False
            ),
            mock.patch(
                "sglang.srt.speculative.dspark_components.dspark_draft._make_num_token_non_padded"
            ) as mk_nt,
            mock.patch(
                "sglang.srt.speculative.dspark_components.dspark_draft.spec_scale_global_num_tokens",
                return_value=([6, 12, 18, 24], [6, 12, 18, 24]),
            ),
            mock.patch(
                "sglang.srt.utils.is_pin_memory_available", return_value=False
            ),
        ):
            speculative_compat.around_fill_dp_moe_sync_metadata(
                mock.Mock(), proposer, fb, batch
            )
            mk_nt.assert_not_called()
            self.assertIs(fb.global_num_token_non_padded, cached_nt)
            self.assertEqual(fb.global_num_tokens_gpu.tolist(), [6, 12, 18, 24])
            self.assertEqual(
                fb.global_num_tokens_for_logprob_gpu.tolist(), [6, 12, 18, 24]
            )
            self.assertEqual(proposer._hcu_gnt_ring_idx, 1)

    def test_mega_moe_fused_shared_add_matches_reference(self):
        from hcu_sglang.layers.moe import mega_moe

        routed_raw = torch.tensor([[1.0, -2.0], [3.5, 4.0]], dtype=torch.bfloat16)
        shared_raw = torch.tensor([[0.25, 0.5], [-1.0, 2.0]], dtype=torch.bfloat16)
        scale = 2.5
        ref = routed_raw.clone()
        ref.mul_(scale)
        ref.add_(shared_raw)

        moe = SimpleNamespace(
            experts=SimpleNamespace(
                _mega_moe_hcu_w4a8_weights=True,
                should_fuse_routed_scaling_factor_in_topk=False,
            ),
            shared_experts=object(),
            alt_stream=None,
            num_fused_shared_experts=0,
            routed_scaling_factor=scale,
            topk=SimpleNamespace(
                topk_config=SimpleNamespace(apply_routed_scaling_factor_on_output=False)
            ),
            _forward_shared_experts=lambda _x: shared_raw.clone(),
        )
        observed_flags = []

        def fake_routed(_m, _h, _fb, _ig, _nt, apply_routed_scaling_factor=True):
            observed_flags.append(apply_routed_scaling_factor)
            return routed_raw.clone()

        with (
            mock.patch.object(mega_moe, "_is_hcu", True),
            mock.patch.object(mega_moe, "_run_mega_routed", side_effect=fake_routed),
            mock.patch.object(mega_moe, "should_use_mega_moe", return_value=True),
            mock.patch.object(mega_moe, "get_is_capture_mode", return_value=False),
            mock.patch.dict(
                os.environ, {"SGLANG_HCU_FUSE_MEGA_MOE_SHARED_ADD": "1"}, clear=False
            ),
        ):
            out = mega_moe.forward_mega_moe(
                moe, torch.zeros((2, 2), dtype=torch.bfloat16)
            )
        self.assertEqual(observed_flags, [False])
        self.assertTrue(torch.allclose(out, ref))

    def test_backend_caches_and_mhc_hcu_fused_routing(self):
        from hcu_sglang.models.deepseek.current_v4.execution import mhc
        from hcu_sglang.models.deepseek.current_v4.hcu_backend.backend import (
            DeepseekV4AttnBackend,
        )

        be = DeepseekV4AttnBackend.__new__(DeepseekV4AttnBackend)
        be._dspark_uniform_extend_lens_cache = {}
        be._forward_combined_lens_cache = {}

        t1 = be._get_dspark_uniform_extend_lens(14, 5, torch.device("cpu"))
        t2 = be._get_dspark_uniform_extend_lens(14, 5, torch.device("cpu"))
        self.assertIs(t1, t2)
        self.assertEqual(t1.tolist(), [5] * 14)

        k1 = torch.ones((48, 1), dtype=torch.int32)
        k2 = torch.ones((48, 1), dtype=torch.int32) * 2
        c1 = be._get_combined_topk_lengths(k1, k2, k1.reshape(-1), k2.reshape(-1))
        c2 = be._get_combined_topk_lengths(k1, k2, k1.reshape(-1), k2.reshape(-1))
        self.assertIs(c1, c2)
        self.assertEqual(c1.tolist(), [3] * 48)
        be._clear_forward_combined_lens_cache()
        c3 = be._get_combined_topk_lengths(k1, k2, k1.reshape(-1), k2.reshape(-1))
        self.assertIsNot(c1, c3)

        class FakeCudaBf16Tensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        x = torch.randn((14, 4, 64), dtype=torch.bfloat16).as_subclass(FakeCudaBf16Tensor)
        hc = SimpleNamespace(
            fn=torch.randn((24, 256), dtype=torch.float32),
            scale=torch.ones(24, dtype=torch.float32),
            base=torch.zeros(24, dtype=torch.float32),
            tf32_parts=None,
            bf16_parts=None,
            cfg=SimpleNamespace(
                mult=4,
                sinkhorn_iters=20,
                rms_eps=1e-6,
                eps=1e-6,
                cp_prefill=False,
            ),
        )
        expected = (
            torch.ones((14, 4)),
            torch.ones((14, 4)),
            torch.ones((14, 4, 4)),
        )
        with (
            mock.patch.object(mhc, "_is_hcu", True),
            mock.patch.object(mhc, "_use_hcu_hc_mix_stats", False),
            mock.patch.object(mhc, "_is_gfx95_supported", False),
            mock.patch(
                "hcu_sglang.kernels.mhc.hc_mix_stats_sinkhorn", return_value=expected
            ) as fused_mock,
        ):
            got = mhc._mix_stats_impl(hc, x)
        fused_mock.assert_called_once()
        self.assertIs(got, expected)
