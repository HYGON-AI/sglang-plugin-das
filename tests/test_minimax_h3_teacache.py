# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_teacache as tea
from sglang.multimodal_gen.configs.sample.minimax_h3 import (
    FastH3SamplingParams,
    MiniMaxH3SamplingParams,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SIGMAS_EXTRA_KEY,
)


class MiniMaxH3TeaCacheTests(unittest.TestCase):
    def make_state(self, threshold=0.1):
        params, coefficients = tea._resolve_params(
            {"teacache_thresh": threshold, "start_skipping": 1}
        )
        state = tea._RequestState(None, params, coefficients, 5, 0)
        state.set_target_rows(torch.tensor([3, 4]), torch.tensor([1]))
        return state

    def test_snapshot_survives_inplace_block_and_excludes_reference_rows(self):
        state = self.make_state()
        hidden = torch.arange(10, dtype=torch.bfloat16).reshape(5, 2)
        before = hidden.clone()
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        hidden.add_(4)
        state.record(hidden)
        self.assertIsNone(state.snapshot)

        state.step = 1
        current = before + 1
        expected = current.clone()
        expected[[1, 3, 4]] += 4
        self.assertFalse(state.begin_step(current, probe))
        torch.testing.assert_close(state.restore(current), expected)

    def test_audio_change_refreshes_cache(self):
        state = self.make_state()
        hidden = torch.zeros(5, 2)
        initial = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, initial))
        state.record(hidden)
        state.step = 1
        audio_changed = initial.clone()
        audio_changed[-1] *= 1.2
        self.assertTrue(state.begin_step(hidden, audio_changed))
        self.assertEqual(state.completed_steps, [0, 1])

    def test_forced_step_restarts_accumulator_and_final_step_computes(self):
        state = self.make_state()
        hidden = torch.zeros(5, 2)
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        state.record(hidden)
        state.step = 1
        self.assertFalse(state.begin_step(hidden, probe * 1.05))
        self.assertGreater(state.accumulated_rel_l1_distance, 0.0)

        state.step = 2
        self.assertTrue(state.begin_step(hidden, probe * 1.05, force=True))
        self.assertEqual(state.accumulated_rel_l1_distance, 0.0)
        state.record(hidden)
        state.step = 4
        self.assertTrue(state.begin_step(hidden, probe * 1.05))

    def test_nonfinite_probe_forces_a_refresh(self):
        state = self.make_state()
        hidden = torch.zeros(5, 2)
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        state.record(hidden)
        state.step = 1
        probe[0, 0] = float("nan")
        self.assertTrue(state.begin_step(hidden, probe))

    def test_original_sampling_validation_and_opt_in(self):
        original_validate = MiniMaxH3SamplingParams._validate
        def validate(params):
            return tea.around_validate(original_validate, params)

        validation = patch.object(MiniMaxH3SamplingParams, "_validate", validate)
        validation.start()
        self.addCleanup(validation.stop)

        self.assertFalse(MiniMaxH3SamplingParams(prompt="cat").enable_teacache)
        params = MiniMaxH3SamplingParams(prompt="cat", enable_teacache=True)
        self.assertTrue(params.enable_teacache)
        self.assertIs(params.enable_cache_dit, False)
        with self.assertRaisesRegex(ValueError, "base MiniMax H3"):
            FastH3SamplingParams(prompt="cat", enable_teacache=True)
        for field in ("enable_spectrum", "enable_cache_dit"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "disabled"):
                MiniMaxH3SamplingParams(prompt="cat", enable_teacache=True, **{field: True})
        with self.assertRaisesRegex(ValueError, "flow_shift"):
            MiniMaxH3SamplingParams(prompt="cat", enable_teacache=True, flow_shift=-1)
        with self.assertRaisesRegex(ValueError, "threshold"):
            MiniMaxH3SamplingParams(
                prompt="cat", enable_teacache=True, teacache_params={"teacache_thresh": -1}
            )

    def test_video_api_forwards_additional_params_through_h3_contract(self):
        from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
            VideoGenerationsRequest,
        )
        from sglang.multimodal_gen.runtime.entrypoints.openai.utils import request_model_kwargs

        request = VideoGenerationsRequest(
            prompt="cat", enable_teacache=True, teacache_params={"teacache_thresh": 0.05}
        )
        fields = MiniMaxH3SamplingParams.video_request_extra_fields()
        patched_fields = minimax_h3.after_video_request_extra_fields(fields, MiniMaxH3SamplingParams)
        with patch.object(MiniMaxH3SamplingParams, "video_request_extra_fields", return_value=patched_fields):
            extra = request_model_kwargs(request, MiniMaxH3SamplingParams, "video")
        self.assertTrue(request.enable_teacache)
        self.assertEqual(extra["teacache_params"], {"teacache_thresh": 0.05})
        params, coefficients = tea._resolve_params(extra["teacache_params"])
        self.assertEqual(params.teacache_thresh, 0.05)
        self.assertEqual(params.get_skip_step_range(49), (5, 48))
        self.assertEqual(coefficients, [1.0, 0.0])

    def test_request_scope_clears_state_on_failure_and_next_request(self):
        server = SimpleNamespace(
            num_gpus=1,
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            dit_layerwise_offload=False,
            use_fsdp_inference=False,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            attention_backend_config={"dense_steps": 1},
        )
        batch = SimpleNamespace(
            request_id="test",
            enable_teacache=True,
            teacache_params=None,
            extra={MINIMAX_H3_SIGMAS_EXTRA_KEY: {"video": [1.0, 0.5, 0]}},
        )
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            with tea.request_scope(batch, server):
                failed_state = tea._REQUEST.get()
                failed_state.residual = torch.ones(1)
                raise RuntimeError("request failed")
        self.assertIsNone(tea._REQUEST.get())
        with tea.request_scope(batch, server):
            state = tea._REQUEST.get()
            self.assertIsNot(state, failed_state)
            self.assertIsNone(state.residual)
            self.assertEqual(state.params.teacache_thresh, 0.10)
            self.assertEqual(state.params.get_skip_step_range(49), (5, 48))
            self.assertEqual(state.coefficients, [1.0, 0.0])
        batch.teacache_params = {"teacache_thresh": 0}
        with tea.request_scope(batch, server):
            self.assertIsNone(tea._REQUEST.get())


if __name__ == "__main__":
    unittest.main()
