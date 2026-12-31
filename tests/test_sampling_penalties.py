# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's speculative-decoding penalty machinery is gone on v1.0.1.

Upstream now keeps per-request penalty state itself (`PenaltyStatePool`),
applies it along the verify tree or block (`PenaltyRows.apply_verify`) and
commits the accepted tokens (`VerifyStep.commit`), so the plugin's
`_History`/`_Step` hooks (`adjusted_*`, `apply_dflash_verify_logits_adjustments`,
`_verify_logits_unadjusted`, `verify_logits_adjustments_are_noop`,
`copy_for_forward`) had nothing left to do and were removed.
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REMOVED_TARGETS = (
    "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.adjusted_from_schedule_batch",
    "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.adjusted_filter_batch",
    "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.adjusted_merge_batch",
    "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.copy_for_forward",
    "sglang.srt.speculative.dflash_utils.apply_dflash_verify_logits_adjustments",
    "sglang.srt.speculative.dflash_worker_v2._verify_logits_unadjusted",
    "sglang.srt.speculative.dspark_components.dspark_draft."
    "_make_num_token_non_padded",
    # DraftBlockProposer._fill_dp_moe_sync_metadata is left out: the penalty hook
    # on it is gone, but hcu_sglang/decode_graph_sync.py re-declares the target for
    # cross-DP decode-graph admission.
    "sglang.srt.speculative.dspark_components.dspark_verify."
    "verify_logits_adjustments_are_noop",
)


class SamplingPenaltiesRemovedTests(unittest.TestCase):
    def test_module_is_gone(self):
        self.assertFalse((ROOT / "hcu_sglang/sampling_penalties.py").exists())

    def test_sampler_wrapper_kept_only_the_zero_row_short_circuit(self):
        text = (ROOT / "hcu_sglang/sampling.py").read_text()
        self.assertNotIn("sampling_penalties", text)
        self.assertNotIn("_hcu_step", text)
        # v1.0.1 reads the batch facts instead of is_all_greedy.
        self.assertNotIn("is_all_greedy", text)
        self.assertIn("facts.all_greedy", text)

    def test_declared_target_contract_no_longer_lists_them(self):
        declared = json.loads(
            (ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text()
        )["expected_hook_targets"]
        for target in REMOVED_TARGETS:
            self.assertNotIn(target, declared)

    def test_prepare_step_replaced_stage_sampling_params(self):
        declared = json.loads(
            (ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text()
        )["expected_hook_targets"]
        self.assertNotIn(
            "sglang.srt.speculative.dspark_components.dspark_draft_sampler."
            "DsparkDraftSampler.stage_sampling_params",
            declared,
        )
        self.assertIn(
            "sglang.srt.speculative.dspark_components.dspark_draft_sampler."
            "DsparkDraftSampler.prepare_step",
            declared,
        )


if __name__ == "__main__":
    unittest.main()
