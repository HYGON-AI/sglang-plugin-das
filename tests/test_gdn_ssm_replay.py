import argparse
from types import SimpleNamespace
import unittest

from hcu_sglang.mem_cache import gdn_ssm_replay as replay


def config(**overrides):
    defaults = dict(
        speculative_algorithm="NEXTN", speculative_num_draft_tokens=4,
        speculative_eagle_topk=1, speculative_adaptive=False,
        tp_size=2, pp_size=1, attn_cp_size=1, enable_dp_attention=False,
        page_size=64, enable_linear_replayssm=False, enable_linear_replayssm_spec=False,
        disaggregation_mode="null", enable_hierarchical_cache=False,
        enable_int8_mamba_checkpoint=False, enable_unified_memory=False,
        enable_mixed_chunk=False, enable_mis=False, mamba_ssm_dtype="float32",
        disable_radix_cache=False, mamba_radix_cache_strategy="extra_buffer_lazy",
        disable_overlap_schedule=False,
    )
    return SimpleNamespace(**(defaults | overrides))


class GdnSsmReplayTest(unittest.TestCase):
    def test_cli_extends_existing_choices(self):
        parser = argparse.ArgumentParser()
        legacy = ("no_buffer", "extra_buffer", "extra_buffer_lazy")
        parser.add_argument("--mamba-radix-cache-strategy", choices=legacy, default="no_buffer")
        replay.add_cli_choice(parser)
        replay.add_cli_choice(parser)
        self.assertEqual(parser.parse_args([]).mamba_radix_cache_strategy, "no_buffer")
        for name in (*legacy, replay.STRATEGY):
            self.assertEqual(
                parser.parse_args(["--mamba-radix-cache-strategy", name]).mamba_radix_cache_strategy,
                name,
            )

    def test_verify_and_layout_assertions(self):
        for names in (
            {"speculative_algorithm": None}, {"speculative_num_draft_tokens": 3},
            {"speculative_eagle_topk": 2}, {"speculative_adaptive": True},
            {"tp_size": 4}, {"pp_size": 2}, {"page_size": 32},
            {"enable_linear_replayssm_spec": True}, {"enable_int8_mamba_checkpoint": True},
            {"disable_overlap_schedule": True},
        ):
            with self.subTest(overrides=names), self.assertRaises(AssertionError):
                replay.validate_config(config(**names))
        replay.validate_config(config())
        replay.validate_config(config(disable_radix_cache=True, mamba_radix_cache_strategy="no_buffer"))
        replay.validate_config(config(disable_overlap_schedule=True, mamba_radix_cache_strategy="extra_buffer"))

    def test_budget_charges_live_and_verify_padding_slots(self):
        available = 16 * (1 << 30)
        slots, running, charged = replay.plan_budget(available, .9, 160, 48, 4, 48)
        self.assertEqual((slots, running), (160, 40))
        self.assertEqual(charged, (161 * 1_603_584 + 41 * 127_360) * 48)
        self.assertEqual(replay.plan_budget(available, .9, None, 16, 1, 48)[:2], (16, 16))

    def test_auto_budget_maximizes_slots_under_combined_charge(self):
        available = 20 * (1 << 30)
        layers = 48
        ratio = 3
        budget = int(available * .9 / 1.9)
        slots, requests, charged = replay.plan_budget(available, .9, None, None, ratio, layers)
        self.assertEqual(requests, slots // ratio)
        self.assertLessEqual(charged, budget)
        self.assertGreater(replay.state_bytes(slots + 1, (slots + 1) // ratio, layers), budget)
        with self.assertRaises(AssertionError):
            replay.plan_budget(available, .9, 1, 48, ratio, layers)


if __name__ == "__main__":
    unittest.main()
