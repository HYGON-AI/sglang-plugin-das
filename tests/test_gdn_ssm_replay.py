import argparse
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import gdn_ssm_replay as replay


def config(**overrides):
    defaults = dict(
        speculative_algorithm="NEXTN", speculative_num_steps=3, speculative_num_draft_tokens=4,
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
    def test_cli_flag_is_independent_of_cache_strategy(self):
        parser = argparse.ArgumentParser()
        choices = ("auto", "no_buffer", "extra_buffer", "extra_buffer_lazy")
        strategy = parser.add_argument("--mamba-radix-cache-strategy", choices=choices, default="auto")
        replay.add_cli_flag(parser)
        replay.add_cli_flag(parser)
        self.assertEqual(strategy.choices, choices)
        self.assertEqual(parser.parse_args([]).mamba_radix_cache_strategy, "auto")
        for name in choices:
            parsed = parser.parse_args(["--mamba-radix-cache-strategy", name])
            self.assertEqual(parsed.mamba_radix_cache_strategy, name)
            self.assertFalse(replay.selected(parsed))

    def test_cli_records_only_explicit_valid_opt_in(self):
        parser = argparse.ArgumentParser()
        replay.add_cli_flag(parser)
        configured, ordinary = config(), config()
        replay.configure_from_cli(configured, parser.parse_args([replay.CLI_FLAG], namespace=config()))
        replay.configure_from_cli(ordinary, parser.parse_args([], namespace=config(speculative_num_steps=None)))
        self.assertTrue(replay.selected(configured))
        self.assertFalse(replay.selected(ordinary))
        for overrides in (
            {"speculative_num_steps": None}, {"speculative_eagle_topk": None},
            {"speculative_num_draft_tokens": 5}, {"mamba_radix_cache_strategy": "auto"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                raw = parser.parse_args([replay.CLI_FLAG], namespace=config(**overrides))
                replay.configure_from_cli(ordinary, raw)
        self.assertFalse(replay.selected(ordinary))

    def test_invalid_verify_and_parallel_config(self):
        for names in (
            {"speculative_algorithm": None}, {"speculative_algorithm": "EAGLE3"},
            {"speculative_num_steps": 2}, {"speculative_num_draft_tokens": 3},
            {"speculative_eagle_topk": 2}, {"speculative_adaptive": True},
            {"tp_size": 4}, {"pp_size": 2}, {"page_size": 32},
            {"enable_linear_replayssm_spec": True}, {"enable_int8_mamba_checkpoint": True},
        ):
            with self.subTest(overrides=names), self.assertRaises(ValueError):
                replay.validate_config(config(**names))
        replay.validate_config(config())
        replay.validate_config(config(speculative_algorithm="EAGLE"))

    def test_radix_policy_is_validated_without_rewriting(self):
        for overrides in (
            {"mamba_radix_cache_strategy": "extra_buffer"},
            {"mamba_radix_cache_strategy": "no_buffer"},
            {"disable_overlap_schedule": True},
            {"disable_radix_cache": True},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replay.validate_config(config(**overrides))
        for strategy in ("auto", "no_buffer"):
            with self.subTest(strategy=strategy):
                cfg = config(disable_radix_cache=True, mamba_radix_cache_strategy=strategy)
                replay.validate_config(cfg)
                self.assertEqual(cfg.mamba_radix_cache_strategy, strategy)

    def test_resolution_rejects_unsupported_model_or_device(self):
        parser = argparse.ArgumentParser()
        replay.add_cli_flag(parser)
        cfg = config()
        replay.configure_from_cli(cfg, parser.parse_args([replay.CLI_FLAG], namespace=config()))
        hf_config = SimpleNamespace(
            architectures=["Qwen3_5ForCausalLM"],
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
        )
        device = SimpleNamespace(gcnArchName="gfx936:sramecc+")
        torch = SimpleNamespace(
            version=SimpleNamespace(hip="6.3"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                get_device_properties=lambda index: device,
            ),
        )
        environment = SimpleNamespace(gdn_fusion=False)
        modules = {
            "torch": torch,
            "sglang.srt.arg_groups.model_override_base": SimpleNamespace(
                model_config_of=lambda args: SimpleNamespace(hf_config=hf_config),
            ),
            "sglang.srt.arg_groups.overrides": SimpleNamespace(resolving_view=lambda args: args),
            "sglang.srt.utils": SimpleNamespace(get_bool_env_var=lambda name: environment.gdn_fusion),
        }
        previous = Mock()
        with patch.dict("sys.modules", modules):
            replay.validate_resolution(cfg, previous)
            previous.assert_called_once_with(cfg)
            for target, attr, value, error, message in (
                (hf_config, "architectures", [], ValueError, "Qwen GDN only"),
                (hf_config, "linear_num_value_heads", 32, ValueError, "unsupported GDN layout"),
                (environment, "gdn_fusion", True, ValueError, "forward overlays off"),
                (torch.version, "hip", None, RuntimeError, "requires HIP"),
                (device, "gcnArchName", "gfx938", RuntimeError, "requires gfx936"),
            ):
                with self.subTest(attr=attr), patch.object(target, attr, value):
                    with self.assertRaisesRegex(error, message):
                        replay.validate_resolution(cfg, previous)

    def test_pool_geometry_rejects_unsupported_state_layout(self):
        fp32, bf16 = object(), object()
        torch = SimpleNamespace(float32=fp32, bfloat16=bf16)
        params = SimpleNamespace(
            is_kda=False,
            shape=SimpleNamespace(temporal=(24, 128, 128), conv=((5120, 3),), num_k_heads_per_tp=8),
            dtype=SimpleNamespace(temporal=fp32, conv=bf16),
        )
        with patch.dict("sys.modules", {"torch": torch}):
            replay.check_geometry(params)
            with patch.object(params.dtype, "temporal", bf16):
                with self.assertRaisesRegex(ValueError, "FP32 SSM"):
                    replay.check_geometry(params)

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
        with self.assertRaisesRegex(RuntimeError, "insufficient Mamba/KV memory"):
            replay.plan_budget(available, .9, 1, 48, ratio, layers)
        with self.assertRaisesRegex(RuntimeError, "insufficient Mamba/KV memory"):
            replay.plan_budget(1, .9, 160, 48, 4, layers)


if __name__ == "__main__":
    unittest.main()
