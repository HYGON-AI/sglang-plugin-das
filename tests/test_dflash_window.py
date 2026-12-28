import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.speculative_compat import around_dflash_layer_attention_params


class DFlashWindowTests(unittest.TestCase):
    def test_only_sliding_default_can_change(self):
        decoder, encoder = object(), object()
        attention = SimpleNamespace(AttentionType=SimpleNamespace(ENCODER_ONLY=encoder))
        nested = {"dflash_config": {"sliding_window_non_causal": True}}
        with patch.dict(sys.modules, {"sglang.srt.layers.radix_attention": attention}):
            for flags, causal, original_params, expected in (
                ({}, None, (128, decoder), (128, decoder)),
                (nested, None, (128, decoder), (128, encoder)),
                (
                    {"sliding_window_non_causal": True},
                    None,
                    (64, decoder),
                    (64, encoder),
                ),
                (
                    {**nested, "sliding_window_non_causal": False},
                    None,
                    (64, decoder),
                    (64, decoder),
                ),
                (nested, True, (128, decoder), (128, decoder)),
                (nested, False, (128, encoder), (128, encoder)),
                (nested, None, (-1, decoder), (-1, decoder)),
            ):
                with self.subTest(flags=flags, causal=causal, params=original_params):
                    config = SimpleNamespace(
                        **flags,
                        get_text_config=lambda: SimpleNamespace(is_causal=causal),
                    )
                    original = Mock(return_value=original_params)
                    self.assertEqual(
                        around_dflash_layer_attention_params(original, config, 1),
                        expected,
                    )
                    original.assert_called_once_with(config, 1)

    def test_invalid_layer_still_fails_in_upstream(self):
        with self.assertRaisesRegex(ValueError, "layer_id"):
            around_dflash_layer_attention_params(
                Mock(side_effect=ValueError("layer_id")), object(), 4
            )
