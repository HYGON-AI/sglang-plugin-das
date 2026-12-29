import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from hcu_sglang.models.qwen import qwen38_verify


class Qwen38VerifyTests(unittest.TestCase):
    def setUp(self):
        self.config = NS(
            model_type="qwen4_exp_text", num_experts=512, qwen38_flash_empty_verify=True
        )
        self.layer = NS(config=self.config, attn_tp_size=1, is_qsa=True, attn_output_gate=True)
        self.parallel = NS(attn_dp_size=8, attn_cp_size=1, attn_dcp_size=1)
        self.forward = NS(sp_active=False)
        self.attn = NS(input_scattered=False)
        self.mode = NS(is_target_verify=lambda: True)
        self.batch = NS(forward_mode=self.mode)
        self.positions = object()
        self.empty = NS(shape=(0, 2560))
        self.original = Mock()
        modules = {
            "sglang.srt.runtime_context": NS(
                get_parallel=lambda: self.parallel, get_forward=lambda: self.forward
            ),
            "sglang.srt.layers.layer_boundary": NS(get_attn_tp_context=lambda: self.attn),
        }
        context = patch.dict(sys.modules, modules)
        context.start()
        self.addCleanup(context.stop)

    def call(self, hidden):
        return qwen38_verify.around_self_attention(
            self.original, self.layer, self.positions, hidden, self.batch
        )

    def assert_delegates(self, hidden):
        self.original.reset_mock()
        self.assertIs(self.call(hidden), self.original.return_value)
        self.original.assert_called_once_with(
            self.layer, positions=self.positions, hidden_states=hidden, forward_batch=self.batch
        )

    def test_reuse_local_empty_rows(self):
        self.assertIs(self.call(self.empty), self.empty)
        self.original.assert_not_called()

    def test_default_off_and_other_inputs(self):
        for hidden in (NS(shape=(4, 2560)), NS(shape=(0, 2048)), (self.empty, None)):
            with self.subTest(hidden=hidden):
                self.assert_delegates(hidden)
        del self.config.qwen38_flash_empty_verify
        self.assert_delegates(self.empty)

    def test_original_for_other_models_modes_and_parallel_layouts(self):
        for obj, key, value in (
            (self.config, "qwen38_flash_empty_verify", False),
            (self.config, "qwen38_flash_empty_verify", "true"),
            (self.config, "model_type", "qwen3_5_text"),
            (self.config, "source_model_type", "qwen4"),
            (self.config, "source_model_type", "qwen4_moe"),
            (self.config, "num_experts", 256),
            (self.layer, "is_qsa", False),
            (self.layer, "attn_output_gate", False),
            (self.layer, "attn_tp_size", 2),
            (self.parallel, "attn_dp_size", 1),
            (self.parallel, "attn_cp_size", 2),
            (self.parallel, "attn_dcp_size", 2),
            (self.forward, "sp_active", True),
            (self.attn, "input_scattered", True),
            (self.mode, "is_target_verify", lambda: False),
        ):
            with self.subTest(key=key, value=value), patch.object(obj, key, value, create=True):
                self.assert_delegates(self.empty)


if __name__ == "__main__":
    unittest.main()
