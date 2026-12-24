# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang.models import minimax_m31_dspark


class TestMiniMaxDSparkCommitScope(unittest.TestCase):
    def _run_commit(
        self, *, hisparse, mode, fp8=False, expect_scope=True, weight_type="float",
        backend="none", dp=True, hip="6.0", hosts_draft=True,
    ):
        active = False
        entries = []

        @contextmanager
        def draft_context():
            nonlocal active
            if active:
                raise AssertionError("Draft TP scope entered twice")
            active = True
            entries.append("draft")
            try:
                yield
            finally:
                active = False

        def commit_hidden(*, commit_lens):
            self.assertTrue(active)
            return commit_lens

        arch = "MiniMaxM3SparseForConditionalGeneration" if fp8 else "MiniMaxM3SparseForCausalLM"
        group = {
            "weights": {"type": weight_type, "num_bits": 8, "strategy": "channel", "dynamic": False},
            "input_activations": {"type": "float", "num_bits": 8, "strategy": "token", "dynamic": True},
        }
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[arch]),
            hf_quant_config={
                "format": "float-quantized",
                "config_groups": {"group_0": group},
            } if fp8 else {},
        )
        worker = SimpleNamespace(
            _hosts_draft=hosts_draft,
            _draft_context=draft_context,
            _verify_executor=SimpleNamespace(commit_hidden=commit_hidden),
            model_runner=SimpleNamespace(model_config=model_config),
        )
        runtime = SimpleNamespace(
            get_disagg=lambda: SimpleNamespace(disaggregation_mode=mode),
            get_memory=lambda: SimpleNamespace(enable_hisparse=hisparse),
            get_parallel=lambda: SimpleNamespace(attn_dp_enabled=dp),
            get_spec=lambda: SimpleNamespace(speculative_algorithm="DSPARK"),
            get_model=lambda: SimpleNamespace(
                quantization="compressed-tensors" if fp8 else "slimquant_w4a8_marlin",
            ),
            get_exec=lambda: SimpleNamespace(moe=SimpleNamespace(moe_a2a_backend=backend)),
        )
        modules = {
            "sglang.srt.runtime_context": runtime,
            "torch": SimpleNamespace(version=SimpleNamespace(hip=hip)),
        }
        with patch.dict(sys.modules, modules):
            minimax_m31_dspark._scope_verify_hidden_commit(None, worker)
            if not expect_scope:
                self.assertIs(worker._verify_executor.commit_hidden, commit_hidden)
                return
            if hisparse:
                with draft_context():
                    result = worker._verify_executor.commit_hidden(commit_lens=3)
            else:
                result = worker._verify_executor.commit_hidden(commit_lens=3)

        self.assertEqual(result, 3)
        self.assertEqual(entries, ["draft"])
        self.assertFalse(active)
        self.assertEqual(worker._verify_executor.commit_hidden is commit_hidden, hisparse)

    def test_ifb_enters_draft_scope_around_commit(self):
        self._run_commit(hisparse=False, mode="null")

    def test_channel_fp8_ifb_enters_draft_scope_around_commit(self):
        self._run_commit(hisparse=False, mode="null", fp8=True)

    def test_channel_fp8_leaves_other_paths_untouched(self):
        for overrides in (
            {"weight_type": "int"},
            {"mode": "decode"},
            {"backend": "deepep"},
            {"dp": False},
            {"hip": None},
            {"hosts_draft": False},
        ):
            with self.subTest(**overrides):
                config = {"mode": "null", **overrides}
                self._run_commit(hisparse=False, fp8=True, expect_scope=False, **config)

    def test_pd_decode_without_hisparse_uses_draft_scope(self):
        self._run_commit(hisparse=False, mode="decode")

    def test_hisparse_commit_uses_its_existing_scope(self):
        for mode in ("null", "decode"):
            with self.subTest(mode=mode):
                self._run_commit(hisparse=True, mode=mode)
        self._run_commit(hisparse=True, mode="null", fp8=True)
