import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.models.qwen import qsa_select, qwen38_qsa


def build(**updates):
    indexer = SimpleNamespace(
        compress_ratio=4,
        block_topk=512,
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
    )
    config = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_experts=512,
        hidden_size=2560,
        qwen38_flash_low_index_ties=True,
    )
    for name, value in updates.items():
        setattr(indexer if hasattr(indexer, name) else config, name, value)
    qwen38_qsa.after_init(None, indexer, config)
    return indexer


class TestQwen38Qsa(unittest.TestCase):
    def test_instances(self):
        target = build()
        for key, value in (
            ("qwen38_flash_low_index_ties", None),
            ("qwen38_flash_low_index_ties", "true"),
            ("qwen38_flash_low_index_ties", 1),
            ("qwen38_flash_low_index_ties", False),
            ("model_type", "qwen3_5"),
            ("source_model_type", "qwen4"),
            ("num_experts", 256),
            ("hidden_size", 2048),
            ("block_topk", 2048),
            ("index_n_heads", 8),
            ("index_kv_heads", 2),
            ("index_head_dim", 64),
            ("compress_ratio", 2),
        ):
            with self.subTest(key=key, value=value):
                self.assertFalse(qwen38_qsa.prefer_low_index(build(**{key: value})))
        self.assertTrue(qwen38_qsa.prefer_low_index(target))

    def test_fallback(self):
        original = Mock()
        score = SimpleNamespace(is_cuda=True)
        lengths, starts = object(), object()
        qwen38_qsa.around_fast_topk(original, score, lengths, 512, starts)
        original.assert_called_once_with(score, lengths, 512, starts)
        original.reset_mock()
        qwen38_qsa.select(qwen38_qsa.around_fast_topk, original, score, lengths, 2048)
        original.assert_called_once_with(score, lengths, 2048, None)
        score.is_cuda = False
        original.reset_mock()
        qwen38_qsa.select(qwen38_qsa.around_fast_topk, original, score, lengths, 512)
        original.assert_called_once_with(score, lengths, 512, None)

    def test_deferred_decode_and_failure_cleanup(self):
        def original(*args, **kwargs):
            self.assertTrue(qwen38_qsa._low_index.get())
            self.assertTrue(kwargs["defer_expansion"])
            raise RuntimeError("test")

        with (
            patch.object(qsa_select, "eligible", side_effect=AssertionError),
            self.assertRaisesRegex(RuntimeError, "test"),
        ):
            qsa_select.around_select_decode_tokens(
                original,
                build(),
                None,
                None,
                None,
                None,
                8192,
                None,
                None,
                defer_expansion=True,
            )
        self.assertFalse(qwen38_qsa._low_index.get())


if __name__ == "__main__":
    unittest.main()
