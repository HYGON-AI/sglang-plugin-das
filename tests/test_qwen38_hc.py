import unittest
from contextvars import Context
from types import SimpleNamespace

from hcu_sglang.models.qwen.qwen38_hc import enabled, ordered_hc, scope_ordered_hc


class TestQwen38HC(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            model_type="qwen4_exp_text",
            num_experts=512,
            hidden_size=2560,
            hc_count=4,
            hc_lowrank=320,
            qwen38_flash_ordered_hc=True,
        )

    def test_scope(self):
        self.assertTrue(enabled(self.config))
        self.assertFalse(enabled(None))
        for name, value in (
            ("model_type", "qwen3_5_moe_text"),
            ("source_model_type", "qwen4"),
            ("num_experts", 256),
            ("hidden_size", 2048),
            ("hc_count", 2),
            ("hc_lowrank", 128),
            ("qwen38_flash_ordered_hc", False),
            ("qwen38_flash_ordered_hc", "true"),
            ("qwen38_flash_ordered_hc", 1),
        ):
            with self.subTest(name=name, value=value):
                config = SimpleNamespace(**vars(self.config))
                setattr(config, name, value)
                self.assertFalse(enabled(config))
        del self.config.qwen38_flash_ordered_hc
        self.assertFalse(enabled(self.config))

    def test_nested_models(self):
        model = SimpleNamespace(config=self.config)

        @scope_ordered_hc
        def forward(original, model, *args, **kwargs):
            return original(*args, **kwargs)

        def outer(value):
            self.assertTrue(ordered_hc.get())
            self.assertFalse(Context().run(ordered_hc.get))
            self.assertFalse(forward(ordered_hc.get, SimpleNamespace()))
            self.assertTrue(ordered_hc.get())
            self.assertEqual(value, 9)
            raise RuntimeError("test")

        with self.assertRaisesRegex(RuntimeError, "test"):
            forward(outer, model, value=9)
        self.assertFalse(ordered_hc.get())


if __name__ == "__main__":
    unittest.main()
