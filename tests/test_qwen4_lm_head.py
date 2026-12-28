from types import SimpleNamespace
from unittest import TestCase

from hcu_sglang.models.qwen.lm_head import _supported_weight


class TestLMHeadWeight(TestCase):
    def setUp(self):
        self.head = SimpleNamespace(
            tp_size=4, org_vocab_size=248320, num_embeddings_padded=248320,
            num_embeddings_per_partition=62080,
        )

    def test_full_weight(self):
        self.assertTrue(_supported_weight(SimpleNamespace(), (248320, 2048)))
        self.assertTrue(_supported_weight(SimpleNamespace(tp_size=1), (248320, 2048)))

    def test_local_weight(self):
        self.assertTrue(_supported_weight(self.head, (62080, 2048)))
        for shape in ((248320, 2048), (62080, 1024), (62079, 2048)):
            with self.subTest(shape=shape):
                self.assertFalse(_supported_weight(self.head, shape))

    def test_inconsistent_shard(self):
        for key in vars(self.head):
            for missing in (True, False):
                fields = vars(self.head).copy()
                if missing:
                    del fields[key]
                else:
                    fields[key] //= 2
                with self.subTest(key=key, missing=missing):
                    self.assertFalse(_supported_weight(SimpleNamespace(**fields), (62080, 2048)))
