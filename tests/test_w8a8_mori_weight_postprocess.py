import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.layers import moe
from hcu_sglang.layers.quantization import w8a8_lightop


ROOT = Path(__file__).resolve().parents[1]


def dispatcher_module():
    module = ModuleType('hcu_sglang.layers.moe.mori_das')
    tree = ast.parse((ROOT/'hcu_sglang/layers/moe/mori_das.py').read_text(encoding='utf-8'))
    classes = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and 'Dispatcher' in node.name:
            parents = tuple(classes[b.id] for b in node.bases if isinstance(b, ast.Name) and b.id in classes)
            classes[node.name] = type(node.name, parents or (object,), {})
            setattr(module, node.name, classes[node.name])
    return module, classes


class MoriWeightPostprocessTests(unittest.TestCase):
    def invoke(self, dispatcher, module):
        calls = []
        original = Mock(side_effect=lambda *args: calls.append('original') or 'loaded')
        prepare = Mock(side_effect=lambda layer: calls.append('prepare'))
        utils = ModuleType('hcu_sglang.layers.quantization.hcu_deepgemm_w8a8_utils')
        utils.prepare_w8a8_int8_deepgemm_weights = prepare
        layer = SimpleNamespace(use_int8_w8a8_deepgemm=True, dispatcher=dispatcher)
        with patch.object(w8a8_lightop, '_requested_lightop', return_value=False), \
             patch.object(moe, 'mori_das', module, create=True), \
             patch.dict(sys.modules, {module.__name__: module, utils.__name__: utils}):
            result = w8a8_lightop.around_process_weights_int8(original, object(), layer)
        self.assertEqual(result, 'loaded')
        original.assert_called_once()
        return calls, prepare

    def test_non_mori_dispatchers_prepare_after_original(self):
        module, _ = dispatcher_module()
        self.assertFalse(hasattr(module, 'MoriDasDispatcher'))
        for dispatcher in (None, object(), SimpleNamespace()):
            with self.subTest(dispatcher=type(dispatcher).__name__):
                calls, prepare = self.invoke(dispatcher, module)
                self.assertEqual(calls, ['original', 'prepare'])
                prepare.assert_called_once()

    def test_existing_mori_dispatcher_families_keep_original_layout(self):
        module, classes = dispatcher_module()
        self.assertGreaterEqual(len(classes), 5)
        for name, cls in classes.items():
            with self.subTest(dispatcher=name):
                calls, prepare = self.invoke(object.__new__(cls), module)
                self.assertEqual(calls, ['original'])
                prepare.assert_not_called()


if __name__ == '__main__':
    unittest.main()
