import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class Int8NormalAlignmentTests(unittest.TestCase):
    def configure(self, enabled):
        path = ROOT/'hcu_sglang/layers/moe/deepep_fp8.py'
        node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'around_ep_init')
        scope = {'_is_hcu': True, '_use_hcu_modern_channel_fp8_deepep': lambda _: False,
                 '_use_hcu_legacy_channel_fp8_deepep': lambda _: False}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
        parent = ModuleType('hcu_sglang.layers.moe')
        mori = ModuleType(parent.__name__+'.mori_das')
        int8 = ModuleType(parent.__name__+'.deepep_int8')
        mori.configure_ep_layer = lambda *args: False
        int8.configure_layer = lambda layer, config: setattr(layer, 'use_int8_w8a8_deepgemm', enabled)
        parent.mori_das = mori
        layer = SimpleNamespace(quant_method=object(), dispatcher=SimpleNamespace(quant_config={}, set_quant_config=Mock()))
        def original(layer, quant_config=None):
            return 'constructed'
        with patch.dict(sys.modules, {m.__name__: m for m in (parent, mori, int8)}):
            self.assertEqual(scope['around_ep_init'](original, layer, quant_config=object()), 'constructed')
        return layer.dispatcher.set_quant_config

    def alignment(self, config):
        path = ROOT/'hcu_sglang/layers/moe/deepep_current.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'needs_256_alignment' for t in n.targets))
        scope = {'self': SimpleNamespace(quant_config=config), '_hcu_deepgemm_is_selected': lambda: False,
                 'use_groupgemm': True, 'get_model': lambda: SimpleNamespace(quantization='slimquant_w4a8'),
                 '_use_fp8_w8a8_moe': False, '_use_marlin_w16a16_moe': False}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
        return 256 if scope['needs_256_alignment'] else 128

    def test_int8_auto_runner_counts_match_index_padding(self):
        config = self.configure(True).call_args.args[0]
        alignment = self.alignment(config)
        counts = [128, 128, 128] + [0] * 33
        dispatched_rows = sum((n+alignment-1)//alignment*alignment for n in counts)
        index_rows = sum((n+255)//256*256 for n in counts)
        self.assertEqual(dispatched_rows, index_rows)
        self.assertEqual(dispatched_rows, 768)
        self.assertEqual(config['normal_dispatcher_output_dtype'], 'int8')

    def test_other_quantization_keeps_original_configuration(self):
        self.configure(False).assert_not_called()

    def test_missing_contract_reproduces_observed_384_vs_768(self):
        self.assertEqual(self.alignment({'hcu_w8a8_int8_dispatch': True}), 128)
