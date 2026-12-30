from pathlib import Path
import ast
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from hcu_sglang.disagg.scheduler import around_is_fully_idle

_MINIMAX = Path(__file__).resolve().parents[1] / "hcu_sglang/multimodal_gen/minimax_h3.py"
_SPEC = importlib.util.spec_from_file_location("_hcu_test_minimax_h3", _MINIMAX)
minimax_h3 = importlib.util.module_from_spec(_SPEC)
with patch.dict(sys.modules, {"hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True)}):
    _SPEC.loader.exec_module(minimax_h3)


class TestDASReleaseAdapters(unittest.TestCase):
    def test_dp_generation_health_probe_skips_only_the_heartbeat_gate(self):
        original = Mock(return_value=False)
        scheduler = SimpleNamespace(attn_dp_enabled=True)
        self.assertTrue(around_is_fully_idle(original, scheduler, for_health_check=True))
        original.assert_not_called()
        self.assertFalse(around_is_fully_idle(original, scheduler))
        scheduler.attn_dp_enabled = False
        self.assertFalse(around_is_fully_idle(original, scheduler, for_health_check=True))

    def test_minimax_checkpoint_flows_into_native_resolution(self):
        quant = SimpleNamespace(compressed_adaln=True, fused=True)
        env = {
            "hcu_sglang.multimodal_gen.minimax_h3_quant": SimpleNamespace(
                inspect_quant_checkpoint=Mock(return_value=(quant, True, (1025, 8)))
            )
        }
        server = SimpleNamespace(
            model_variant="ref2va", should_use_fsdp_for_component=Mock(return_value=False)
        )
        arch = SimpleNamespace()
        resolver = Mock()

        def load(*args):
            curve, markers = minimax_h3.around_inspect_checkpoint(Mock(), ["dit.safetensors"])
            self.assertEqual(curve, (1025, 8))
            config = minimax_h3.around_resolve_checkpoint_quantization(Mock(), markers)
            self.assertIs(config, quant)
            return minimax_h3.around_resolve_load_spec(
                resolver, checkpoint_quant_config=config, server_args=server,
                component_name="transformer", arch_config=arch,
            )

        with patch.dict(sys.modules, env), patch.object(minimax_h3, "is_hcu", return_value=True):
            self.assertIs(
                minimax_h3.around_transformer_load(load, object(), "dit", server),
                resolver.return_value,
            )
        self.assertTrue(arch.checkpoint_uses_diffusers_layout)
        env[next(iter(env))].inspect_quant_checkpoint.assert_called_once_with(
            ["dit.safetensors"], "ref2va"
        )
        self.assertIsNone(minimax_h3._loading_args.get())

    def test_slimquant_filters_only_packed_expert_shape_metadata(self):
        path = Path(__file__).resolve().parents[1] / (
            "hcu_sglang/models/deepseek/deepseek_common/methods/weight_loader.py"
        )
        source = ast.parse(path.read_text(encoding="utf-8"))
        guard = next(
            node.test for node in ast.walk(source)
            if isinstance(node, ast.If) and ".mlp.experts." in ast.unparse(node.test)
            and "compressed_tensors_packed" in ast.unparse(node.test)
        )
        expr = compile(ast.Expression(guard), str(path), "eval")
        for packed in (False, True):
            model = SimpleNamespace(quant_config=SimpleNamespace(compressed_tensors_packed=packed))
            for name, expected in (
                ("model.layers.0.mlp.experts.0.up_proj.weight_shape", packed),
                ("model.layers.0.mlp.experts.0.up_proj.weight_packed", False),
                ("model.layers.0.mlp.up_proj.weight_shape", False),
            ):
                self.assertEqual(eval(expr, {"self": model, "name": name}), expected)

    def test_minimax_video_rotary_selects_dedicated_operator_for_packed_qk(self):
        device, fp16, bf16, int64 = object(), object(), object(), object()
        original = Mock()
        rotary = Mock()
        dtype_module = SimpleNamespace(
            float16=fp16, bfloat16=bf16, int64=int64,
            compiler=SimpleNamespace(is_compiling=lambda: False),
        )
        query, key = (
            MagicMock(is_cuda=True, device=device, dtype=bf16, ndim=4, shape=(1, 4, 2, 8))
            for _ in range(2)
        )
        for tensor in (query, key):
            tensor.contiguous.return_value = tensor
        cache = Mock(device=device, dtype=bf16, ndim=2, shape=(4, 8))
        positions = Mock(device=device, dtype=int64, shape=(4,))
        embedding = (None, None, cache, positions)
        with (
            patch.dict(sys.modules, {"torch": dtype_module}),
            patch.object(minimax_h3, "_minimax_h3_rotary", return_value=rotary),
        ):
            self.assertEqual(
                minimax_h3.around_vae_apply_rotary_pos_emb_qk(original, query, key, embedding),
                (query, key),
            )
            rotary.assert_called_once_with(
                positions.contiguous(), query[0].flatten(1), key[0].flatten(1),
                8, cache.contiguous(), True,
            )
            query.is_cuda = False
            self.assertIs(
                minimax_h3.around_vae_apply_rotary_pos_emb_qk(original, query, key, embedding),
                original.return_value,
            )
