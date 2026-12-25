import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = "SGLANG_HTTP_SERVER_APP_PATH"
WORKER_APP = "hcu_sglang.tokenizer_worker_app:app"


class TestMiniMaxM31TokenizerWorker(unittest.TestCase):
    def test_selected_plugin_publishes_worker_app_without_overriding_an_explicit_app(self):
        hooks = SimpleNamespace(register_hooks=Mock())
        deps = {
            "hcu_sglang.config": SimpleNamespace(
                minimax_batch_invariant_router_enabled=lambda: False
            ),
            "hcu_sglang.layers.quantization.registry": hooks,
            "hcu_sglang.models": SimpleNamespace(
                minimax_m31_dspark=hooks, minimax_m31_seq_lens=hooks,
                minimax_m31_media_limits=hooks,
                minimax_m31_reasoning_budget=hooks,
                minimax_m31_mooncake=hooks,
                minimax_m31_request_policy=hooks,
            ),
            "hcu_sglang.eplb": SimpleNamespace(minimax_m31=hooks),
        }
        for plugins, override, expected in (
            ("hcu_minimax_m31", {}, WORKER_APP),
            ("hcu_minimax_m31", {APP_PATH: "custom:app"}, "custom:app"),
            ("hcu", {}, None),
            ("hcu,hcu_minimax_m31", {}, None),
        ):
            with self.subTest(plugins=plugins, override=override):
                env = {
                    "SGLANG_PLUGINS": plugins,
                    "HCU_PLUGIN_MINIMAX_M31_QUANT": "0",
                    **override,
                }
                with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, deps):
                    source = ROOT / "hcu_sglang/models/minimax_m31.py"
                    runpy.run_path(str(source))["register"]()
                    self.assertEqual(os.environ.get(APP_PATH), expected)

    def test_spawned_app_loads_hooks_and_preserves_the_native_asgi_object(self):
        native_app = object()
        load_plugins = Mock()
        deps = {
            "sglang.srt.entrypoints.http_server": SimpleNamespace(app=native_app),
            "sglang.srt.plugins": SimpleNamespace(load_plugins=load_plugins),
        }
        source = ROOT / "hcu_sglang/tokenizer_worker_app.py"
        with patch.dict(sys.modules, deps):
            module = runpy.run_path(str(source))
        load_plugins.assert_called_once_with()
        self.assertIs(module["app"], native_app)
