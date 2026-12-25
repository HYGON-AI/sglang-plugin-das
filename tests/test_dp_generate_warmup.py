from __future__ import annotations

import ast
import asyncio
import importlib.util
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock


class DPGenerateWarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("requires the pinned SGLang package")
        root = Path(spec.origin).parent
        cls.request = runpy.run_path(str(root / "api/v1/api_types.py"))[
            "GenerateRequest"
        ]
        source = root / "srt/entrypoints/http_server.py"
        tree = ast.parse(source.read_text())
        names = {"_execute_server_warmup", "_send_disaggregation_warmup_requests"}
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        cls.warmups = compile(tree, str(source), "exec")

    def _server(self, ranks, skip_tokenizer=True):
        http = Mock()
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = {"is_generation": True}
        http.post.return_value.status_code = 200
        serving = SimpleNamespace(api_key=None, skip_tokenizer_init=skip_tokenizer)
        scope = dict(
            requests=http,
            logger=Mock(),
            asyncio=asyncio,
            aiohttp=MagicMock(),
            time=Mock(),
            get_parallel=lambda: SimpleNamespace(
                num_dp_ranks=ranks, attn_dp_enabled=True
            ),
            get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
            get_serving=lambda: serving,
            get_model=Mock(),
            ssl_verify_of=Mock(),
            get_observability=lambda: SimpleNamespace(
                debug_tensor_dump_input_file=None
            ),
            envs=Mock(),
            _global_state=Mock(),
            ServerStatus=Mock(),
            FAKE_BOOTSTRAP_HOST="fake",
        )
        scope["envs"].SGLANG_WARMUP_TIMEOUT.get.return_value = 0
        exec(self.warmups, scope)
        return scope

    def test_batched_dp_attention_payload_is_decodable(self):
        for ranks in (1, 8):
            for skip in (True, False):
                with self.subTest(ranks=ranks, skip_tokenizer=skip):
                    scope = self._server(ranks, skip)
                    self.assertTrue(
                        scope["_execute_server_warmup"](
                            SimpleNamespace(url=lambda: "http://localhost")
                        )
                    )
                    posts = scope["requests"].post.call_args_list
                    self.assertTrue(posts)
                    count = 0
                    for call in posts:
                        self.assertEqual(call.args[0], "http://localhost/generate")
                        body = call.kwargs["json"]
                        self.request.from_json_value(body)
                        payload = body["input_ids" if skip else "text"]
                        count += (
                            len(payload)
                            if isinstance(payload, list)
                            and isinstance(payload[0], list if skip else str)
                            else 1
                        )
                    self.assertEqual(count, ranks)

    def test_disaggregated_warmup_covers_each_dp_rank_once(self):
        scope = self._server(8)
        session = scope["aiohttp"].ClientSession.return_value.__aenter__.return_value
        session.post = MagicMock()
        response = session.post.return_value.__aenter__.return_value
        response.status = 200
        response.read = unittest.mock.AsyncMock()
        statuses = asyncio.run(
            scope["_send_disaggregation_warmup_requests"](
                "http://localhost", {}, True, 30
            )
        )
        self.assertEqual(statuses, [200] * 8)
        decoded = [
            self.request.from_json_value(call.kwargs["json"])
            for call in session.post.call_args_list
        ]
        self.assertCountEqual([req.routed_dp_rank for req in decoded], range(8))
