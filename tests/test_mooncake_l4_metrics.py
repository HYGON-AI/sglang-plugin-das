import asyncio
import importlib.util
import logging
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from hcu_sglang.mem_cache import mooncake_client_metrics as client
from hcu_sglang.mem_cache import mooncake_metrics as routes


class TLSFailure(ConnectionError):
    pass


class TestMooncakeServiceIdentity(unittest.TestCase):
    def test_successful_report_access_logs_are_silent_without_configuration(self):
        config = {"handlers": {"access": {}}, "loggers": {"uvicorn.access": {}}}
        name = "sglang_uvicorn_access_path_filter"
        routes.after_log_config(None, config)
        routes.after_log_config(None, config)
        self.assertEqual(config["handlers"]["access"]["filters"], [name])
        self.assertEqual(config["loggers"]["uvicorn.access"]["filters"], [name])
        for path, status, visible in (
            (client.SNAPSHOT_PATH, 204, False),
            (client.SNAPSHOT_PATH + "?rank=0", 204, False),
            (client.SNAPSHOT_PATH + "/other", 204, True),
            (client.SNAPSHOT_PATH, 401, True),
            (client.SNAPSHOT_PATH, 500, True),
            ("/generate", 204, True),
        ):
            with self.subTest(path=path, status=status):
                original = Mock(return_value=True)
                record = logging.LogRecord("uvicorn.access", 20, __file__, 1, "", (), None)
                record.request_line = f"POST {path} HTTP/1.1"
                record.status_code = status
                self.assertEqual(routes.around_log_filter(original, None, record), visible)
                self.assertEqual(original.call_count, int(visible))

    def make_snapshot_reporter(self):
        reporter = object.__new__(client.MooncakeClientMetricsReporter)
        reporter._store = SimpleNamespace(get_client_metrics=Mock(return_value="mooncake_reads 1"))
        reporter._url = f"http://leader:30000{client.SNAPSHOT_PATH}"
        reporter._api_key = "test-key"
        reporter._verify = "ca.pem"
        reporter._labels = {"mooncake_client": "test"}
        reporter._stopped = threading.Event()
        session = MagicMock()
        session.__enter__.return_value = session
        session.headers = {}
        requests = SimpleNamespace(
            Session=lambda: session, ConnectionError=ConnectionError, Timeout=TimeoutError,
            exceptions=SimpleNamespace(SSLError=TLSFailure),
        )
        return reporter, session, requests

    def test_reporter_waits_for_receiver_before_collecting_a_snapshot(self):
        reporter, session, requests = self.make_snapshot_reporter()
        wait = Mock(return_value=False)
        reporter._stopped.wait = wait

        def get(*args, **kwargs):
            reporter._store.get_client_metrics.assert_not_called()
            session.post.assert_not_called()
            if session.get.call_count == 1:
                raise requests.ConnectionError("receiver still starting")
            return SimpleNamespace(status_code=204)

        def post(*args, **kwargs):
            reporter._stopped.set()
            return SimpleNamespace(status_code=204)

        session.get.side_effect = get
        session.post.side_effect = post
        with patch.dict(sys.modules, {"requests": requests}), patch.object(client, "logger") as log:
            reporter._run()
        self.assertEqual(session.get.call_count, 2)
        reporter._store.get_client_metrics.assert_called_once()
        session.post.assert_called_once()
        self.assertEqual(session.post.call_args.kwargs["timeout"], (2, 5))
        self.assertEqual(session.get.call_args.kwargs["verify"], "ca.pem")
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])
        self.assertEqual(session.headers["Authorization"], "Bearer test-key")
        self.assertEqual(wait.call_args_list, [call(1), call(5)])
        log.warning.assert_not_called()

    def test_reporter_can_stop_before_receiver_is_ready(self):
        reporter, session, requests = self.make_snapshot_reporter()
        session.get.side_effect = requests.ConnectionError("receiver still starting")
        reporter._stopped.wait = Mock(side_effect=lambda _: reporter._stopped.set() or True)
        with patch.dict(sys.modules, {"requests": requests}):
            reporter._run()
        session.get.assert_called_once()
        reporter._store.get_client_metrics.assert_not_called()
        session.post.assert_not_called()

    def test_receiver_warns_after_grace_or_immediately_on_auth_and_tls_errors(self):
        for failure, ticks, interval, warning_attempt in (
            (ConnectionError("receiver still starting"), [0, 299, 300], 1, 2),
            (SimpleNamespace(status_code=401), [0, 1, 2], 5, 1),
            (TLSFailure("certificate"), [0, 1, 2], 5, 1),
        ):
            with self.subTest(failure=failure):
                reporter, session, requests = self.make_snapshot_reporter()
                reporter._stopped.wait = Mock(return_value=False)
                session.get.side_effect = [failure, failure, SimpleNamespace(status_code=204)]
                with (
                    patch.dict(sys.modules, {"requests": requests}),
                    patch.object(client.time, "monotonic", side_effect=ticks),
                    patch.object(client, "logger") as log,
                ):
                    attempts = []
                    log.warning.side_effect = lambda *args: attempts.append(session.get.call_count)
                    self.assertTrue(reporter._wait_for_receiver(session))
                self.assertEqual(attempts, [warning_attempt])
                self.assertEqual(reporter._stopped.wait.call_args_list, [call(interval)] * 2)
                session.post.assert_not_called()

    def test_native_registration_conflict_keeps_store_ready(self):
        native = SimpleNamespace(set_service_endpoint=Mock(return_value=-1))
        store = SimpleNamespace(store=native, config=SimpleNamespace(standalone_storage=False))
        with (
            patch.object(routes, "_server_args", return_value=SimpleNamespace(enable_metrics=False)),
            patch.object(routes, "_get_service_endpoint", return_value="192.0.2.5:30000"),
            self.assertLogs(routes.logger, level="WARNING") as captured,
        ):
            result = object()
            self.assertIs(routes.after_warmup(result, store), result)
        native.set_service_endpoint.assert_called_once_with("192.0.2.5:30000")
        self.assertIn("192.0.2.5:30000 (code -1)", captured.output[0])
        self.assertIn("continuing cache initialization", captured.output[0])

    def test_service_endpoint_uses_bind_host_local_ip_or_shared_leader(self):
        def format_host_port(host, port):
            return SimpleNamespace(
                to_host_port_str=lambda: f"[{host}]:{port}" if ":" in host else f"{host}:{port}",
            )

        address = Mock(side_effect=format_host_port)
        address.resolve_host.side_effect = lambda host: {"leader": "192.0.2.5"}.get(host, host)
        address.parse.return_value = SimpleNamespace(host="leader")
        local_ip = Mock(return_value="2001:db8::2")
        with patch.dict(sys.modules, {
            "sglang.srt.utils.network": SimpleNamespace(
                NetworkAddress=address, get_local_ip_auto=local_ip
            )
        }):
            for host, nodes, expected in (
                ("198.51.100.1", 2, "192.0.2.5:30000"),
                ("[2001:db8::1]", 1, "[2001:db8::1]:30000"),
                ("0.0.0.0", 1, "[2001:db8::2]:30000"),
                ("::", 2, "192.0.2.5:30000"),
            ):
                args = SimpleNamespace(
                    host=host, port=30000, nnodes=nodes, dist_init_addr="leader:1234"
                )
                self.assertEqual(routes._get_service_endpoint(args), expected)
        local_ip.assert_called_once_with()
        self.assertEqual(address.parse.call_args_list, [call("leader:1234")] * 2)

    def test_warmup_registers_native_identity_without_client_reporting(self):
        native = SimpleNamespace(set_service_endpoint=Mock(return_value=0))
        store = SimpleNamespace(store=native, config=SimpleNamespace(standalone_storage=False))
        with (
            patch.object(routes, "_server_args", return_value=SimpleNamespace(enable_metrics=False)),
            patch.object(routes, "_get_service_endpoint", return_value="192.0.2.5:30000"),
            patch.object(routes, "start_client_metrics_reporter") as client_reporter,
        ):
            result = object()
            self.assertIs(routes.after_warmup(result, store), result)
            native.set_service_endpoint.assert_called_once_with("192.0.2.5:30000")
            client_reporter.assert_not_called()

    def test_store_warmup_and_close_own_one_client_reporter(self):
        class Store:
            config = SimpleNamespace(standalone_storage=False)
            store = SimpleNamespace(set_service_endpoint=Mock(return_value=0))

        store = Store()
        distributed = SimpleNamespace(is_initialized=lambda: True, get_rank=lambda: 3)
        with (
            patch.dict(sys.modules, {"torch": SimpleNamespace(distributed=distributed)}),
            patch.object(routes, "_server_args", return_value=SimpleNamespace(enable_metrics=True)),
            patch.object(routes, "_get_service_endpoint", return_value="192.0.2.5:30000"),
            patch.object(routes, "start_client_metrics_reporter") as start,
        ):
            routes.after_warmup(None, store)
            routes.after_warmup(None, store)
            start.assert_called_once()
            self.assertEqual(start.call_args.args[2:], ("192.0.2.5:30000", 3))
            routes.before_close(store)
            routes.before_close(store)
            start.return_value.close.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec("prometheus_client"), "Prometheus test dependency")
class TestMooncakeClientMetrics(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        env = patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.directory.name})
        env.start()
        self.addCleanup(env.stop)

    def payload(self, sequence=1, count=10):
        identifier = "a" * 32
        return {
            "client_id": identifier,
            "labels": dict(zip(client.CLIENT_LABELS, (identifier, "host", "13", "2"))),
            "metrics": f"# TYPE mooncake_reads counter\nmooncake_reads {count}\n",
            "sequence": sequence,
        }

    def scrape(self):
        from prometheus_client import CollectorRegistry, generate_latest

        registry = CollectorRegistry()
        registry.register(client.MooncakeClientCollector())
        return generate_latest(registry).decode()

    def test_reports_replace_older_sequences(self):
        client.receive_snapshot(self.payload(sequence=2))
        client.receive_snapshot(self.payload(count=99))
        self.assertIn('} 10.0', self.scrape())
        self.assertNotIn('} 99.0', self.scrape())

    def test_invalid_metrics_do_not_replace_snapshot(self):
        client.receive_snapshot(self.payload())
        invalid = dict(self.payload(sequence=2), metrics="unrelated 1\n")
        with self.assertRaises(ValueError):
            client.receive_snapshot(invalid)
        self.assertIn("mooncake_reads_total", self.scrape())

    def test_expired_snapshot_no_longer_exports_payload(self):
        with patch.object(client.time, "monotonic", return_value=10):
            client.receive_snapshot(self.payload())
        with patch.object(client.time, "monotonic", return_value=41):
            scraped = self.scrape()
        self.assertNotIn("mooncake_reads_total", scraped)
        self.assertIn('} 0.0', scraped)

    def test_reporter_waits_for_receiver_and_passes_tls_config(self):
        server_args = SimpleNamespace(api_key="key", ssl_ca_certs="ca.pem")
        with patch.object(client.threading, "Thread"):
            reporter = client.MooncakeClientMetricsReporter(Mock(), "https://host", server_args, 2)
        session = Mock()
        session.get.side_effect = [SimpleNamespace(status_code=503), SimpleNamespace(status_code=204)]
        with patch.object(reporter._stopped, "wait", return_value=False):
            self.assertTrue(reporter._wait_for_receiver(session))
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(session.get.call_args.kwargs["verify"], "ca.pem")

    def test_only_successful_snapshot_access_log_is_quiet(self):
        original = Mock(return_value=True)
        for status, visible in ((204, False), (401, True), (500, True)):
            record = logging.LogRecord(
                "uvicorn.access", 20, __file__, 1, "%s %s %s %s %s",
                ("host", "POST", client.SNAPSHOT_PATH + "?rank=0", "1.1", status), None,
            )
            self.assertEqual(routes.around_log_filter(original, None, record), visible)

    def test_http_route_uses_official_api_key_middleware_and_exports_metrics(self):
        if not importlib.util.find_spec("fastapi"):
            self.skipTest("FastAPI test dependency")
        try:
            from sglang.srt.utils.auth import add_api_key_middleware
        except ModuleNotFoundError:
            self.skipTest("SGLang official auth module required")
        from fastapi import FastAPI
        from starlette.testclient import TestClient

        app = FastAPI()
        routes.around_http_metrics(None, app)
        # SGLang 1.0 passes the keys through a callable: (api_key, admin_api_key)
        add_api_key_middleware(app, get_keys=lambda: ("key", None))
        with TestClient(app) as web:
            self.assertEqual(web.get(client.SNAPSHOT_PATH).status_code, 401)
            headers = {"Authorization": "Bearer key"}
            self.assertEqual(web.get(client.SNAPSHOT_PATH, headers=headers).status_code, 204)
            self.assertEqual(web.post(client.SNAPSHOT_PATH, headers=headers, json=self.payload()).status_code, 204)
            self.assertIn("mooncake_reads_total", web.get("/metrics").text)

    def test_grpc_sidecar_uses_same_snapshot_and_auth(self):
        if not importlib.util.find_spec("aiohttp"):
            self.skipTest("aiohttp test dependency")
        try:
            from sglang.srt.utils.auth import AuthLevel
        except ModuleNotFoundError:
            self.skipTest("SGLang official auth module required")
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        async def check():
            app = web.Application()
            context = routes._grpc_args.set(SimpleNamespace(api_key="key", admin_api_key=None))
            try:
                routes.around_grpc_metrics(None, app)
            finally:
                routes._grpc_args.reset(context)
            async with TestClient(TestServer(app)) as remote:
                unauth = await remote.get(client.SNAPSHOT_PATH)
                self.assertEqual(unauth.status, 401)
                headers = {"Authorization": "Bearer key"}
                result = await remote.post(client.SNAPSHOT_PATH, headers=headers, json=self.payload())
                self.assertEqual(result.status, 204)
                metric = await remote.get("/metrics")
                self.assertIn("mooncake_reads_total", await metric.text())

        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
