"""CPU-only API negotiation checks; no Torch, native wheel, or master needed.

Run: python -m unittest discover -s tests -p test_mooncake_package_compatibility.py
The fake APIs follow the specified community, HYGON L3, and L4 signatures.
"""

import __future__

import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import mooncake_compat as compat
from hcu_sglang.mem_cache import mooncake_dfs_integration as dfs
from hcu_sglang.mem_cache import mooncake_prefetch as prefetch

class CommunityStore:
    def setup(
        self,
        local_hostname,
        metadata_server,
        global_segment_size,
        local_buffer_size,
        protocol,
        rdma_devices,
        master_server_addr,
        engine=None,
        enable_ssd_offload=False,
        ssd_offload_path="",
        tenant_id="default",
        enable_client_http_server=False,
        client_http_port=9300,
    ):
        self.options = {
            "tenant_id": tenant_id,
            "enable_ssd_offload": enable_ssd_offload,
            "ssd_offload_path": ssd_offload_path,
            "enable_client_http_server": enable_client_http_server,
            "client_http_port": client_http_port,
        }
        return 0


class L3Store(CommunityStore):
    def batch_get_into_layouts(self, layouts):
        pass


class L4Store(L3Store):
    def __init__(self):
        self.releases = 0

    def setup(self, *args, enable_dfs_prefetch=True, **kwargs):
        self.prefetch = enable_dfs_prefetch
        return super().setup(*args, **kwargs)

    def get_capabilities(self):
        return {
            "setup_parameters": list(
                compat.inspect.signature(CommunityStore.setup).parameters
            )
            + ["enable_dfs_prefetch"],
            "features": {
                "dfs_prefetch": True,
                "dfs_health": True,
                "client_http_auto_port": True,
            },
        }

    def disable_dfs_prefetch(self):
        self.releases += 1
        return True

    probe_dfs_read = probe_dfs_write = set_dfs_access_policy = lambda *args: 0
    batch_get_session_start_with_sources = lambda *args: None
    batch_get_session_prefetch = batch_get_session_refresh = lambda *args: None
    dfs_prefetch_arena_available = lambda *args: True


_ARGS = ("127.0.0.1:0", "P2PHANDSHAKE", 1024, 0, "tcp", "", "127.0.0.1:50051", None)


class TestPackageCompatibility(unittest.TestCase):
    def test_explicit_dfs_replicas_use_native_batch_and_group_ids(self):
        native = Mock()
        native.batch_put_from_multi_buffers.return_value = [-1606]
        store = SimpleNamespace(
            store=native,
            _replicate_config_cls=lambda: SimpleNamespace(replica_num=1, dfs_replica_num=0),
            _can_use_group_semantics=lambda: True,
            _uses_multi_buffer=lambda _: True,
            _hcu_dfs_health=Mock(),
        )
        dfs.configure_write_replicas(store, {"memory_replica_num": 0, "dfs_replica_num": 1})
        original = Mock()
        self.assertEqual(dfs.around_write(original, store, ["key"], [[7]], [[4]], ["g"]), [-1606])
        original.assert_not_called()
        config = native.batch_put_from_multi_buffers.call_args.args[-1]
        self.assertEqual((config.replica_num, config.dfs_replica_num, config.group_ids), (0, 1, ["g"]))
        store._hcu_dfs_health.report_operation_timeout.assert_called_once_with("write", -1606)
        for options in (
            {"memory_replica_num": True}, {"dfs_replica_num": -1}, {"memory_replica_num": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                dfs.configure_write_replicas(store, options)

    def test_configured_warmup_waits_for_replica_publication(self):
        native = Mock()
        native.put.return_value = 0
        native.is_exist.side_effect = [0, 1]
        native.get.return_value = bytes(4096)
        store = SimpleNamespace(
            store=native,
            _replicate_config_cls=lambda: SimpleNamespace(replica_num=1, dfs_replica_num=0),
        )
        dfs.configure_write_replicas(store, {"memory_replica_num": 0, "dfs_replica_num": 1})
        original = Mock()
        with patch.object(dfs, "distributed_dfs_enabled", return_value=False), patch.object(dfs.time, "sleep"):
            dfs.around_warmup(original, store)
        original.assert_not_called()
        key, value, config = native.put.call_args.args
        self.assertEqual((config.replica_num, config.dfs_replica_num, value), (0, 1, bytes(4096)))
        native.get.assert_called_once_with(key)

    def test_dedicated_linker_config_is_scoped_to_direct_linker(self):
        from hcu_sglang.mem_cache.external_linker_config import parse_linker_config, with_linker_config

        def construct(linker, args):
            return parse_linker_config(str, "legacy")

        args = SimpleNamespace(unified_cache_external_linker_config="@linker.toml")
        self.assertEqual(with_linker_config(construct, None, args), "@linker.toml")
        self.assertEqual(with_linker_config(construct, None, SimpleNamespace()), "legacy")
        self.assertEqual(parse_linker_config(str, "staged"), "staged")

    def test_setup_matrix_preserves_storage_options(self):
        for cls in (CommunityStore, L3Store, L4Store):
            for metrics in (False, True):
                for prefetch in (False, True):
                    with self.subTest(
                        package=cls.__name__, metrics=metrics, prefetch=prefetch
                    ):
                        store = cls()
                        options = {
                            "tenant_id": "tenant-a",
                            "enable_ssd_offload": True,
                            "ssd_offload_path": "/dfs",
                            "enable_client_http_server": metrics,
                            "client_http_port": 0,
                        }
                        options["enable_dfs_prefetch"] = prefetch
                        self.assertEqual(compat.setup_store(store, _ARGS, options), 0)
                        self.assertEqual(store.options["tenant_id"], "tenant-a")
                        self.assertTrue(store.options["enable_ssd_offload"])
                        self.assertEqual(store.options["ssd_offload_path"], "/dfs")
                        self.assertEqual(
                            store.options["enable_client_http_server"],
                            metrics and cls is L4Store,
                        )
                        if cls is L4Store:
                            self.assertEqual(store.prefetch, prefetch)

    def test_legacy_metrics_port_zero_is_disabled_before_setup(self):
        for cls in (CommunityStore, L3Store):
            with self.subTest(package=cls.__name__):
                store = cls()
                with self.assertLogs(compat.logger, level="WARNING") as captured:
                    result = compat.setup_store(
                        store,
                        _ARGS,
                        {"enable_client_http_server": True, "client_http_port": 0},
                    )
                self.assertEqual(result, 0)
                self.assertIn("automatic client HTTP ports", captured.output[0])
                self.assertFalse(store.options["enable_client_http_server"])
                self.assertEqual(store.options["client_http_port"], 9300)

    def test_legacy_metrics_explicit_port_is_preserved(self):
        for cls in (CommunityStore, L3Store):
            with self.subTest(package=cls.__name__):
                store = cls()
                compat.setup_store(
                    store,
                    _ARGS,
                    {"enable_client_http_server": True, "client_http_port": 15000},
                )
                self.assertTrue(store.options["enable_client_http_server"])
                self.assertEqual(store.options["client_http_port"], 15000)

    @patch.dict(
        "sys.modules",
        {
            "mooncake.store": SimpleNamespace(
                ReadComponent=object, ReadKeyMapping=object, ReadLayout=object
            )
        },
    )
    def test_feature_matrix_without_version_strings(self):
        for cls, layout, l4 in (
            (CommunityStore, False, False),
            (L3Store, True, False),
            (L4Store, True, True),
        ):
            with self.subTest(package=cls.__name__):
                store = cls()
                self.assertEqual(compat.supports_feature(store, "read_layout"), layout)
                for feature in ("dfs_health", "dfs_prefetch"):
                    self.assertEqual(compat.supports_feature(store, feature), l4)

    def test_read_layout_requires_public_descriptor_exports(self):
        exports = {
            name: object for name in ("ReadComponent", "ReadKeyMapping", "ReadLayout")
        }
        store = L4Store()
        store.get_capabilities = lambda: {"features": {"read_layout": True}}
        for missing in exports:
            with self.subTest(missing=missing), patch.dict(
                "sys.modules",
                {
                    "mooncake.store": SimpleNamespace(
                        **{k: v for k, v in exports.items() if k != missing}
                    )
                },
            ):
                self.assertFalse(compat.supports_feature(store, "read_layout"))
        with patch.dict("sys.modules", {"mooncake.store": SimpleNamespace(**exports)}):
            self.assertTrue(compat.supports_feature(store, "read_layout"))

    def test_standalone_declaration_overrides_callable_but_unsupported_api(self):
        store = L4Store()
        declaration = store.get_capabilities()
        declaration["features"]["dfs_prefetch"] = False
        store.get_capabilities = lambda: declaration
        self.assertFalse(compat.supports_feature(store, "dfs_prefetch"))

    def test_legacy_disable_is_noop_and_l4_releases_arena(self):
        compat.disable_dfs_prefetch(CommunityStore())
        compat.disable_dfs_prefetch(L3Store())
        store = L4Store()
        compat.disable_dfs_prefetch(store)
        self.assertEqual(store.releases, 1)

    def test_partial_prefetch_requires_release_api_before_native_setup(self):
        store = L4Store()
        store.disable_dfs_prefetch = None
        with self.assertRaisesRegex(RuntimeError, "disable_dfs_prefetch"):
            compat.setup_store(store, _ARGS, {"enable_dfs_prefetch": True})
        self.assertFalse(hasattr(store, "options"))

    def test_legacy_distributed_dfs_uses_native_warmup(self):
        store = SimpleNamespace(store=L3Store())
        warmup = Mock(return_value="ready")
        with (
            patch.object(dfs, "distributed_dfs_enabled", return_value=True),
            self.assertLogs(dfs.logger, level="WARNING"),
        ):
            self.assertEqual(dfs.around_warmup(warmup, store), "ready")
        warmup.assert_called_once_with(store)
        self.assertFalse(hasattr(store, "_hcu_dfs_health"))

    def test_prefetch_config_requires_fcfs_prefill_or_local_and_pp1(self):
        args = SimpleNamespace(
            _hcu_mooncake_enable_waiting_queue_dfs_prefetch=True,
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            schedule_policy="fcfs",
            disaggregation_mode="prefill",
        )
        self.assertTrue(prefetch.prefetch_configured(args, 1))
        self.assertFalse(prefetch.prefetch_configured(args, 2))
        args.disaggregation_mode = "decode"
        self.assertFalse(prefetch.prefetch_configured(args, 1))
        args.disaggregation_mode = "null"
        self.assertTrue(prefetch.prefetch_configured(args, 1))
        args.schedule_policy = "lpm"
        self.assertFalse(prefetch.prefetch_configured(args, 1))
        args.schedule_policy = "fcfs"
        args.enable_unified_cache_external_linker = False
        self.assertFalse(prefetch.prefetch_configured(args, 1))

    def test_peer_startup_veto_disables_prefetch_and_releases_local_arena(self):
        store = L4Store()
        args = SimpleNamespace(
            _hcu_mooncake_enable_waiting_queue_dfs_prefetch=True,
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            schedule_policy="fcfs",
            disaggregation_mode="prefill",
        )
        params = SimpleNamespace(
            pp_size=1, attn_cp_cache_group=None, attn_tp_cache_group=None, tp_cache_group=None
        )
        linker = SimpleNamespace(storage=SimpleNamespace(store=store))
        flag = Mock()
        flag.item.return_value = 0
        torch = SimpleNamespace(
            tensor=Mock(return_value=flag),
            int=object(),
            distributed=SimpleNamespace(
                is_initialized=lambda: False, ReduceOp=SimpleNamespace(MIN=object())
            ),
        )
        with patch.dict("sys.modules", {"torch": torch}), patch.object(
            prefetch, "_reduce_groups"
        ) as reduce:
            prefetch.initialize(linker, args, params)
        torch.tensor.assert_called_once_with(1, dtype=torch.int)
        reduce.assert_called_once_with((), flag, torch.distributed.ReduceOp.MIN)
        self.assertFalse(linker._hcu_waiting_queue_prefetch_enabled)
        self.assertFalse(hasattr(linker, "_hcu_waiting_queue"))
        self.assertEqual(store.releases, 1)

    def test_local_startup_veto_releases_arena_already_requested_by_storage(self):
        store = L4Store()
        linker = SimpleNamespace(
            storage=SimpleNamespace(store=store, _hcu_dfs_prefetch_requested=True)
        )
        params = SimpleNamespace(
            pp_size=1, attn_cp_cache_group=None, attn_tp_cache_group=None, tp_cache_group=None
        )
        torch = SimpleNamespace(
            tensor=lambda value, **kwargs: SimpleNamespace(item=lambda: value),
            int=object(),
            distributed=SimpleNamespace(
                is_initialized=lambda: False, ReduceOp=SimpleNamespace(MIN=object())
            ),
        )
        with patch.dict("sys.modules", {"torch": torch}):
            prefetch.initialize(linker, SimpleNamespace(), params)
        self.assertEqual(store.releases, 1)
        self.assertFalse(linker._hcu_waiting_queue_prefetch_enabled)
        self.assertFalse(hasattr(linker, "_hcu_waiting_queue"))

    def test_standalone_without_local_arena_does_not_call_unsupported_release(self):
        store = L4Store()
        declaration = store.get_capabilities()
        declaration["client_mode"] = "standalone"
        declaration["features"]["dfs_prefetch"] = False
        store.get_capabilities = lambda: declaration
        store.disable_dfs_prefetch = Mock(return_value=False)
        compat.disable_dfs_prefetch(store)
        store.disable_dfs_prefetch.assert_not_called()

    def test_busy_arena_and_partial_prefetch_do_not_silently_succeed(self):
        store = L4Store()
        store.disable_dfs_prefetch = lambda: False
        with self.assertRaisesRegex(RuntimeError, "requests have started"):
            compat.disable_dfs_prefetch(store)
        store.disable_dfs_prefetch = None
        with self.assertRaisesRegex(RuntimeError, "release its arena"):
            compat.disable_dfs_prefetch(store)

    def test_old_prefetch_package_uses_startup_release_when_gate_is_missing(self):
        class OldPrefetchStore(L4Store):
            setup = CommunityStore.setup
            get_capabilities = None

        store = OldPrefetchStore()
        self.assertEqual(
            compat.setup_store(store, _ARGS, {"enable_dfs_prefetch": False}), 0
        )
        self.assertEqual(store.releases, 1)
        self.assertEqual(
            compat.setup_store(store, _ARGS, {"enable_dfs_prefetch": True}), 0
        )
        self.assertEqual(store.releases, 1)

    def test_setup_failure_never_calls_release(self):
        store = L4Store()
        store.get_capabilities = None
        store.setup = lambda *args: -200
        self.assertEqual(
            compat.setup_store(store, _ARGS, {"enable_dfs_prefetch": False}), -200
        )
        self.assertEqual(store.releases, 0)

    def test_declared_setup_gate_is_honored_without_prefetch_methods(self):
        class GateOnlyStore(CommunityStore):
            def setup(self, *args, enable_dfs_prefetch=True):
                self.prefetch = enable_dfs_prefetch
                return 0

        store = GateOnlyStore()
        compat.setup_store(store, _ARGS, {"enable_dfs_prefetch": False})
        self.assertFalse(store.prefetch)

    def test_unrelated_typeerror_does_not_drop_options_or_retry(self):
        store = CommunityStore()
        store.setup = Mock(side_effect=TypeError("internal failure with tenant_id"))
        with self.assertRaisesRegex(TypeError, "internal failure"):
            compat.setup_store(store, _ARGS, {"tenant_id": "tenant-a"})
        self.assertEqual(store.setup.call_count, 1)

    def test_nested_keyword_typeerror_does_not_retry_setup(self):
        store = SimpleNamespace(
            setup=Mock(
                side_effect=TypeError(
                    "helper() got an unexpected keyword argument 'client_http_port'"
                )
            )
        )
        with self.assertRaisesRegex(TypeError, "helper"):
            compat.setup_store(store, _ARGS, {"client_http_port": 0})
        self.assertEqual(store.setup.call_count, 1)

    def test_unparseable_binding_error_is_not_treated_as_unsupported_keywords(self):
        store = SimpleNamespace(
            setup=Mock(
                side_effect=TypeError(
                    "setup(): incompatible function arguments. Supported types: unknown\nInvoked with: Store; kwargs: client_http_port=0"
                )
            )
        )
        with self.assertRaises(TypeError):
            compat.setup_store(store, _ARGS, {"client_http_port": 0})
        self.assertEqual(store.setup.call_count, 1)

    def test_unsupported_storage_options_fail_before_setup(self):
        for name, value in (
            ("tenant_id", "tenant-a"),
            ("enable_ssd_offload", True),
            ("ssd_offload_path", "/dfs"),
        ):
            with self.subTest(option=name):
                store = SimpleNamespace(setup=Mock())
                store.get_capabilities = lambda: {"setup_parameters": []}
                with self.assertRaisesRegex(RuntimeError, name):
                    compat.setup_store(store, _ARGS, {name: value})
                store.setup.assert_not_called()

    def test_pybind_error_does_not_confuse_invoked_keywords_with_supported_ones(self):
        calls = []

        def setup(*args, **kwargs):
            calls.append(kwargs)
            if "enable_client_http_server" in kwargs:
                raise TypeError(
                    "setup(): incompatible function arguments. The following argument types are supported:\n"
                    "1. (self: Store, local_hostname: str, tenant_id: str = 'default') -> int\n"
                    "Invoked with: Store; kwargs: tenant_id='tenant-a', enable_client_http_server=True"
                )
            return 0

        self.assertEqual(
            compat.setup_store(
                SimpleNamespace(setup=setup),
                (),
                {"tenant_id": "tenant-a", "enable_client_http_server": True},
            ),
            0,
        )
        self.assertEqual(
            calls,
            [
                {"tenant_id": "tenant-a", "enable_client_http_server": True},
                {"tenant_id": "tenant-a"},
            ],
        )

    def test_python_unexpected_keyword_retries_only_diagnostics(self):
        calls = []

        def setup(*args, **kwargs):
            calls.append(kwargs)
            if "client_http_port" in kwargs:
                raise TypeError(
                    "setup() got an unexpected keyword argument 'client_http_port'"
                )
            return 0

        self.assertEqual(
            compat.setup_store(
                SimpleNamespace(setup=setup), (), {"client_http_port": 0}
            ),
            0,
        )
        self.assertEqual(calls, [{"client_http_port": 0}, {}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
