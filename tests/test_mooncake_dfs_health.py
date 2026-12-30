import os
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hcu_sglang.mem_cache.mooncake_dfs_integration import (
    around_warmup,
    before_cache_check,
    resolve_ssd_offload_path,
)
from hcu_sglang.mem_cache.mooncake_dfs_health import (
    AVAILABLE,
    UNAVAILABLE,
    MooncakeDfsHealthManager,
    inject_dfs_health_config,
    resolve_dfs_health_config,
)


class _FakeStore:
    def __init__(self, read_probes, write_probes):
        self.read_probes = iter(read_probes)
        self.write_probes = iter(write_probes)
        self.policies = []

    def probe_dfs_read(self):
        return next(self.read_probes)

    def probe_dfs_write(self):
        return next(self.write_probes)

    def set_dfs_access_policy(self, allow_read, allow_write):
        self.policies.append((allow_read, allow_write))
        return 0


class MooncakeDfsHealthManagerTest(unittest.TestCase):
    def test_dfs_only_warmup_restores_deny_when_io_fails(self):
        native = _FakeStore([0], [0])
        manager = MooncakeDfsHealthManager(
            native, {"success_threshold": 1}, defer_policy_application=True,
        )
        with self.assertRaisesRegex(RuntimeError, "warmup failed"):
            with manager.dfs_only_warmup_policy(1):
                self.assertEqual(native.policies, [(False, False), (True, True)])
                raise RuntimeError("warmup failed")
        self.assertEqual(native.policies[-1], (False, False))
        manager.close()

    def test_dfs_only_warmup_uses_final_probe_result_after_retry_deadline(self):
        for read_code in (0, -1):
            with self.subTest(read_code=read_code):
                native = _FakeStore([read_code], [0])
                manager = MooncakeDfsHealthManager(
                    native, {"success_threshold": 1}, defer_policy_application=True,
                )
                self.addCleanup(manager.close)
                now = 0.0
                probe_once = manager.probe_once

                def finish_probe_after_deadline():
                    nonlocal now
                    snapshot = probe_once()
                    now = 2.0
                    return snapshot

                clock = SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None)
                with (
                    patch("hcu_sglang.mem_cache.mooncake_dfs_health.time", clock),
                    patch.object(manager, "probe_once", side_effect=finish_probe_after_deadline) as probe,
                ):
                    if read_code == 0:
                        with manager.dfs_only_warmup_policy(1.0):
                            self.assertEqual(native.policies, [(False, False), (True, True)])
                    else:
                        with self.assertRaisesRegex(RuntimeError, "requires healthy DFS reads and writes"):
                            with manager.dfs_only_warmup_policy(1.0):
                                self.fail("warmup ran with unhealthy DFS")
                    probe.assert_called_once_with()
                self.assertEqual(native.policies[-1], (False, False))

    def test_warmup_resolves_health_settings_for_both_store_entry_points(self):
        from unittest.mock import Mock

        args = SimpleNamespace(_hcu_mooncake_dfs_health_failure_threshold=4)
        modules = {
            "torch": SimpleNamespace(distributed=SimpleNamespace(is_initialized=lambda: False)),
            "sglang.srt.runtime_context": SimpleNamespace(get_server_args=lambda: args),
        }
        env = {
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "distributed_storage_backend",
            "SGLANG_MOONCAKE_DFS_HEALTH_FAILURE_THRESHOLD": "8",
            "SGLANG_MOONCAKE_DFS_HEALTH_PROBE_INTERVAL_S": "7",
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, env, clear=True),
            patch("hcu_sglang.mem_cache.mooncake_dfs_integration.MooncakeDfsHealthManager") as manager,
        ):
            for extra, threshold in (
                (None, 4),
                ({"_mooncake_dfs_health_config": {"failure_threshold": 6}}, 6),
            ):
                with self.subTest(extra=extra):
                    native = _FakeStore([], [])
                    store = SimpleNamespace(
                        store=native, _hcu_storage_config=SimpleNamespace(extra_config=extra)
                    )
                    warmup = Mock()
                    self.assertIs(around_warmup(warmup, store), warmup.return_value)
                    manager.assert_called_with(
                        native,
                        {
                            "probe_interval_s": 7,
                            "failure_threshold": threshold,
                            "success_threshold": 2,
                            "probe_timeout_s": 25,
                        },
                        defer_policy_application=False,
                    )
                    warmup.assert_called_once_with(store)

    def test_cache_hook_applies_attention_and_pipeline_policy_minimum(self):
        native = _FakeStore([], [])
        manager = MooncakeDfsHealthManager(native, defer_policy_application=True)
        self.addCleanup(manager.close)
        store = SimpleNamespace(_hcu_dfs_health=manager)
        group = object()
        minimum = object()
        from unittest.mock import Mock

        manager.local_policy = Mock(return_value=(True, True))

        class Tensor:
            def __init__(self, values, **kwargs):
                self.values = list(values)

            def tolist(self):
                return self.values

        def reduce_attention(tensor, op):
            self.assertIs(op, minimum)
            if tensor.tolist() == [1, -1]:
                return
            self.assertEqual(tensor.tolist(), [True, True])
            tensor.values[0] = False

        def reduce_pipeline(tensor, *, op, group):
            self.assertIs(op, minimum)
            self.assertIs(group, cache.pp_group)
            if tensor.tolist() == [1, -1]:
                return
            self.assertEqual(tensor.tolist(), [False, True])
            tensor.values[1] = False

        torch = SimpleNamespace(
            int=int,
            tensor=Tensor,
            distributed=SimpleNamespace(
                ReduceOp=SimpleNamespace(MIN=minimum),
                get_world_size=lambda group: 2,
                all_reduce=reduce_pipeline,
            ),
        )
        for linker in (None, SimpleNamespace(cache_linker=SimpleNamespace(storage=store))):
            cache = SimpleNamespace(
                linker=linker,
                cache_controller=SimpleNamespace(storage_backend=store),
                pp_group=group,
                _all_reduce_attn_groups=reduce_attention,
            )
            manager.apply_effective_policy(True, True)
            self.assert_confirmed_policy(manager, (True, True))
            with patch.dict(sys.modules, {"torch": torch}):
                before_cache_check(cache)
            self.assert_confirmed_policy(manager, (False, False))
            self.assertEqual(native.policies[-1], (False, False))

    def test_completed_probe_is_checked_against_its_own_deadline(self):
        from hcu_sglang.mem_cache.mooncake_dfs_health import _NativeProbeCall

        store = _FakeStore([], [])
        manager = MooncakeDfsHealthManager(store, {"probe_timeout_s": 1})
        for finished_at, expected in ((10.5, 0), (11.1, -1)):
            with self.subTest(finished_at=finished_at):
                call = _NativeProbeCall(
                    "write", threading.Event(), 10.0, result=0, finished_at=finished_at
                )
                call.done.set()
                manager._probe_calls["write"] = call
                self.assertEqual(manager._collect_native_probe(call), expected)
                self.assertIsNone(manager._probe_calls["write"])

    def test_distributed_storage_keeps_mount_path_without_eager_mkdir(self):
        config = SimpleNamespace(dp_rank=1, tp_rank=2, pp_rank=3, attn_cp_rank=4)
        descriptor = "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"
        with (
            patch.dict(os.environ, {descriptor: "distributed_storage_backend"}),
            patch("hcu_sglang.mem_cache.mooncake_dfs_integration.os.makedirs",
                  side_effect=PermissionError) as mkdir,
        ):
            self.assertEqual(resolve_ssd_offload_path("/unavailable", config), "/unavailable")
            mkdir.assert_not_called()
        with (
            patch.dict(os.environ, {descriptor: "bucket_storage_backend"}),
            patch("hcu_sglang.mem_cache.mooncake_dfs_integration.os.makedirs") as mkdir,
        ):
            local_path = os.path.join("/offload", "rank_1_2_3_4")
            self.assertEqual(resolve_ssd_offload_path("/offload", config), local_path)
            mkdir.assert_called_once_with(local_path, exist_ok=True)

    def test_resolver_uses_cli_then_environment_then_defaults(self):
        env = {
            "SGLANG_MOONCAKE_DFS_HEALTH_PROBE_INTERVAL_S": "4",
            "SGLANG_MOONCAKE_DFS_HEALTH_FAILURE_THRESHOLD": "5",
            "SGLANG_MOONCAKE_DFS_HEALTH_SUCCESS_THRESHOLD": "6",
            "SGLANG_MOONCAKE_DFS_HEALTH_PROBE_TIMEOUT_S": "7",
        }
        server_args = type(
            "ServerArgs",
            (),
            {
                "mooncake_dfs_health_probe_interval_s": 8,
                "mooncake_dfs_health_failure_threshold": None,
                "mooncake_dfs_health_success_threshold": None,
                "mooncake_dfs_health_probe_timeout_s": None,
            },
        )()
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                resolve_dfs_health_config(server_args=server_args),
                {
                    "probe_interval_s": 8,
                    "failure_threshold": 5,
                    "success_threshold": 6,
                    "probe_timeout_s": 7,
                },
            )

    def test_resolver_uses_defaults_when_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                resolve_dfs_health_config(),
                {
                    "probe_interval_s": 5,
                    "failure_threshold": 2,
                    "success_threshold": 2,
                    "probe_timeout_s": 25,
                },
            )

    def test_resolver_rejects_non_positive_value(self):
        with patch.dict(
            os.environ,
            {"SGLANG_MOONCAKE_DFS_HEALTH_PROBE_TIMEOUT_S": "0"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "probe_timeout_s must be positive"):
                resolve_dfs_health_config()

    def test_injector_preserves_extra_config_and_uses_cli_values(self):
        server_args = type(
            "ServerArgs",
            (),
            {
                "mooncake_dfs_health_probe_interval_s": 11,
                "mooncake_dfs_health_failure_threshold": 3,
                "mooncake_dfs_health_success_threshold": 4,
                "mooncake_dfs_health_probe_timeout_s": 9,
            },
        )()
        original = {"master_server_address": "127.0.0.1:50051"}

        resolved = inject_dfs_health_config(original, server_args=server_args)

        self.assertEqual(original, {"master_server_address": "127.0.0.1:50051"})
        self.assertEqual(resolved["master_server_address"], "127.0.0.1:50051")
        self.assertEqual(
            resolved["_mooncake_dfs_health_config"],
            {
                "probe_interval_s": 11,
                "failure_threshold": 3,
                "success_threshold": 4,
                "probe_timeout_s": 9,
            },
        )

    def test_injector_keeps_explicit_health_values_over_cli(self):
        server_args = type(
            "ServerArgs",
            (),
            {
                "mooncake_dfs_health_probe_interval_s": 11,
                "mooncake_dfs_health_failure_threshold": 3,
                "mooncake_dfs_health_success_threshold": 4,
                "mooncake_dfs_health_probe_timeout_s": 9,
            },
        )()
        resolved = inject_dfs_health_config(
            {"_mooncake_dfs_health_config": {"probe_interval_s": 17}},
            server_args=server_args,
        )

        health_config = resolved["_mooncake_dfs_health_config"]
        self.assertEqual(health_config["probe_interval_s"], 17)
        self.assertEqual(health_config["failure_threshold"], 3)

    def _manager(self, read_probes, write_probes):
        env = {
            "SGLANG_MOONCAKE_DFS_HEALTH_FAILURE_THRESHOLD": "2",
            "SGLANG_MOONCAKE_DFS_HEALTH_SUCCESS_THRESHOLD": "2",
            "SGLANG_MOONCAKE_DFS_HEALTH_PROBE_INTERVAL_S": "10",
        }
        patcher = patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        store = _FakeStore(read_probes, write_probes)
        manager = MooncakeDfsHealthManager(store)
        self.addCleanup(manager.close)
        return store, manager

    def assert_confirmed_policy(self, manager, expected):
        with manager._policy_condition:
            self.assertTrue(manager._policy_condition.wait_for(
                lambda: manager._effective_policy == expected and not manager._policy_dirty,
                timeout=2,
            ))

    def test_write_degradation_disables_effective_dfs_reads(self):
        store, manager = self._manager(
            [0, 0, 0, 0],
            [0, 0, -1, -1],
        )
        manager.probe_once()
        manager.probe_once()
        self.assertEqual(store.policies[-1], (True, True))

        manager.probe_once()
        snapshot = manager.probe_once()
        self.assertEqual(snapshot.read_state, AVAILABLE)
        self.assertEqual(snapshot.write_state, UNAVAILABLE)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(store.policies[-1], (False, False))

    def test_real_io_timeout_updates_state_and_dependent_policy_immediately(self):
        store, manager = self._manager([0, 0], [0, 0])
        manager.probe_once()
        manager.probe_once()
        self.assertEqual(store.policies[-1], (True, True))

        manager.report_operation_timeout("read", -1607)
        snapshot = manager.snapshot()
        self.assertEqual(snapshot.read_state, UNAVAILABLE)
        self.assertEqual(snapshot.write_state, AVAILABLE)
        self.assertEqual(snapshot.read_error, -1607)
        self.assert_confirmed_policy(manager, (False, True))

        manager.report_operation_timeout("write", -1606)
        snapshot = manager.snapshot()
        self.assertEqual(snapshot.write_state, UNAVAILABLE)
        self.assertEqual(snapshot.write_error, -1606)
        self.assert_confirmed_policy(manager, (False, False))

    def test_real_io_timeout_never_reopens_consensus_disabled_capability(self):
        store, manager = self._manager([0, 0], [0, 0])
        manager.probe_once()
        manager.probe_once()
        manager.apply_effective_policy(True, False)

        manager.report_operation_timeout("read", -1607)
        self.assertEqual(store.policies[-1], (False, False))

    def test_real_write_timeout_disables_dfs_reads_and_writes(self):
        store, manager = self._manager([0, 0], [0, 0])
        manager.probe_once()
        manager.probe_once()
        self.assertEqual(store.policies[-1], (True, True))

        manager.report_operation_timeout("write", -1606)

        snapshot = manager.snapshot()
        self.assertEqual(snapshot.read_state, AVAILABLE)
        self.assertEqual(snapshot.write_state, UNAVAILABLE)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assert_confirmed_policy(manager, (False, False))

    def test_read_and_write_recover_independently(self):
        store, manager = self._manager(
            [-1, -1, 0, 0, 0, 0],
            [-1, -1, -1, -1, 0, 0],
        )
        manager.probe_once()
        manager.probe_once()
        self.assertEqual(store.policies[-1], (False, False))

        manager.probe_once()
        snapshot = manager.probe_once()
        self.assertEqual(snapshot.read_state, AVAILABLE)
        self.assertEqual(snapshot.write_state, UNAVAILABLE)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(store.policies[-1], (False, False))

        manager.probe_once()
        snapshot = manager.probe_once()
        self.assertEqual(snapshot.write_state, AVAILABLE)
        self.assertEqual(store.policies[-1], (True, True))

    def test_deferred_policy_waits_for_coordinated_result(self):
        store = _FakeStore([0], [0])
        manager = MooncakeDfsHealthManager(
            store,
            {
                "probe_interval_s": 10,
                "failure_threshold": 1,
                "success_threshold": 1,
                "probe_timeout_s": 1,
            },
            defer_policy_application=True,
        )

        snapshot = manager.probe_once()
        self.assertEqual(snapshot.read_state, AVAILABLE)
        self.assertEqual(snapshot.write_state, AVAILABLE)
        self.assertEqual(manager.local_policy(), (True, True))
        self.assertEqual(store.policies, [(False, False)])

        self.addCleanup(manager.close)
        self.assertFalse(manager.apply_effective_policy(True, True))
        self.assert_confirmed_policy(manager, (True, True))
        self.assertTrue(manager.apply_effective_policy(True, True))
        self.assertEqual(store.policies, [(False, False), (True, True)])

    def test_failed_policy_application_preserves_previous_effective_policy(self):
        failed = threading.Event()

        class Store(_FakeStore):
            result = 0

            def set_dfs_access_policy(self, allow_read, allow_write):
                self.policies.append((allow_read, allow_write))
                if self.result:
                    failed.set()
                return self.result

        store = Store([0], [0])
        manager = MooncakeDfsHealthManager(
            store,
            {
                "probe_interval_s": 10,
                "failure_threshold": 1,
                "success_threshold": 1,
                "probe_timeout_s": 1,
            },
            defer_policy_application=True,
        )
        self.addCleanup(manager.close)
        manager.apply_effective_policy(False, True)
        self.assert_confirmed_policy(manager, (False, True))

        store.result = -900
        self.assertFalse(manager.apply_effective_policy(True, True))
        self.assertTrue(failed.wait(2))

        self.assertEqual(manager._effective_policy, (False, True))

    def test_stuck_read_does_not_block_or_fail_write_probe(self):
        release_read = threading.Event()

        class Store(_FakeStore):
            def __init__(self):
                super().__init__([], [0, 0])
                self.read_calls = 0

            def probe_dfs_read(self):
                self.read_calls += 1
                release_read.wait()
                return 0

        store = Store()
        self.addCleanup(release_read.set)
        manager = MooncakeDfsHealthManager(
            store,
            {
                "probe_interval_s": 10,
                "failure_threshold": 1,
                "success_threshold": 1,
                "probe_timeout_s": 1,
            },
        )

        started_at = time.monotonic()
        snapshot = manager.probe_once()

        self.assertLess(time.monotonic() - started_at, 1.5)
        self.assertEqual(snapshot.read_state, UNAVAILABLE)
        self.assertEqual(snapshot.write_state, AVAILABLE)
        self.assertEqual(store.policies[-1], (False, True))
        snapshot = manager.probe_once()
        self.assertEqual(store.read_calls, 1)
        self.assertEqual(snapshot.write_state, AVAILABLE)

    def test_stuck_write_does_not_block_or_fail_read_probe(self):
        release_write = threading.Event()

        class Store(_FakeStore):
            def __init__(self):
                super().__init__([0, 0], [])
                self.write_calls = 0

            def probe_dfs_write(self):
                self.write_calls += 1
                release_write.wait()
                return 0

        store = Store()
        self.addCleanup(release_write.set)
        manager = MooncakeDfsHealthManager(
            store,
            {
                "probe_interval_s": 10,
                "failure_threshold": 1,
                "success_threshold": 1,
                "probe_timeout_s": 1,
            },
        )

        started_at = time.monotonic()
        snapshot = manager.probe_once()

        self.assertLess(time.monotonic() - started_at, 1.5)
        self.assertEqual(snapshot.read_state, AVAILABLE)
        self.assertEqual(snapshot.write_state, UNAVAILABLE)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(store.policies[-1], (False, False))
        snapshot = manager.probe_once()
        self.assertEqual(store.write_calls, 1)
        self.assertEqual(snapshot.read_state, AVAILABLE)

    def test_late_probe_success_does_not_reset_timeout_failures(self):
        release_probes = [threading.Event(), threading.Event()]
        first_read_finished = threading.Event()
        first_write_finished = threading.Event()

        class Store(_FakeStore):
            def __init__(self):
                super().__init__([], [])
                self.read_calls = 0
                self.write_calls = 0

            def _probe(self, capability):
                if capability == "read":
                    call_index = self.read_calls
                    self.read_calls += 1
                else:
                    call_index = self.write_calls
                    self.write_calls += 1
                release_probes[call_index].wait()
                if call_index == 0:
                    if capability == "read":
                        first_read_finished.set()
                    else:
                        first_write_finished.set()
                return 0

            def probe_dfs_read(self):
                return self._probe("read")

            def probe_dfs_write(self):
                return self._probe("write")

        store = Store()
        self.addCleanup(release_probes[0].set)
        self.addCleanup(release_probes[1].set)
        manager = MooncakeDfsHealthManager(
            store,
            {
                "probe_interval_s": 10,
                "failure_threshold": 2,
                "success_threshold": 1,
                "probe_timeout_s": 1,
            },
        )

        first = manager.probe_once()
        self.assertEqual(first.read_failures, 1)
        self.assertEqual(first.write_failures, 1)

        release_probes[0].set()
        self.assertTrue(first_read_finished.wait(1))
        self.assertTrue(first_write_finished.wait(1))
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            with manager._probe_lock:
                if all(call is None for call in manager._probe_calls.values()):
                    break
            time.sleep(0.01)
        else:
            self.fail("late probe calls did not release their in-flight slots")

        second = manager.probe_once()
        self.assertEqual(store.read_calls, 2)
        self.assertEqual(store.write_calls, 2)
        self.assertEqual(second.read_state, UNAVAILABLE)
        self.assertEqual(second.write_state, UNAVAILABLE)
        self.assertEqual(second.read_failures, 2)
        self.assertEqual(second.write_failures, 2)


if __name__ == "__main__":
    unittest.main()
