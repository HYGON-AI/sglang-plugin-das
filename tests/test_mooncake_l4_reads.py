import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache.mooncake_prefetch import WaitingQueuePrefetch
from hcu_sglang.mem_cache.mooncake_reads import (
    _execute_layouts,
    around_init,
    around_cancel_queued_load,
    around_init,
    around_load,
    around_load_layer_wise,
)


class Store:
    def __init__(self):
        self.events = []

    def batch_get_session_start(self, keys):
        self.events.append(("start", tuple(keys)))
        return [0] * len(keys)

    def batch_get_session_start_with_sources(self, keys):
        return self.batch_get_session_start(keys), ["dfs"] * len(keys)

    def batch_get_session_prefetch(self, keys):
        self.events.append(("prefetch", tuple(keys)))
        return [0] * len(keys)

    def batch_get_session_refresh(self, keys):
        self.events.append(("refresh", tuple(keys)))
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        self.events.append(("end", tuple(keys)))

    def batch_get_into_multi_buffer_ranges(self, keys, pointers, sizes, offsets):
        self.events.append(("read", tuple(keys), pointers, offsets))
        return [sum(parts) for parts in sizes]


class MooncakeNativeReadsTest(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.storage = SimpleNamespace(
            store=self.store,
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, 1),
            _tag_keys=list,
        )
        pool = SimpleNamespace(
            prepare_locations=list,
            get_prepared_layer_range_meta=lambda locations, layer: (
                [[100 + layer * 4] for _ in locations],
                [[4] for _ in locations],
                [[layer * 4] for _ in locations],
            ),
        )
        self.linker = SimpleNamespace(
            storage=self.storage,
            pools={"kv": pool},
            num_layers=2,
            layer_done_counter=SimpleNamespace(
                complete=lambda batch, layer: self.store.events.append(("ready", batch, layer))
            ),
        )
        self.transfers = [[SimpleNamespace(name="kv", keys=["p"], host_indices=[0])]]

    def test_aggregate_reads_publish_all_layers_before_ending_session(self):
        self.linker._hcu_mooncake_read_options = (True, False)
        self.store.batch_get_into_layouts = Mock()
        around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.store.batch_get_into_layouts.assert_not_called()
        self.assertEqual(self.store.events, [
            ("start", ("p",)), ("read", ("p",), [[100, 104]], [[0, 4]]),
            ("ready", 8, 0), ("ready", 8, 1), ("end", ("p",)),
        ])

    def test_page_wise_layout_batches_split_objects_across_layers(self):
        pool = self.linker.pools["kv"]
        pool.packed = False
        pool.buffer_meta = [[], []]
        pool.get_layer_range_components = lambda layer: [
            (100 + layer * 4, 8, 4, layer * 4),
            (200 + layer * 8, 16, 8, layer * 8),
        ]
        self.storage._get_hybrid_page_component_keys = lambda keys, transfer: (
            [f"{key}-{part}" for key in keys for part in ("k", "v")], 2
        )
        self.linker._hcu_mooncake_read_options = (True, True)
        self.store.batch_get_into_layouts = Mock(return_value=[[8], [16]])
        with patch.dict("sys.modules", {"mooncake.store": SimpleNamespace(
            ReadComponent=SimpleNamespace, ReadKeyMapping=SimpleNamespace(PER_ROW="row"),
            ReadLayout=SimpleNamespace,
        )}):
            around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.store.batch_get_into_layouts.assert_called_once()
        layouts, = self.store.batch_get_into_layouts.call_args.args
        self.assertEqual([layout.keys for layout in layouts], [["p-k"], ["p-v"]])
        self.assertEqual([[c.source_offset for c in layout.components] for layout in layouts],
                         [[0, 4], [0, 8]])

    def test_layout_timeout_is_reported_once_per_native_batch(self):
        linker = SimpleNamespace(storage=SimpleNamespace(
            store=Mock(), _hcu_dfs_health=Mock()
        ))
        backend = linker.storage.store
        health = linker.storage._hcu_dfs_health
        for status, observed in (([[-1607], [-1607]], True), ([[-1608], [-1608]], False)):
            with self.subTest(status=status):
                health.reset_mock()
                backend.batch_get_into_layouts.return_value = status
                with self.assertRaises(RuntimeError):
                    _execute_layouts(linker, [object(), object()], [[4], [4]])
                if observed:
                    health.report_operation_timeout.assert_called_once_with("read", -1607)
                else:
                    health.report_operation_timeout.assert_not_called()

    def test_invalid_layout_results_fail_cleanly(self):
        linker = SimpleNamespace(storage=SimpleNamespace(store=Mock()))
        for status in (None, [4], [[4], [4]], [[3]]):
            with self.subTest(status=status):
                linker.storage.store.batch_get_into_layouts.return_value = status
                with self.assertRaisesRegex(RuntimeError, "layout get returned"):
                    _execute_layouts(linker, [object()], [[4]])

    def test_retired_page_threshold_does_not_reject_zero(self):
        args = SimpleNamespace(mooncake_page_wise_load_threshold=0)
        linker = SimpleNamespace(storage=SimpleNamespace(store=Mock()))
        original = Mock()
        with (
            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
            patch("hcu_sglang.mem_cache.mooncake_reads.supports_feature", return_value=False),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
        ):
            around_init(original, linker, args, object())
        self.assertEqual(original.call_args.args[1].mooncake_page_wise_load_threshold, 1)
        self.assertEqual(args.mooncake_page_wise_load_threshold, 0)

    def test_partial_start_is_ended_and_publishes_no_layer(self):
        self.linker._hcu_mooncake_read_options = (False, False)
        self.transfers[0][0].keys.append("missing")
        self.transfers[0][0].host_indices.append(1)
        self.store.batch_get_session_start = lambda keys: self.store.events.append(
            ("start", tuple(keys))
        ) or [0 if key == "p" else -1 for key in keys]
        with self.assertRaisesRegex(RuntimeError, "session start failed"):
            around_load_layer_wise(None, self.linker, 0, self.transfers)
        self.assertEqual(self.store.events, [
            ("start", ("p", "missing")), ("start", ("missing",)), ("end", ("p",)),
        ])

    def test_only_failed_sessions_are_retried(self):
        self.linker._hcu_mooncake_read_options = (False, False)
        self.transfers[0][0].keys.append("q")
        self.transfers[0][0].host_indices.append(1)
        start = self.store.batch_get_session_start = Mock(side_effect=[[0, -1], [0]])
        end = self.store.batch_get_session_end = Mock()
        around_load_layer_wise(None, self.linker, 0, self.transfers)
        self.assertEqual([entry.args for entry in start.call_args_list], [(["p", "q"],), (["q"],)])
        end.assert_called_once_with(["p", "q"])

    def test_source_inspection_failure_keeps_page_wise_loading(self):
        self.linker._hcu_mooncake_read_options = (True, False)
        self.store.all_get_sessions_memory = Mock(side_effect=RuntimeError("inspection failed"))
        with self.assertLogs("hcu_sglang.mem_cache.mooncake_reads", level="WARNING"):
            around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.store.all_get_sessions_memory.assert_called_once_with(["p"])
        self.assertEqual([event for event in self.store.events if event[0] == "read"],
                         [("read", ("p",), [[100, 104]], [[0, 4]])])

    def test_all_memory_sessions_keep_layer_wise_loading(self):
        self.linker._hcu_mooncake_read_options = (True, False)
        self.store.all_get_sessions_memory = Mock(return_value=True)
        around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.assertEqual([event for event in self.store.events if event[0] == "read"], [
            ("read", ("p",), [[100]], [[0]]),
            ("read", ("p",), [[104]], [[4]]),
        ])

    def test_load_metrics_use_admission_time_and_logical_pages_per_request(self):
        linker = self.linker
        linker._hcu_mooncake_read_options = (False, False)
        linker._hcu_load_started = {}
        linker.pending_loads = {}
        linker.page_size = 16
        log = linker.storage_metrics_collector = Mock()
        self.store.record_prefetched_tokens = Mock()
        first = self.transfers[0]
        second = [SimpleNamespace(name="kv", keys=["q", "r"], host_indices=[1, 2])]

        def queue(linker, rid, transfers):
            linker.pending_loads[rid] = transfers
            return True

        clock = "hcu_sglang.mem_cache.mooncake_reads.time.perf_counter"
        with patch(clock, side_effect=[10.0, 11.0, 15.0, 16.0]):
            around_load(queue, linker, "first", first)
            around_load(queue, linker, "second", second)
            around_load_layer_wise(None, linker, 8, [("first", first), ("second", second)])
            around_load_layer_wise(None, linker, 8, [first, second])
        self.assertEqual(
            [call.args for call in log.log_l4_prefetch.call_args_list],
            [("mooncake", 16, 5.0, True), ("mooncake", 32, 4.0, True)],
        )
        self.store.record_prefetched_tokens.assert_called_once_with(48)

    def test_release_of_dispatched_load_preserves_completion_metrics(self):
        for success in (True, False):
            with self.subTest(success=success):
                linker = self.linker
                linker._hcu_mooncake_read_options = (False, False)
                linker._hcu_load_started = {}
                linker.pending_loads = {}
                linker.page_size = 16
                linker.storage_metrics_collector = Mock()
                self.store.record_prefetched_tokens = Mock()
                transfers = self.transfers[0]

                def queue(linker, rid, transfers):
                    linker.pending_loads[rid] = transfers
                    return True

                def cancel(linker, rid):
                    return linker.pending_loads.pop(rid, None) is not None

                clock = "hcu_sglang.mem_cache.mooncake_reads.time.perf_counter"
                with patch(clock, side_effect=[10.0, 11.0, 15.0]):
                    around_load(queue, linker, "queued", list(transfers))
                    queued = linker.pending_loads["queued"]
                    self.assertTrue(around_cancel_queued_load(cancel, linker, "queued"))
                    self.assertNotIn(id(queued), linker._hcu_load_started)
                    around_load(queue, linker, "dispatched", transfers)
                    linker.pending_loads.clear()
                    self.assertFalse(around_cancel_queued_load(cancel, linker, "dispatched"))
                    self.assertIn(id(transfers), linker._hcu_load_started)
                    if success:
                        around_load_layer_wise(None, linker, 8, [transfers])
                        self.store.record_prefetched_tokens.assert_called_once_with(16)
                    else:
                        with patch.object(self.store, "batch_get_into_multi_buffer_ranges", return_value=[-1]):
                            with self.assertRaisesRegex(RuntimeError, "range get returned"):
                                around_load_layer_wise(None, linker, 8, [transfers])
                        self.store.record_prefetched_tokens.assert_not_called()
                linker.storage_metrics_collector.log_l4_prefetch.assert_called_once_with(
                    "mooncake", 16, 4.0, success,
                )
                self.assertEqual(linker._hcu_load_started, {})

    def test_session_reads_select_native_layout_when_available(self):
        pool = self.linker.pools["kv"]
        pool.packed = True
        pool.get_layer_range_components = lambda layer: [(100 + layer * 4, 8, 4, layer * 4)]

        def read_layouts(layouts):
            layout, = layouts
            component, = layout.components
            self.store.events.append(
                ("layout", layout.keys, layout.rows, layout.key_mapping, component.source_offset)
            )
            return [[component.byte_count]]

        self.store.batch_get_into_layouts = read_layouts
        native = SimpleNamespace(
            ReadComponent=SimpleNamespace,
            ReadKeyMapping=SimpleNamespace(PER_ROW="packed"),
            ReadLayout=SimpleNamespace,
        )
        with (
            patch.dict("sys.modules", {"mooncake.store": native}),
            patch.dict("os.environ", {
                "SGLANG_MOONCAKE_READ_PLAN": "1",
                "SGLANG_MOONCAKE_READ_PLAN_REUSE_RANGES": "1",
            }),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
        ):
            around_init(Mock(), self.linker, SimpleNamespace(), SimpleNamespace())
            around_load_layer_wise(None, self.linker, 8, self.transfers)

        self.assertEqual(self.linker._hcu_mooncake_read_options, (False, True))
        self.assertEqual(self.store.events, [
            ("start", ("p",)), ("layout", ["p"], [0], "packed", 0), ("ready", 8, 0),
            ("layout", ["p"], [0], "packed", 4), ("ready", 8, 1), ("end", ("p",)),
        ])

    def test_legacy_package_without_layout_exports_uses_layer_ranges(self):
        self.store.batch_get_into_layouts = Mock()
        with (
            patch.dict("sys.modules", {"mooncake.store": SimpleNamespace()}),
            patch.dict("os.environ", {
                "SGLANG_MOONCAKE_READ_PLAN": "1",
                "SGLANG_MOONCAKE_READ_PLAN_REUSE_RANGES": "1",
            }),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
        ):
            around_init(Mock(), self.linker, SimpleNamespace(), SimpleNamespace())
            around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.assertEqual(self.linker._hcu_mooncake_read_options, (False, False))
        self.store.batch_get_into_layouts.assert_not_called()
        self.assertEqual(self.store.events, [
            ("start", ("p",)), ("read", ("p",), [[100]], [[0]]), ("ready", 8, 0),
            ("read", ("p",), [[104]], [[4]]), ("ready", 8, 1), ("end", ("p",)),
        ])

    def test_prefetch_session_shared_with_formal_load_until_both_release(self):
        queue = WaitingQueuePrefetch(self.storage, 8, 2)
        self.addCleanup(queue.close)
        self.assertTrue(queue.submit("r", ["p"]))
        self.assertEqual(queue.jobs["r"].future.result(timeout=2).keys, ("p",))
        self.linker._hcu_mooncake_read_options = (False, False)
        self.linker._hcu_waiting_queue = queue
        self.assertTrue(queue.prepare_load("r", ["p"]))
        around_load_layer_wise(None, self.linker, 0, self.transfers)
        self.assertEqual([e[0] for e in self.store.events], [
            "start", "prefetch", "refresh", "read", "ready", "read", "ready",
        ])
        queue.release_request("r")
        self.assertEqual(self.store.events[-1], ("end", ("p",)))

    def test_read_worker_requires_admission_session(self):
        queue = WaitingQueuePrefetch(self.storage, 8, 2)
        self.addCleanup(queue.close)
        self.linker._hcu_mooncake_read_options = (False, False)
        self.linker._hcu_waiting_queue = queue
        with self.assertRaisesRegex(RuntimeError, "without prepared sessions"):
            around_load_layer_wise(None, self.linker, 0, self.transfers)
        self.assertEqual(self.store.events, [])

    def test_young_private_prefetch_can_skip_refresh_but_shared_key_cannot(self):
        with patch.dict("os.environ", {
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S": "3",
            "SGLANG_MOONCAKE_LEASE_TTL_S": "10",
        }):
            queue = WaitingQueuePrefetch(self.storage, 8, 1)
        self.addCleanup(queue.close)
        self.assertTrue(queue.submit("r", ["p"]))
        queue.jobs["r"].future.result(timeout=2)
        self.assertTrue(queue.prepare_load("r", ["p"]))
        self.assertEqual(self.store.events, [("start", ("p",)), ("prefetch", ("p",))])
        self.assertTrue(queue.prepare_load("another", ["p", "new"]))
        self.assertEqual(self.store.events[-2:], [("refresh", ("p",)), ("start", ("new",))])

    def test_failed_refresh_preserves_other_request_session(self):
        queue = WaitingQueuePrefetch(self.storage, 8, 1)
        self.addCleanup(queue.close)
        self.assertTrue(queue.prepare_load("first", ["p"]))
        self.store.batch_get_session_refresh = lambda keys: [-1]
        with self.assertRaisesRegex(RuntimeError, "session refresh failed"):
            queue.prepare_load("second", ["p"])
        queue.release_request("second")
        self.assertEqual(queue.refs, {"p": 1})
        queue.release_request("first")
        self.assertEqual(self.store.events, [("start", ("p",)), ("end", ("p",))])

    def test_running_prefetch_cancellation_does_not_end_session_before_io(self):
        metrics = Mock()
        queue = WaitingQueuePrefetch(self.storage, 8, 1, metrics)
        self.addCleanup(queue.close)
        begun, proceed = threading.Event(), threading.Event()

        def prefetch(keys):
            begun.set()
            if not proceed.wait(2):
                raise RuntimeError("Test did not release the I/O")
            return [0]

        self.store.batch_get_session_prefetch = prefetch
        self.assertTrue(queue.submit("r", ["p"]))
        try:
            self.assertTrue(begun.wait(2))
            queue.release_request("r")
            self.assertEqual(self.store.events, [("start", ("p",))])
        finally:
            proceed.set()
        queue.close()
        self.assertEqual(self.store.events, [("start", ("p",)), ("end", ("p",))])
        metrics.event.assert_called_once_with("submitted")
        status, duration = metrics.result.call_args.args
        self.assertEqual(status, "cancelled")
        self.assertGreater(duration, 0)

    def test_metric_exception_does_not_change_prefetch_or_session_cleanup(self):
        metrics = Mock()
        metrics.result.side_effect = RuntimeError("metrics unavailable")
        queue = WaitingQueuePrefetch(self.storage, 8, 1, metrics)
        self.addCleanup(queue.close)
        with self.assertLogs("hcu_sglang.mem_cache.mooncake_prefetch", level="WARNING"):
            self.assertTrue(queue.submit("r", ["p"]))
            self.assertEqual(queue.jobs["r"].future.result(timeout=2).keys, ("p",))
            self.assertTrue(queue.claim("r"))
            queue.close()
        self.assertEqual(self.store.events[-1], ("end", ("p",)))
        self.assertGreaterEqual(metrics.claim.call_args.args[0], 0)

    def test_ready_prefetch_discard_is_distinct_from_io_outcome(self):
        metrics = Mock()
        queue = WaitingQueuePrefetch(self.storage, 8, 1, metrics)
        self.addCleanup(queue.close)
        self.assertTrue(queue.submit("r", ["p"]))
        queue.jobs["r"].future.result(timeout=2)
        queue.release_request("r")
        queue.release_request("r")
        queue.close()
        self.assertEqual([call.args for call in metrics.event.call_args_list],
                         [("submitted",), ("discarded_ready",)])
        metrics.claim.assert_not_called()
        metrics.result.assert_called_once()
        self.assertEqual(metrics.result.call_args.args[0], "dfs_prefetched")
        self.assertEqual(self.store.events[-1], ("end", ("p",)))

    def test_memory_hit_needs_no_dfs_prefetch_and_cannot_be_claimed(self):
        self.store.batch_get_session_start_with_sources = lambda keys: (
            self.store.batch_get_session_start(keys), ["memory"] * len(keys)
        )
        metrics = Mock()
        queue = WaitingQueuePrefetch(self.storage, 8, 1, metrics)
        self.addCleanup(queue.close)
        self.assertTrue(queue.submit("r", ["p"]))
        queue.jobs["r"].future.result(timeout=2)
        self.assertFalse(queue.claim("r"))
        queue.close()
        metrics.result.assert_called_once()
        self.assertEqual(metrics.result.call_args.args[0], "no_prefetch_needed")
        metrics.event.assert_called_once_with("submitted")
        self.assertEqual(self.store.events, [("start", ("p",)), ("end", ("p",))])

    def test_claim_wait_does_not_block_other_prefetch_jobs(self):
        queue = WaitingQueuePrefetch(self.storage, 8, 2)
        self.addCleanup(queue.close)
        self.assertTrue(queue.submit("r", ["p"]))
        queue.jobs["r"].future.result(timeout=2)

        waiting = threading.Event()
        submitted = threading.Event()
        results = {}
        held_lock = queue.lock

        class ContendedLock:
            def __enter__(self):
                waiting.set()
                held_lock.acquire()

            def __exit__(self, *args):
                held_lock.release()

        def claim():
            results["claim"] = queue.claim("r")

        def submit():
            results["submit"] = queue.submit("other", ["p2"])
            submitted.set()

        claimant = threading.Thread(target=claim, daemon=True)
        worker = threading.Thread(target=submit, daemon=True)
        with held_lock:
            queue.lock = ContendedLock()
            claimant.start()
            claim_waited = waiting.wait(2)
            worker.start()
            progressed = submitted.wait(2)
        claimant.join(2)
        worker.join(2)
        self.assertTrue(claim_waited)
        self.assertTrue(progressed)
        self.assertEqual(results, {"claim": True, "submit": True})


if __name__ == "__main__":
    unittest.main()
