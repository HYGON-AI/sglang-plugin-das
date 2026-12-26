from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache.mooncake_prefetch import WaitingQueuePrefetch


class PrefetchBatchTest(unittest.TestCase):
    def make_queue(self, *, enabled=True, batch_api=True):
        store = SimpleNamespace(
            batch_get_session_start_with_sources=lambda keys: ([0] * len(keys), ["dfs"] * len(keys)),
            batch_get_session_prefetch=Mock(side_effect=lambda keys: [0] * len(keys)),
            batch_get_session_end=Mock(),
        )
        if batch_api:
            store.batch_get_session_prefetch_batch = Mock(
                side_effect=lambda groups: [[0] * len(keys) for keys in groups]
            )
        with patch.dict("os.environ", {
            "SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING": str(int(enabled))
        }):
            queue = WaitingQueuePrefetch(SimpleNamespace(store=store), 8, 1)
        self.addCleanup(queue.close)
        return queue, store

    def test_queued_requests_share_one_native_batch_with_independent_results(self):
        queue, store = self.make_queue()
        store.batch_get_session_prefetch_batch.side_effect = None
        store.batch_get_session_prefetch_batch.return_value = [[0], [-1]]
        with patch.object(queue.executor, "submit"):
            self.assertTrue(queue.submit("a", ["a"]))
            self.assertTrue(queue.submit("b", ["b"]))
            queue._batch_worker()
        store.batch_get_session_prefetch_batch.assert_called_once_with([["a"], ["b"]])
        self.assertEqual(queue.jobs["a"].future.result().keys, ("a",))
        self.assertEqual(queue.jobs["b"].future.result().status, "failed")
        self.assertEqual(queue.refs, {"a": 1})

    def test_disabled_or_missing_batch_api_uses_the_single_request_worker(self):
        for enabled, batch_api in ((False, True), (True, False)):
            with self.subTest(enabled=enabled, batch_api=batch_api):
                queue, store = self.make_queue(enabled=enabled, batch_api=batch_api)
                with patch.object(queue, "_batch_worker") as batched:
                    self.assertTrue(queue.submit("a", ["a"]))
                    self.assertEqual(queue.jobs["a"].future.result(timeout=2).keys, ("a",))
                batched.assert_not_called()
                store.batch_get_session_prefetch.assert_called_once_with(["a"])
                self.assertEqual(queue.lease_sources, {})

    def test_cancelled_prepared_request_is_omitted_from_native_batch(self):
        queue, store = self.make_queue()
        acquire = queue.acquire

        def prepare(keys, **kwargs):
            if keys == ["b"]:
                queue.release_request("a")
            return acquire(keys, **kwargs)

        with patch.object(queue.executor, "submit"), patch.object(queue, "acquire", side_effect=prepare):
            queue.submit("a", ["a"])
            cancelled = queue.jobs["a"].future
            queue.submit("b", ["b"])
            queue._batch_worker()
        store.batch_get_session_prefetch_batch.assert_called_once_with([["b"]])
        store.batch_get_session_end.assert_called_once_with(["a"])
        self.assertEqual(cancelled.result().status, "cancelled")
        self.assertEqual(queue.refs, {"b": 1})
