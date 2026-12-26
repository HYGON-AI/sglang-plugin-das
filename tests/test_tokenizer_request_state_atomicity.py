import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("sglang"), "SGLang runtime required")
class TestTokenizerRequestStateAtomicity(unittest.TestCase):
    def setUp(self):
        from sglang.srt.managers import tokenizer_manager

        self.native = tokenizer_manager
        self.live = object()
        manager = SimpleNamespace(enable_trace=True, disaggregation_mode="null")
        manager.rid_to_state = {"live": self.live}
        self.manager = manager

    def initialize(self, rids):
        class Request:
            is_single = False
            received_time = 123.0
            external_trace_header = {"traceparent": "trace-id"}
            bootstrap_room = [10, 11]
            rid = rids

            def __getitem__(self, index):
                return SimpleNamespace(rid=self.rid[index])

        self.native.TokenizerManager._init_req_state(self.manager, Request())

    def test_late_live_collision_and_within_batch_collision_leave_no_partial_state(self):
        for rids in (["new", "live"], ["new", "new"]):
            with self.subTest(rids=rids):
                original = self.manager.rid_to_state
                with patch.object(self.native.APIServerReqTimeStats, "init_trace_ctx") as trace:
                    with self.assertRaisesRegex(ValueError, "Duplicate request ID"):
                        self.initialize(rids)
                    trace.assert_not_called()
                self.assertIs(self.manager.rid_to_state, original)
                self.assertEqual(self.manager.rid_to_state, {"live": self.live})

    def test_failed_trace_initialization_does_not_publish_any_states(self):
        with patch.object(
            self.native.APIServerReqTimeStats,
            "init_trace_ctx",
            side_effect=[None, RuntimeError("trace initialization failed")],
        ):
            with self.assertRaisesRegex(RuntimeError, "trace initialization failed"):
                self.initialize(["first", "second"])
        self.assertEqual(self.manager.rid_to_state, {"live": self.live})
