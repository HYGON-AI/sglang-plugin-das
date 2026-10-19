# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
from http import HTTPStatus
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
PREFILL = ROOT / "hcu_sglang/disagg/prefill.py"
INFLIGHT_FN = "process_disagg_prefill_inflight_queue"


def load():
    text = PREFILL.read_text(encoding="utf-8")
    return text, text.splitlines(keepends=True), ast.parse(text)


def function_named(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def source_of(lines, node):
    return "".join(lines[node.lineno - 1 : node.end_lineno])


def call_attr(call):
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return getattr(func, "id", None)


def positional_text(call, index):
    return ast.unparse(call.args[index]) if len(call.args) > index else None


def calls_named(node, name):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and call_attr(n) == name]


def keyword_text(lines, call, name):
    for keyword in call.keywords:
        if keyword.arg == name:
            return ast.unparse(keyword.value)
    return None


class PDBPrefillInflightConsensusContractTests(unittest.TestCase):
    def setUp(self):
        self.text, self.lines, self.tree = load()

    def test_all_reduce_polls_is_imported_from_owned_disagg_utils(self):
        modules = [
            node.module
            for node in ast.walk(self.tree)
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "_all_reduce_polls" for alias in node.names)
        ]
        self.assertEqual(modules, ["hcu_sglang.disagg.utils"])

    def test_rank_consensus_checker_comes_from_upstream_utils(self):
        modules = [
            node.module
            for node in ast.walk(self.tree)
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "rank_consensus_checker" for alias in node.names)
        ]
        self.assertEqual(modules, ["sglang.srt.utils"])

    def test_inflight_removal_is_collective_across_tp_and_cp(self):
        fn = function_named(self.tree, INFLIGHT_FN)
        reductions = calls_named(fn, "_all_reduce_polls")
        self.assertEqual(len(reductions), 2)
        groups = sorted(positional_text(call, 1) for call in reductions)
        self.assertEqual(groups, ["self.attn_cp_cpu_group", "self.attn_tp_cpu_group"])

    def test_reductions_run_after_poll_loop_and_survive_the_empty_queue_return(self):
        fn = function_named(self.tree, INFLIGHT_FN)
        reductions = calls_named(fn, "_all_reduce_polls")
        poll_loop = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and call_attr(node.iter) == "zip"
        ]
        self.assertEqual(len(poll_loop), 1)
        loop_end = max(node.end_lineno for node in poll_loop[0].body)
        for call in reductions:
            self.assertGreater(call.lineno, loop_end)

    def test_done_reqs_are_rebuilt_from_the_reduced_flags(self):
        fn = function_named(self.tree, INFLIGHT_FN)
        assignments = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "done_reqs" for t in node.targets)
        ]
        self.assertGreaterEqual(len(assignments), 2)
        self.assertIn(
            "keep_ids",
            [
                node.id
                for node in ast.walk(fn)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            ],
        )
        self.assertIn("self.disagg_prefill_inflight_queue = undone_reqs", self.text)

    def test_completed_external_kv_requests_skip_local_cleanup(self):
        fn = function_named(self.tree, INFLIGHT_FN)
        poll_loop = next(node for node in fn.body if isinstance(node, ast.For))
        guard = poll_loop.body[0]
        self.assertIsInstance(guard, ast.If)
        self.assertEqual(ast.unparse(guard.test), "req.external_kv_cleanup_done")
        body = source_of(self.lines, guard)
        self.assertIn("done_reqs.append(req)", body)
        self.assertIn("continue", body)

    def test_requeued_requests_leave_the_queue_collectively(self):
        # The optimistic slot-yield branch requeues the request instead of
        # finishing it; the collective drop flags must include those ids or
        # the keep-rebuild silently re-adds them to the inflight queue
        # (they would then live in the rerun and the transfer queue at the
        # same time, polling an attempt whose KV was already released).
        fn = function_named(self.tree, INFLIGHT_FN)
        yield_calls = calls_named(fn, "optimistic_release_and_requeue")
        self.assertEqual(len(yield_calls), 1)
        # structural fallback: the append must exist inside the function and
        # the flags comprehension must fold requeued_ids into the drop set
        self.assertIn("requeued_reqs.append(req)", source_of(self.lines, fn))
        self.assertIn("requeued_ids = {id(r) for r in requeued_reqs}", self.text)
        self.assertIn("id(r) in done_ids or id(r) in requeued_ids", self.text)

    def test_queue_membership_does_not_depend_on_rank_local_cleanup_state(self):
        for fn_name in (INFLIGHT_FN, "handle_bootstrap_failure"):
            with self.subTest(function=fn_name):
                fn = function_named(self.tree, fn_name)
                source = source_of(self.lines, fn)
                self.assertNotIn("if not cleanup_done and req not in", source)
        batch_fn = function_named(self.tree, "process_batch_result_disagg_prefill")
        batch_source = source_of(self.lines, batch_fn)
        self.assertNotIn("elif req not in self.disagg_prefill_inflight_queue", batch_source)

    def test_aborted_fake_transfer_senders_are_aborted_before_queueing(self):
        fn = function_named(self.tree, "process_batch_result_disagg_prefill")
        sender_aborts = [
            call
            for call in calls_named(fn, "abort")
            if ast.unparse(call.func).endswith(".disagg_kv_sender.abort")
        ]
        self.assertEqual(len(sender_aborts), 1)
        guard = source_of(self.lines, fn)
        self.assertLess(
            guard.index("req.bootstrap_host == FAKE_BOOTSTRAP_HOST"),
            guard.index("req.disagg_kv_sender.abort()"),
        )

    def test_stuck_cleanup_warning_is_rate_limited(self):
        fn = function_named(self.tree, INFLIGHT_FN)
        self.assertIn("_inflight_held_since", self.text)
        rearm = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Subscript) for t in node.targets)
        ]
        self.assertTrue(rearm)
        self.assertIn("logger.warning", source_of(self.lines, fn))
        self.assertIn("> 60", source_of(self.lines, fn))

    def test_early_local_cleanup_waits_for_attention_peers_before_removal(self):
        class FinishAbort:
            pass

        poll = SimpleNamespace(Failed=0, WaitingForInput=2, Transferring=3, Success=4)
        for mode in ("external", "failed", "pp", "external_delayed_response"):
            for local_finishes_first in (True, False):
                with self.subTest(mode=mode, local_finishes_first=local_finishes_first):
                    req = SimpleNamespace(
                        rid="req",
                        disagg_kv_sender=object(),
                        pending_bootstrap=False,
                        to_finish=None,
                        finished_reason=FinishAbort(),
                        time_stats=SimpleNamespace(set_completion_time=Mock()),
                        external_kv_abort_requested=True,
                        external_kv_cleanup_done=False,
                        external_kv_response_sent=False,
                        external_kv_metadata_released=False,
                        return_logprob=False,
                    )
                    local_ready = local_finishes_first
                    peer_ready = False
                    releases = Mock()
                    replies = Mock()
                    scheduler = SimpleNamespace(
                        disagg_prefill_inflight_queue=[req],
                        attn_tp_cpu_group="tp",
                        attn_cp_cpu_group="cp",
                        _external_kv_abort_rids={req.rid} if mode.startswith("external") else set(),
                        prefill_abort_forward_drained=lambda req: True,
                        prefill_abort_sender_terminal=lambda req: local_ready,
                        output_streamer=SimpleNamespace(stream_output=replies),
                    )

                    def cleanup(req, *, sender_terminal, **kwargs):
                        if not sender_terminal:
                            return False
                        releases(req)
                        req.external_kv_cleanup_done = True
                        if mode != "external_delayed_response":
                            replies(req)
                            req.external_kv_response_sent = True
                        req.external_kv_metadata_released = True
                        scheduler._external_kv_abort_rids.discard(req.rid)
                        return True

                    scheduler.abort_external_kv_request = cleanup
                    scheduler.handle_inflight_transfer_failure = (
                        lambda req, **kwargs: (None, cleanup(req, **kwargs))
                    )
                    reduce = Mock(
                        side_effect=lambda flags, group: (
                            flags if group == "tp" or peer_ready else [0] * len(flags)
                        )
                    )
                    fn = function_named(self.tree, INFLIGHT_FN)
                    fn.decorator_list = []
                    env = {
                        "KVPoll": poll,
                        "FINISH_ABORT": FinishAbort,
                        "time": time,
                        "poll_and_all_reduce_attn_cp_tp_group": lambda *args: [
                            poll.Success if mode == "external_delayed_response" else poll.Failed
                        ],
                        "_all_reduce_polls": reduce,
                        "maybe_release_pd_hidden_rows_on_hidden_done": Mock(),
                        "rank_consensus_checker": SimpleNamespace(assert_same=Mock()),
                    }
                    exec(compile(
                        ast.Module(body=[self.tree.body[0], fn], type_ignores=[]),
                        str(PREFILL), "exec",
                    ), env)
                    process = env[INFLIGHT_FN]
                    status = ([], [req.rid]) if mode == "pp" else None
                    for _ in range(2):
                        self.assertEqual(process(scheduler, status), [])
                        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
                        self.assertEqual(releases.call_count, int(local_finishes_first))
                        self.assertEqual(
                            replies.call_count,
                            int(local_finishes_first and mode != "external_delayed_response"),
                        )
                    local_ready = peer_ready = True
                    self.assertEqual(process(scheduler, status), [req])
                    self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])
                    releases.assert_called_once_with(req)
                    if mode == "external_delayed_response":
                        replies.assert_called_once_with([req], False, None)
                    else:
                        replies.assert_called_once_with(req)
                    self.assertEqual(
                        [call.args[1] for call in reduce.call_args_list], ["tp", "cp"] * 3
                    )

    def test_transfer_failure_reporting_is_once_per_request_during_cleanup_retries(self):
        fn = function_named(self.tree, "handle_inflight_transfer_failure")
        logger = Mock()
        env = {
            "FINISH_ABORT": Mock(),
            "get_parallel": lambda: SimpleNamespace(tp_rank=0),
            "HTTPStatus": HTTPStatus,
            "logger": logger,
        }
        exec(compile(
            ast.Module(body=[self.tree.body[0], fn], type_ignores=[]),
            str(PREFILL), "exec",
        ), env)
        req = SimpleNamespace(
            rid="req", bootstrap_room=3, disagg_kv_sender=Mock(), time_stats=Mock(),
            to_finish=None, finished_reason=None,
        )
        scheduler = SimpleNamespace(
            _external_kv_abort_rids=set(),
            abort_external_kv_request=Mock(side_effect=[False, True]),
            prefill_abort_forward_drained=Mock(return_value=True),
            metrics_reporter=SimpleNamespace(enable_metrics=True),
            metrics_collector=Mock(),
        )
        handle_failure = env[fn.name]
        self.assertFalse(handle_failure(scheduler, req, sender_terminal=False)[1])
        self.assertTrue(handle_failure(scheduler, req, sender_terminal=True)[1])
        self.assertEqual(scheduler.abort_external_kv_request.call_count, 2)
        logger.warning.assert_called_once()
        req.time_stats.trace_ctx.abort.assert_called_once()
        scheduler.metrics_collector.increment_transfer_failed_reqs.assert_called_once()


if __name__ == "__main__":
    unittest.main()
