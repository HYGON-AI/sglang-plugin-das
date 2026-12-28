# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import __future__
import ast
from collections import OrderedDict, defaultdict
from http import HTTPStatus
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.disagg.scheduler import around_abort_request, process_pending_chunked_abort
from hcu_sglang.disagg.drained_abort import DRAINED_ABORT_MARKER


DISAGG = Path(__file__).resolve().parents[1] / "hcu_sglang/disagg"
POLL = NS(Failed=0, WaitingForInput=2, Transferring=3, Success=4)


def load_function(module, name, **globals_):
    path = DISAGG / f"{module}.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in ast.walk(source)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    code = compile(
        ast.Module(body=[function], type_ignores=[]),
        str(path),
        "exec",
        flags=__future__.annotations.compiler_flag,
    )
    env = dict(KVPoll=POLL, DRAINED_ABORT_MARKER=DRAINED_ABORT_MARKER, **globals_)
    exec(code, env)
    return env[name]


def drained_abort_manager(**overrides):
    values = dict(
        _source_drain=NS(lock=Lock()),
        _drained_abort_rooms=OrderedDict(),
        _drained_abort_timeout=300,
        deferred_bootstrap=None,
        failure_lock=Lock(),
        failure_records={},
        transfer_infos={},
        request_status={},
        req_to_decode_prefix_len={},
        req_to_pd_hidden_meta={},
        _prefill_unique_rank=lambda: 3,
        _maybe_ack_drained_abort=Mock(),
        sync_status_to_decode_endpoint=Mock(),
        source_transfers_drained=lambda room: True,
    )
    manager = NS(**(values | overrides))
    for name in ("_prune_drained_abort_rooms", "finish_drained_abort", "_register_bootstrap_transfer"):
        fn = load_function(
            "transport_mooncake", name, time=time, _MAX_DRAINED_ABORT_ROOMS=4096,
        )
        setattr(manager, name, fn.__get__(manager))
    return manager


class TestDrainedAbort(unittest.TestCase):
    def test_prefill_initialization_uses_decode_waiting_timeout_for_terminal_retention(self):
        path = DISAGG / "transport_mooncake.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        manager = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "MooncakeKVManagerMethods"
        )
        constructor = next(
            node for node in manager.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        prefill = next(
            node for node in constructor.body
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "self.disaggregation_mode == DisaggregationMode.PREFILL"
        )
        assignments = [
            node for node in prefill.body
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) in ("self.waiting_timeout", "self._drained_abort_timeout")
        ]
        code = compile(ast.Module(body=assignments, type_ignores=[]), str(path), "exec")
        for bootstrap, waiting, expected in ((60, 30, 300), (450, 30, 450), (60, 600, 600)):
            with self.subTest(bootstrap=bootstrap, waiting=waiting):
                mgr = NS(bootstrap_timeout=bootstrap)
                exec(code, {
                    "self": mgr,
                    "envs": NS(SGLANG_DISAGGREGATION_WAITING_TIMEOUT=NS(get=lambda: waiting)),
                })
                self.assertEqual(mgr.waiting_timeout, waiting)
                self.assertEqual(mgr._drained_abort_timeout, expected)

    def test_bootstrap_queue_keeps_ownership_after_native_client_abort(self):
        mode = NS(PREFILL=1)
        sender = NS(abort=Mock())
        req = NS(rid="bootstrap", disagg_kv_sender=sender)
        scheduler = NS(
            disaggregation_mode=mode.PREFILL,
            chunked_req=None,
            disagg_prefill_bootstrap_queue=NS(queue=[req]),
            disagg_prefill_inflight_queue=[],
            collect_inflight_reqs=lambda: [],
            abort_disagg_prefill_request=Mock(),
        )
        native = Mock(side_effect=lambda *_args: sender.abort())
        with patch.dict(sys.modules, {"sglang.srt.managers": NS(scheduler=NS(DisaggregationMode=mode))}):
            around_abort_request(native, scheduler, NS(rid=req.rid, abort_all=False))
        sender.abort.assert_called_once()
        scheduler.abort_disagg_prefill_request.assert_not_called()
        self.assertEqual(scheduler.disagg_prefill_bootstrap_queue.queue, [req])
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])

    def test_client_abort_routes_waiting_running_inflight_and_chunked_prefill(self):
        mode = NS(NULL=0, PREFILL=1, DECODE=2)
        for owner in ("waiting", "running", "inflight", "chunked"):
            for abort_all in (False, True):
                with self.subTest(owner=owner, abort_all=abort_all):
                    self.check_client_abort(owner, abort_all, mode)

    def check_client_abort(self, owner, abort_all, mode):
        release_cache = Mock()
        release_metadata = Mock()
        finish_abort = lambda message, **kwargs: NS(message=message)
        functions = {}
        for name in (
            "abort_disagg_prefill_request", "prefill_abort_sender_terminal",
            "prefill_abort_forward_drained", "abort_external_kv_request",
            "release_aborted_prefill_waiting_req",
        ):
            functions[name] = load_function(
                "prefill", name, DisaggregationMode=mode,
                FINISH_ABORT=finish_abort, CleanupOutcomeUnknown=ValueError,
                release_kv_cache=release_cache, logger=Mock(),
                maybe_release_metadata_buffer=release_metadata,
            )
        scheduler = NS(
            _pending_chunked_abort_req=None,
            disaggregation_mode=mode.PREFILL,
            _external_kv_abort_rids=set(),
            _release_aborted_request=Mock(),
            clear_pending_chunk_send=Mock(),
            disagg_prefill_bootstrap_queue=NS(queue=[]),
            disagg_prefill_inflight_queue=[],
            output_streamer=NS(stream_output=Mock()),
            req_to_metadata_buffer_idx_allocator=object(),
            tree_cache=object(),
        )
        for name, method in functions.items():
            setattr(scheduler, name, method.__get__(scheduler))
        sender = NS(
            abort=Mock(), notify_drained_abort=Mock(), poll=lambda: POLL.Failed,
            is_transfer_drained=Mock(return_value=False),
        )
        req = NS(
            rid="target", finished=lambda: False, to_finish=None, finished_reason=None,
            kv=NS(holds_kv=True), disagg_kv_sender=sender, return_logprob=False,
            inflight_middle_chunks=0, time_stats=NS(set_completion_time=Mock()),
        )
        for flag in (
            "cleanup_done", "abort_requested", "pending_chunk_cleared", "linker_released",
            "sender_abort_requested", "finish_state_applied", "metadata_released",
            "cache_released", "response_sent",
        ):
            setattr(req, "external_kv_" + flag, False)
        req.update_finish_state = lambda: setattr(req, "finished_reason", req.to_finish)
        scheduler.chunked_req = req if owner == "chunked" else None
        scheduler.result_queue = [(NS(reqs=[req]), object())]
        scheduler.collect_inflight_reqs = lambda: [req] if owner == "running" else []
        if owner == "inflight":
            scheduler.disagg_prefill_inflight_queue.append(req)

        def native_abort(scheduler, _):
            if owner == "waiting":
                scheduler._release_aborted_request(req)
                scheduler.release_aborted_prefill_waiting_req(req)
            if owner == "chunked":
                scheduler._pending_chunked_abort_req = req
            for candidate in scheduler.disagg_prefill_inflight_queue:
                candidate.disagg_kv_sender.abort()

        with patch.dict(sys.modules, {"sglang.srt.managers": NS(scheduler=NS(DisaggregationMode=mode))}):
            around_abort_request(native_abort, scheduler, NS(rid=req.rid, abort_all=abort_all))
        self.assertIsNone(scheduler.chunked_req)
        self.assertIsNone(scheduler._pending_chunked_abort_req)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req] if owner != "running" else [])
        self.assertTrue(req.external_kv_abort_requested)
        self.assertTrue(req.skip_radix_cache_insert)
        sender.abort.assert_called_once()
        scheduler._release_aborted_request.assert_called_once_with(req)
        if owner == "running":
            scheduler.disagg_prefill_inflight_queue.append(req)

        def cleanup():
            return scheduler.abort_external_kv_request(
                req, forward_drained=scheduler.prefill_abort_forward_drained(req),
                sender_terminal=scheduler.prefill_abort_sender_terminal(req), emit_response=True,
            )

        sender.is_transfer_drained.return_value = True
        self.assertFalse(cleanup())
        scheduler.result_queue.clear()
        sender.is_transfer_drained.return_value = False
        self.assertFalse(cleanup())
        sender.notify_drained_abort.assert_not_called()
        release_cache.assert_not_called()
        release_metadata.assert_not_called()
        sender.is_transfer_drained.return_value = True
        self.assertTrue(cleanup())
        self.assertTrue(cleanup())
        sender.notify_drained_abort.assert_called_once()
        release_cache.assert_called_once()
        release_metadata.assert_called_once()
        self.assertEqual(scheduler.output_streamer.stream_output.call_count, int(owner != "waiting"))

    def test_decode_combines_abort_and_success_in_either_order(self):
        handle = load_function("transport_mooncake", "_handle_prefill_status_message")
        for order in ((0, 1), (1, 0)):
            with self.subTest(order=order):
                mgr = NS(
                    _prefill_status_lock=Lock(),
                    request_status={7: POLL.Transferring},
                    prefill_drained_abort_rooms=set(),
                    prefill_response_tracker=defaultdict(set),
                    required_prefill_response_num_table={7: 2},
                    record_failure=Mock(),
                )
                mgr.update_status = mgr.request_status.__setitem__

                def apply_normal_status(*, bootstrap_room, status, prefill_rank, failure_reason):
                    ranks = mgr.prefill_response_tracker[bootstrap_room]
                    ranks.add(prefill_rank)
                    if len(ranks) == 2:
                        mgr.update_status(bootstrap_room, status)

                mgr.apply_prefill_status = Mock(side_effect=apply_normal_status)
                statuses = ((7, POLL.Failed, 0, DRAINED_ABORT_MARKER), (7, POLL.Success, 1, None))
                handle(mgr, *statuses[order[0]])
                self.assertEqual(mgr.request_status[7], POLL.Transferring)
                handle(mgr, *statuses[order[1]])
                self.assertEqual(mgr.request_status[7], POLL.Failed)
                mgr.record_failure.assert_called_once()

    def test_decode_reduction_waits_only_for_drained_abort(self):
        reduce = load_function(
            "utils", "_all_reduce_decode_polls",
            _all_reduce_polls=lambda polls, peer: [min(polls[0], peer)],
        )
        is_ready = Mock(return_value=True)
        requests = [NS(kv_receiver=NS(is_drained_abort_ready=is_ready))]
        self.assertEqual(reduce([POLL.Failed], requests, POLL.Transferring), [POLL.Transferring])
        self.assertEqual(reduce([POLL.Failed], requests, POLL.Success + 1), [POLL.Failed])
        self.assertEqual(reduce([POLL.Failed], requests, POLL.Transferring, {0}), [POLL.Failed])
        is_ready.return_value = False
        self.assertEqual(reduce([POLL.Failed], requests, POLL.Transferring), [POLL.Failed])

    def test_late_drained_abort_preserves_success_and_legacy_failed_is_immediate(self):
        handle = load_function("transport_mooncake", "_handle_prefill_status_message")
        mgr = NS(
            _prefill_status_lock=Lock(),
            request_status={7: POLL.Success, 8: POLL.Transferring},
            prefill_drained_abort_rooms=set(),
            prefill_response_tracker=defaultdict(set),
            required_prefill_response_num_table={8: 2},
            record_failure=Mock(),
        )
        mgr.update_status = mgr.request_status.__setitem__
        mgr.apply_prefill_status = Mock(
            side_effect=lambda **status: mgr.update_status(
                status["bootstrap_room"], status["status"]
            )
        )
        handle(mgr, 7, POLL.Failed, 0, DRAINED_ABORT_MARKER)
        self.assertEqual(mgr.request_status[7], POLL.Success)
        self.assertNotIn(7, mgr.prefill_drained_abort_rooms)
        mgr.apply_prefill_status.assert_not_called()

        handle(mgr, 8, POLL.Failed, 0, DRAINED_ABORT_MARKER)
        self.assertEqual(mgr.request_status[8], POLL.Transferring)
        handle(mgr, 8, POLL.Failed, 1, None)
        self.assertEqual(mgr.request_status[8], POLL.Failed)
        self.assertNotIn(8, mgr.prefill_drained_abort_rooms)
        mgr.apply_prefill_status.assert_called_once_with(
            bootstrap_room=8, status=POLL.Failed, prefill_rank=1, failure_reason=None
        )

    def test_decode_clear_removes_drained_abort_state_before_room_reuse(self):
        class BaseReceiver:
            def _clear(self):
                self.kv_mgr.request_status.pop(self.bootstrap_room)

        class Receiver(BaseReceiver):
            pass

        clear = load_function("transport_mooncake", "_clear", N=NS(MooncakeKVReceiver=Receiver))
        receiver = Receiver()
        receiver.bootstrap_room = 7
        receiver._owns_bootstrap_room = True
        receiver.kv_mgr = NS(
            _prefill_status_lock=Lock(),
            request_status={7: POLL.Failed},
            prefill_drained_abort_rooms={7},
        )
        clear(receiver)
        self.assertNotIn(7, receiver.kv_mgr.prefill_drained_abort_rooms)
        self.assertNotIn(7, receiver.kv_mgr.request_status)

    def test_prefill_notifies_late_destination_without_reopening_room(self):
        notify = load_function(
            "transport_mooncake", "notify_drained_abort",
            time=time, _MAX_DRAINED_ABORT_ROOMS=4096,
        )
        register = load_function("transport_mooncake", "_register_bootstrap_transfer", time=time)
        mgr = drained_abort_manager(
            _room_notify_targets=Mock(return_value=[]),
        )
        sender = NS(
            kv_mgr=mgr,
            bootstrap_room=7,
            conclude_state=POLL.Failed,
            is_transfer_drained=lambda: True,
            _drained_abort_targets=set(),
            _drained_abort_notified_targets=set(),
            _drained_abort_retired=False,
        )
        notify(sender)
        late = NS(endpoint="decode", dst_port=1234, is_dummy=False)
        register(mgr, 7, "session", late, 1)
        mgr.sync_status_to_decode_endpoint.assert_called_once_with(
            "decode", 1234, 7, POLL.Failed, 3, is_drained_abort=True
        )
        self.assertNotIn(7, mgr.transfer_infos)

    def test_drained_abort_remains_terminal_if_handshake_arrived_during_bootstrap_cleanup(self):
        notify = load_function(
            "transport_mooncake", "notify_drained_abort",
            time=time, _MAX_DRAINED_ABORT_ROOMS=4096,
        )
        register = load_function("transport_mooncake", "_register_bootstrap_transfer", time=time)
        mgr = drained_abort_manager(
            _room_notify_targets=lambda _room: [("first", 1234)],
            request_status={7: POLL.WaitingForInput},
            transfer_infos={7: {"first": object()}},
            failure_records={7: "cancelled"},
            req_to_decode_prefix_len={7: 128},
            req_to_pd_hidden_meta={7: {"pd_hidden": True}},
        )
        sender = NS(
            kv_mgr=mgr, bootstrap_room=7, conclude_state=POLL.Failed,
            is_transfer_drained=lambda: True, _drained_abort_targets=set(),
            _drained_abort_notified_targets=set(),
            _drained_abort_retired=False,
        )
        notify(sender)
        late = NS(endpoint="second", dst_port=1235, is_dummy=False)
        register(mgr, 7, "second", late, 2)
        self.assertNotIn(7, mgr.request_status)
        self.assertNotIn(7, mgr.transfer_infos)
        self.assertNotIn(7, mgr.req_to_decode_prefix_len)
        self.assertNotIn(7, mgr.req_to_pd_hidden_meta)
        self.assertNotIn(7, mgr.failure_records)
        self.assertEqual(
            mgr.sync_status_to_decode_endpoint.call_args_list,
            [
                unittest.mock.call("first", 1234, 7, POLL.Failed, 3, is_drained_abort=True),
                unittest.mock.call("second", 1235, 7, POLL.Failed, 3, is_drained_abort=True),
            ],
        )

    def test_terminal_rooms_are_pruned_by_deadline_and_count(self):
        mgr = drained_abort_manager(_room_notify_targets=lambda room: [])
        mgr._drained_abort_rooms[-1] = time.monotonic() - 1
        for room in range(4097):
            mgr.finish_drained_abort(NS(bootstrap_room=room))
        self.assertEqual(len(mgr._drained_abort_rooms), 4096)
        self.assertNotIn(-1, mgr._drained_abort_rooms)
        self.assertNotIn(0, mgr._drained_abort_rooms)
        self.assertIn(4096, mgr._drained_abort_rooms)

    def test_blocked_bootstrap_notice_does_not_hold_the_room_lock(self):
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                entered, release, cleaned = Event(), Event(), Event()

                def send(*args, **kwargs):
                    entered.set()
                    release.wait(3)

                mgr = drained_abort_manager(
                    request_status={7: POLL.Failed},
                    _room_notify_targets=lambda room: [],
                    sync_status_to_decode_endpoint=Mock(side_effect=send),
                )
                if terminal:
                    mgr.finish_drained_abort(NS(bootstrap_room=7))
                peer = NS(endpoint="late", dst_port=1234, is_dummy=False)
                register = Thread(target=mgr._register_bootstrap_transfer, args=(7, "late", peer, 2))

                def retire():
                    mgr.finish_drained_abort(NS(bootstrap_room=8))
                    cleaned.set()

                cleanup = Thread(target=retire)
                register.start()
                try:
                    self.assertTrue(entered.wait(2))
                    cleanup.start()
                    self.assertTrue(cleaned.wait(2))
                finally:
                    release.set()
                    register.join(3)
                    if cleanup.ident is not None:
                        cleanup.join(3)
                self.assertFalse(register.is_alive())
                self.assertFalse(cleanup.is_alive())
                mgr.sync_status_to_decode_endpoint.assert_called_once_with(
                    "late", 1234, 7, POLL.Failed, 3, is_drained_abort=True
                )

    def test_aborted_room_notice_retries_from_snapshot_after_room_cleanup(self):
        notify = load_function("transport_mooncake", "notify_drained_abort")
        client = Mock(side_effect=(RuntimeError("send failed"), None))
        mgr = drained_abort_manager(
            request_status={7: POLL.Failed},
            transfer_infos={7: {"peer": object()}},
            _room_notify_targets=lambda room: [("peer", 1234)] if room in mgr.transfer_infos else [],
            sync_status_to_decode_endpoint=client,
        )
        sender = NS(
            kv_mgr=mgr, bootstrap_room=7, conclude_state=POLL.Failed,
            is_transfer_drained=lambda: True, _drained_abort_targets=set(),
            _drained_abort_notified_targets=set(), _drained_abort_retired=False,
        )
        with self.assertRaisesRegex(RuntimeError, "send failed"):
            notify(sender)
        self.assertIn(7, mgr._drained_abort_rooms)
        self.assertNotIn(7, mgr.transfer_infos)
        notify(sender)
        notify(sender)
        self.assertEqual(client.call_count, 2)
        self.assertEqual(sender._drained_abort_notified_targets, {("peer", 1234)})
        mgr._maybe_ack_drained_abort.assert_called_once_with(7)

    def test_late_bootstrap_does_not_notify_while_source_is_active(self):
        mgr = drained_abort_manager(
            request_status={7: POLL.Failed}, source_transfers_drained=lambda room: False
        )
        target = NS(endpoint="late", dst_port=1234, is_dummy=False)
        mgr._register_bootstrap_transfer(7, "late", target, 2)
        self.assertIs(mgr.transfer_infos[7]["late"], target)
        mgr.sync_status_to_decode_endpoint.assert_not_called()

    def test_notification_waits_for_cleanup_gates_and_retries(self):
        cleanup = load_function(
            "prefill", "abort_external_kv_request", CleanupOutcomeUnknown=ValueError,
            logger=Mock(),
        )
        sender = NS(abort=Mock(), notify_drained_abort=Mock(side_effect=[RuntimeError, None]))
        req = NS(
            rid="abort",
            disagg_kv_sender=sender,
            external_kv_abort_requested=True,
            external_kv_cleanup_done=False,
            external_kv_pending_chunk_cleared=True,
            external_kv_linker_released=True,
            external_kv_sender_abort_requested=False,
            external_kv_finish_state_applied=True,
            external_kv_metadata_released=True,
            external_kv_cache_released=True,
        )
        scheduler = NS(
            prefill_abort_sender_terminal=Mock(return_value=False),
            _external_kv_abort_rids={req.rid},
        )
        self.assertFalse(cleanup(scheduler, req, forward_drained=False, sender_terminal=True))
        self.assertFalse(cleanup(scheduler, req, forward_drained=True, sender_terminal=True))
        sender.notify_drained_abort.assert_not_called()
        scheduler.prefill_abort_sender_terminal.return_value = True
        self.assertFalse(cleanup(scheduler, req, forward_drained=True, sender_terminal=True))
        self.assertTrue(cleanup(scheduler, req, forward_drained=True, sender_terminal=True))
        self.assertEqual(sender.notify_drained_abort.call_count, 2)
        sender.abort.assert_called_once()

    def test_non_pd_cleanup_needs_no_pd_sender_or_metadata_allocator(self):
        mode = NS(NULL=0, PREFILL=1, DECODE=2)
        release_metadata = Mock()
        release_cache = Mock()
        cleanup = load_function(
            "prefill",
            "abort_external_kv_request",
            CleanupOutcomeUnknown=ValueError,
            DisaggregationMode=mode,
            maybe_release_metadata_buffer=release_metadata,
            release_kv_cache=release_cache,
            logger=Mock(),
        )
        req = NS(
            rid="r",
            disagg_kv_sender=None,
            external_kv_abort_requested=True,
            external_kv_cleanup_done=False,
            external_kv_pending_chunk_cleared=False,
            external_kv_linker_released=True,
            external_kv_sender_abort_requested=False,
            external_kv_finish_state_applied=True,
            external_kv_metadata_released=False,
            external_kv_cache_released=False,
            kv=NS(holds_kv=True),
        )
        scheduler = NS(
            disaggregation_mode=mode.NULL,
            prefill_abort_sender_terminal=lambda req: True,
            tree_cache=object(),
            _external_kv_abort_rids={req.rid},
        )
        self.assertTrue(cleanup(scheduler, req, forward_drained=True, sender_terminal=True))
        self.assertTrue(req.external_kv_pending_chunk_cleared)
        self.assertTrue(req.external_kv_metadata_released)
        release_metadata.assert_not_called()
        release_cache.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)

    def test_chunked_abort_releases_once_per_request_when_rid_is_reused(self):
        mode = NS(NULL=0, PREFILL=1)
        for role in (mode.NULL, mode.PREFILL):
            with self.subTest(role=role):
                native = NS(
                    DisaggregationMode=mode,
                    FINISH_ABORT=lambda message: NS(message=message, status_code=None),
                    prepare_abort=Mock(),
                    maybe_release_metadata_buffer=Mock(),
                    release_kv_cache=Mock(),
                    _make_abort_req=Mock(),
                    logger=Mock(),
                )
                scheduler = NS(
                    disaggregation_mode=role,
                    clear_pending_chunk_send=Mock(),
                    req_to_metadata_buffer_idx_allocator=object(),
                    tree_cache=object(),
                    _release_aborted_request=Mock(),
                    ipc_channels=NS(send_to_tokenizer=Mock()),
                )
                with patch.dict(sys.modules, {"sglang.srt.managers": NS(scheduler=native)}):
                    for _ in range(2):
                        req = NS(
                            rid="reused",
                            discard_output_reason=None,
                            time_stats=NS(trace_ctx=Mock()),
                            disagg_kv_sender=Mock(),
                            external_kv_cache_released=False,
                        )
                        for _ in range(2):
                            scheduler._pending_chunked_abort_req = scheduler.chunked_req = req
                            process_pending_chunked_abort(scheduler)
                        self.assertTrue(req.external_kv_cache_released)
                self.assertEqual(native.release_kv_cache.call_count, 2)
                self.assertIsNot(
                    native.release_kv_cache.call_args_list[0].args[0],
                    native.release_kv_cache.call_args_list[1].args[0],
                )

    def test_bootstrap_failure_enters_inflight_even_after_local_cleanup(self):
        fail = load_function(
            "prefill", "handle_bootstrap_failure", get_parallel=lambda: NS(tp_rank=0),
            logger=Mock(), FINISH_ABORT=Mock(), HTTPStatus=HTTPStatus,
        )
        req = NS(
            rid="bootstrap-failed", bootstrap_room=1, pending_bootstrap=True,
            disagg_kv_sender=Mock(), time_stats=NS(trace_ctx=Mock()),
            to_finish=None, finished_reason=None,
        )
        scheduler = NS(
            server_args=NS(enable_unified_cache_external_linker=True),
            abort_external_kv_request=Mock(return_value=False),
            prefill_abort_forward_drained=lambda req: True,
            prefill_abort_sender_terminal=lambda req: False,
            disagg_prefill_inflight_queue=[],
            metrics_reporter=NS(enable_metrics=False),
        )
        fail(scheduler, req)
        self.assertFalse(req.pending_bootstrap)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
        args, kwargs = scheduler.abort_external_kv_request.call_args
        self.assertEqual(args, (req,))
        self.assertFalse(kwargs["sender_terminal"])
        scheduler.disagg_prefill_inflight_queue.clear()
        scheduler.abort_external_kv_request.return_value = True
        fail(scheduler, req)
        fail(scheduler, req)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
        self.assertEqual(scheduler.abort_external_kv_request.call_count, 3)
        self.assertTrue(scheduler.abort_external_kv_request.call_args.kwargs["emit_response"])


if __name__ == "__main__":
    unittest.main()
