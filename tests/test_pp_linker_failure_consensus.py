import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http import HTTPStatus
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = (
    Path(__file__).resolve().parents[1] / "hcu_sglang" / "disagg" / "pp.py"
)
HOST_MODULE = "sglang.srt.managers.scheduler_pp_mixin"
FAILURES = "__linker_failed_rids__"
ABORT = "External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE


class _StopLoop(Exception):
    pass


def _load_functions(parallel):
    names = {
        "_apply_pp_linker_load_failures",
        "_launch_with_linker_failures",
        "around_can_skip_output_comm",
        "around_prep_batch_result",
        "around_event_loop_pp",
        "_event_loop_pp_with_linker",
    }
    source = ast.parse(SOURCE.read_text(encoding="utf-8"))
    functions = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    env = {
        "get_parallel": lambda: parallel,
        "_PP_LINKER_FAILURES_KEY": FAILURES,
        "_owns_prefill_pp": lambda scheduler: False,
        "HTTPStatus": HTTPStatus,
        "FINISH_ABORT": lambda message, status: (message, status),
        "DisaggregationMode": SimpleNamespace(NULL="null"),
        "DynamicGradMode": lambda: (lambda fn: fn),
        "torch": SimpleNamespace(
            profiler=SimpleNamespace(record_function=lambda name: nullcontext()),
        ),
    }
    exec(compile(ast.Module(body=[source.body[0], *functions], type_ignores=[]),
                 str(SOURCE), "exec"), env)
    return env


class _Stage:
    disaggregation_mode = "null"
    enable_unified_cache_external_linker = True
    _pp_spec_relay = False
    on_idle = Mock()

    def __init__(self, rank, size, failing_rank, chunked, depth, proxies, outputs, hooks):
        self.rank = rank
        self.size = size
        self.pp_group = SimpleNamespace(is_last_rank=rank == size - 1)
        self.tick = -1
        self.pp_loop_size = size + depth
        self.proxies = proxies
        self.outputs = outputs
        self.hooks = hooks
        self.launched = []
        self.sent_outputs = []
        self.pp_outputs = None
        self.responses = []
        self.failed_req = self._request("failed")
        self.healthy_req = self._request("healthy")
        self.chunked_req = self.failed_req if chunked else None
        self._pending_chunked_abort_req = None
        self.aborted_chunk = None
        self.fails_locally = rank == failing_rank

    @staticmethod
    def _request(rid):
        return SimpleNamespace(rid=rid, discard_output_reason=None, skip_radix_cache_insert=False)

    def init_pp_loop_state(self):
        self.running_mbs = [None] * self.pp_loop_size
        self.last_mbs = [None] * self.pp_loop_size
        self.mbs = [None] * self.pp_loop_size
        self.mb_metadata = [None] * self.pp_loop_size
        self.last_rank_comm_queue = []
        self.send_req_work = []

    def ingest_requests(self):
        self.tick += 1
        if self.tick == 5 * self.pp_loop_size:
            raise _StopLoop
        return []

    def get_next_batch_to_run(self, **kwargs):
        if self._pending_chunked_abort_req is not None:
            self.aborted_chunk = self._pending_chunked_abort_req
            self._pending_chunked_abort_req = self.chunked_req = None
        chunk = self.chunked_req
        if not self.launched:
            req = self.failed_req
        elif chunk is not None:
            assert self.responses == [("failed", None, False, True)]
            req = chunk
            self.chunked_req = None
        elif "healthy" not in self.launched:
            req = self.healthy_req
        else:
            req = None
        batch = None if req is None else SimpleNamespace(
            reqs=[req], forward_mode=SimpleNamespace(is_extend=lambda: True),
            chunked_req=self.chunked_req,
        )
        return SimpleNamespace(running_batch=None, batch_to_run=batch)

    def _pp_recv_proxy_tensors(self):
        if self.rank:
            return SimpleNamespace(tensors=self.proxies[self.rank].get(timeout=3))
        return None

    def _pp_send_proxy_to_next_stage(self, result):
        self.proxies[self.rank + 1].put(dict(result.pp_hidden_states_proxy_tensors.tensors))

    def _pp_launch_batch(self, mb_id, batch, proxy, *args):
        req, = batch.reqs
        self.launched.append(req.rid)
        if proxy is not None:
            assert proxy.tensors == {"hidden_states": req.rid}
        if self.fails_locally and req is self.failed_req:
            req.discard_output_reason = ABORT
            req.skip_radix_cache_insert = True
            if req is self.chunked_req:
                self._pending_chunked_abort_req = req
        self.mb_metadata[mb_id] = SimpleNamespace(fwd_batch=None)
        event = SimpleNamespace(synchronize=lambda: None)
        if self.pp_group.is_last_rank:
            output = SimpleNamespace(tensors={"next_token_ids": req.rid})
            self.last_rank_comm_queue.append((event, output))
        return SimpleNamespace(
            pp_hidden_states_proxy_tensors=SimpleNamespace(tensors={"hidden_states": req.rid})
        ), event

    def _pp_commit_send_output_work_and_preprocess_output_tensors(self, send_id, recv_id):
        if self.pp_group.is_last_rank:
            if self.mbs[send_id] is not None:
                _, output = self.last_rank_comm_queue.pop(0)
                if not self.can_skip(self.mbs[send_id]):
                    self.send_output(output)
        elif self.pp_outputs:
            self.send_output(self.pp_outputs)
        target = self.mbs[recv_id]
        if target is None:
            return None, None, None
        if self.can_skip(target):
            return self._pp_make_skip_output_result(target, self.mb_metadata[recv_id])
        output = SimpleNamespace(tensors=self.outputs[self.rank].get(timeout=3))
        result = self.hooks["around_prep_batch_result"](
            lambda *args: SimpleNamespace(skipped_output_comm=False),
            self, target, self.mb_metadata[recv_id], output,
        )
        return output, result, SimpleNamespace(synchronize=lambda: None)

    def can_skip(self, batch):
        return self.hooks["around_can_skip_output_comm"](
            lambda target: target.chunked_req is not None, batch
        )

    def send_output(self, output):
        self.sent_outputs.append(dict(output.tensors))
        self.outputs[(self.rank + 1) % self.size].put(dict(output.tensors))

    def _pp_make_skip_output_result(self, batch, metadata):
        return None, SimpleNamespace(skipped_output_comm=True), SimpleNamespace(
            synchronize=lambda: None
        )

    def _pp_process_batch_result(self, batch, result):
        req, = batch.reqs
        self.responses.append((
            req.rid, req.discard_output_reason, req.skip_radix_cache_insert,
            result.skipped_output_comm,
        ))

    def _process_hicache_events(self):
        pass

    def _pp_commit_proxy_send_work(self):
        pass

    def _pp_commit_comm_work(self, work):
        pass

    def _pp_send_pyobj_to_next_stage(self, *args, **kwargs):
        return []


class PPLinkerFailureConsensusTest(unittest.TestCase):
    def test_delayed_native_load_verdict_is_included_before_proxy_publication(self):
        launch = _load_functions(None)["_launch_with_linker_failures"]
        entered, ready = Event(), Event()
        req = _Stage._request("local")
        incoming = SimpleNamespace(tensors={FAILURES: ["upstream"]})
        output = SimpleNamespace(tensors={"hidden_states": object()})
        result = SimpleNamespace(pp_hidden_states_proxy_tensors=output)

        def launch_and_finish_loads(*args):
            entered.set()
            self.assertTrue(ready.wait(3))
            req.discard_output_reason = ABORT
            req.skip_radix_cache_insert = True
            return result, None

        scheduler = SimpleNamespace(
            _pending_chunked_abort_req=None,
            _pp_launch_batch=launch_and_finish_loads,
            mb_metadata=[],
            last_rank_comm_queue=[],
            pp_group=SimpleNamespace(is_last_rank=False),
        )
        batch = SimpleNamespace(reqs=[req])
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(launch, scheduler, 0, batch, incoming, False)
            try:
                self.assertTrue(entered.wait(3))
                self.assertNotIn(FAILURES, output.tensors)
            finally:
                ready.set()
            self.assertEqual(future.result(timeout=3), (result, None))
        self.assertEqual(output.tensors[FAILURES], ["local", "upstream"])
        self.assertIsNone(req.discard_output_reason)
        self.assertFalse(req.skip_radix_cache_insert)

    def test_failure_on_either_stage_is_shared_before_next_schedule_and_result(self):
        host = SimpleNamespace(
            _pp_exchange_outputs_before_forward=lambda **kwargs: kwargs["async_batch_depth"] > 0
        )
        for size in (2, 3):
            for failing_rank in (0, size - 1, None):
                for depth in (0, 1):
                    for chunked in (False, True):
                        with self.subTest(size=size, failing_rank=failing_rank, depth=depth, chunked=chunked):
                            self.run_pipeline(host, size, failing_rank, depth, chunked)

    def run_pipeline(self, host, size, failing_rank, depth, chunked):
        hooks = _load_functions(SimpleNamespace(pp_size=size, pp_async_batch_depth=depth))
        proxies = [Queue() for _ in range(size)]
        outputs = [Queue() for _ in range(size)]
        stages = [
            _Stage(rank, size, failing_rank, chunked, depth, proxies, outputs, hooks)
            for rank in range(size)
        ]
        host._pp_can_skip_output_comm = stages[0].can_skip
        with (
            patch.dict("sys.modules", {HOST_MODULE: host}),
            ThreadPoolExecutor(size) as pool,
        ):
            original = Mock()
            futures = [
                pool.submit(hooks["around_event_loop_pp"], original, stage) for stage in stages
            ]
            for future in futures:
                with self.assertRaises(_StopLoop):
                    future.result(timeout=7)
            original.assert_not_called()

        failed = failing_rank is not None
        expected = [("failed", ABORT if failed else None, failed, chunked)]
        if chunked and not failed:
            expected.append(("failed", None, False, False))
        expected.append(("healthy", None, False, False))
        for stage in stages:
            self.assertEqual(stage.responses, expected)
            self.assertIs(stage.aborted_chunk, stage.failed_req if chunked and failed else None)
            if chunked:
                self.assertIn({FAILURES: ["failed"] if failed else []}, stage.sent_outputs)
        self.assertTrue(all(queue.empty() for queue in proxies + outputs))

    def test_other_loop_configurations_use_the_native_scheduler(self):
        around_loop = _load_functions(None)["around_event_loop_pp"]
        original = Mock()
        for mode, linker_enabled in (("null", False), ("prefill", True), ("decode", True)):
            scheduler = SimpleNamespace(
                disaggregation_mode=mode, enable_unified_cache_external_linker=linker_enabled
            )
            self.assertIs(around_loop(original, scheduler), original.return_value)
            original.assert_called_with(scheduler)
