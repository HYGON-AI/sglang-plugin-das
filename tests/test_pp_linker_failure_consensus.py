import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http import HTTPStatus
from pathlib import Path
from queue import Queue
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = (
    Path(__file__).resolve().parents[1] / "hcu_sglang" / "disagg" / "pp.py"
)
HOST_MODULE = "sglang.srt.managers.scheduler_pp_mixin"


class _StopLoop(Exception):
    pass


def _load_functions(parallel, collective):
    names = {
        "_sync_pp_linker_load_failures",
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
        "HTTPStatus": HTTPStatus,
        "FINISH_ABORT": lambda message, status: (message, status),
        "DisaggregationMode": SimpleNamespace(NULL="null"),
        "DynamicGradMode": lambda: (lambda fn: fn),
        "torch": SimpleNamespace(
            profiler=SimpleNamespace(record_function=lambda name: nullcontext()),
            distributed=SimpleNamespace(all_gather_object=collective),
        ),
    }
    exec(compile(ast.Module(body=[source.body[0], *functions], type_ignores=[]),
                 str(SOURCE), "exec"), env)
    return env["around_event_loop_pp"]


class _Stage:
    disaggregation_mode = "null"
    enable_unified_cache_external_linker = True
    _pp_spec_relay = False
    on_idle = Mock()

    def __init__(self, rank, failing_rank, chunked, depth, proxies):
        self.pp_group = SimpleNamespace(is_last_rank=rank == 1, cpu_group=rank)
        self.tick = -1
        self.pp_loop_size = 2 + depth
        self.proxies = proxies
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
        if self.tick == 2 + self.pp_loop_size:
            raise _StopLoop
        return []

    def get_next_batch_to_run(self, **kwargs):
        if self._pending_chunked_abort_req is not None:
            self.aborted_chunk = self._pending_chunked_abort_req
            self._pending_chunked_abort_req = self.chunked_req = None
        req = {0: self.failed_req, 1: self.healthy_req}.get(self.tick)
        batch = None if req is None else SimpleNamespace(
            reqs=[req], forward_mode=SimpleNamespace(is_extend=lambda: True)
        )
        return SimpleNamespace(running_batch=None, batch_to_run=batch)

    def _pp_recv_proxy_tensors(self):
        if self.pp_group.is_last_rank:
            assert self.proxies.get(timeout=2) == self.tick

    def _pp_send_proxy_to_next_stage(self, result):
        self.proxies.put(result)

    def _pp_launch_batch(self, mb_id, batch, *args):
        req, = batch.reqs
        if self.fails_locally and req is self.failed_req:
            req.discard_output_reason = (
                "External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE
            )
            req.skip_radix_cache_insert = True
            if req is self.chunked_req:
                self._pending_chunked_abort_req = req
        self.mb_metadata[mb_id] = SimpleNamespace(fwd_batch=None)
        return self.tick, None

    def _pp_commit_send_output_work_and_preprocess_output_tensors(self, *args):
        return None, None, SimpleNamespace(synchronize=lambda: None)

    def _pp_process_batch_result(self, batch, result):
        req, = batch.reqs
        self.responses.append((req.rid, req.discard_output_reason, req.skip_radix_cache_insert))

    def _pp_commit_proxy_send_work(self):
        pass

    def _pp_commit_comm_work(self, work):
        pass

    def _pp_send_pyobj_to_next_stage(self, *args, **kwargs):
        return []


class PPLinkerFailureConsensusTest(unittest.TestCase):
    def test_failure_on_either_stage_is_shared_before_next_schedule_and_result(self):
        host = SimpleNamespace(
            _pp_exchange_outputs_before_forward=lambda **kwargs: kwargs["async_batch_depth"] > 0
        )
        for failing_rank in (0, 1):
            for depth in (0, 1):
                for chunked in (False, True):
                    with self.subTest(failing_rank=failing_rank, depth=depth, chunked=chunked):
                        barrier = Barrier(2, timeout=2)
                        sent = [None, None]
                        proxies = Queue()

                        def gather(output, local, *, group):
                            sent[group] = local
                            barrier.wait()
                            output[:] = sent
                            barrier.wait()

                        parallel = SimpleNamespace(pp_size=2, pp_async_batch_depth=depth)
                        around_loop = _load_functions(parallel, gather)
                        stages = [
                            _Stage(rank, failing_rank, chunked, depth, proxies)
                            for rank in (0, 1)
                        ]
                        with (
                            patch.dict("sys.modules", {HOST_MODULE: host}),
                            ThreadPoolExecutor(2) as pool,
                        ):
                            original = Mock()
                            future_results = [
                                pool.submit(around_loop, original, stage) for stage in stages
                            ]
                            for future in future_results:
                                with self.assertRaises(_StopLoop):
                                    future.result(timeout=5)
                            original.assert_not_called()

                        expected = [
                            ("failed", ("External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE), True),
                            ("healthy", None, False),
                        ]
                        for stage in stages:
                            self.assertEqual(stage.responses, expected)
                            self.assertIs(stage.aborted_chunk, stage.failed_req if chunked else None)
                        self.assertTrue(proxies.empty())

    def test_other_loop_configurations_use_the_native_scheduler(self):
        around_loop = _load_functions(None, Mock())
        original = Mock()
        for mode, linker_enabled in (("null", False), ("prefill", True), ("decode", True)):
            scheduler = SimpleNamespace(
                disaggregation_mode=mode, enable_unified_cache_external_linker=linker_enabled
            )
            self.assertIs(around_loop(original, scheduler), original.return_value)
            original.assert_called_with(scheduler)
