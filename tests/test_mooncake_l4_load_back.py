import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import mooncake_load_back


class TestMooncakeLoadBack(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.req = SimpleNamespace(rid="r", last_node=7, swa_branching_seqlen=None)
        transfer = SimpleNamespace(device_indices=[1, 2])
        component = SimpleNamespace(build_external_linker_transfer=lambda *args: transfer)
        component2 = SimpleNamespace(build_external_linker_transfer=lambda *args: transfer)
        linker = type("FakeMooncake", (), {})()
        linker.load = lambda *args: self.events.append("queue") or True
        linker.cancel_queued_load = lambda *args: self.events.append("cancel")
        self.wrapper = SimpleNamespace(
            cache=SimpleNamespace(page_size=2),
            cache_linker=linker,
            hit_markers={"r": SimpleNamespace(device_hit_len=0, tail_hashes=["p"])},
            _components=(component, component2),
            _update_load=lambda phase, *_: self.events.append(phase),
            _skip_swa=False,
            private_load_indices={},
            inflight_load_rids=[],
        )
        self.modules = {
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker":
                SimpleNamespace(MooncakeDirectLinker=type(linker)),
            "sglang.srt.mem_cache.unified_cache.components": SimpleNamespace(
                ComponentType=object(),
                ExternalLinkerLoadPhase=SimpleNamespace(ABORT="abort", PREPARE="prepare"),
                LinkerTransferPhase=SimpleNamespace(LOAD="load"),
            ),
        }

    def load(self, verdicts):
        with (
            patch.dict(sys.modules, self.modules),
            patch.object(mooncake_load_back, "_all_ranks", side_effect=verdicts) as reduce,
            patch.object(mooncake_load_back, "_still_restorable", return_value=True),
        ):
            result = mooncake_load_back.around_load_back(None, self.wrapper, self.req)
            return result, [call.args[1] for call in reduce.call_args_list]

    def test_local_allocation_failure_rolls_back_without_queueing(self):
        self.wrapper._components[1].build_external_linker_transfer = lambda *args: None
        self.assertEqual(self.load([False]), ((0, 7), [False]))
        self.assertEqual(self.events, ["abort"])
        self.assertEqual(self.wrapper.private_load_indices, {})

    def test_peer_enqueue_failure_cancels_local_queue_before_rollback(self):
        self.assertEqual(self.load([True, False]), ((0, 7), [True, True]))
        self.assertEqual(self.events, ["queue", "cancel", "abort"])

    def test_success_keeps_official_count_and_request_private_indices(self):
        self.assertEqual(self.load([True, True]), ((2, 7), [True, True]))
        self.assertEqual(self.events, ["queue", "prepare"])
        self.assertEqual(self.wrapper.private_load_indices, {"r": [1, 2]})
        self.assertEqual(self.wrapper.inflight_load_rids, ["r"])

    def with_prefetch(self, prepared):
        queue = SimpleNamespace(
            prepare_load=Mock(return_value=prepared),
            claim=Mock(),
            release_request=Mock(),
        )
        linker = self.wrapper.cache_linker
        linker._hcu_waiting_queue = queue
        expanded = SimpleNamespace(keys=["p"])
        linker.pool_group = SimpleNamespace(resolve_transfers=lambda *args, **kw: [expanded])
        linker.storage = SimpleNamespace(
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, 1),
            _tag_keys=list,
        )
        return queue

    def test_session_preparation_failure_degrades_to_miss(self):
        queue = self.with_prefetch(False)
        self.assertEqual(self.load([True, False]), ((0, 7), [True, False]))
        self.assertEqual(self.events, ["abort"])
        queue.release_request.assert_called_once_with("r")
        queue.claim.assert_not_called()

    def test_peer_failure_releases_local_prepared_session(self):
        queue = self.with_prefetch(True)
        self.assertEqual(self.load([True, False]), ((0, 7), [True, True]))
        self.assertEqual(self.events, ["queue", "cancel", "abort"])
        queue.prepare_load.assert_called_once_with("r", ("p",))
        queue.release_request.assert_called_once_with("r")

    def test_peer_construction_failure_stops_before_session_or_queue(self):
        queue = self.with_prefetch(True)
        self.assertEqual(self.load([False]), ((0, 7), [True]))
        self.assertEqual(self.events, ["abort"])
        queue.prepare_load.assert_not_called()
        queue.release_request.assert_called_once_with("r")

    def test_local_construction_exception_propagates_after_consensus_and_abort(self):
        error = RuntimeError("construction failed")
        self.wrapper._components[1].build_external_linker_transfer = Mock(side_effect=error)
        with (
            patch.dict(sys.modules, self.modules),
            patch.object(mooncake_load_back, "_all_ranks", return_value=False) as reduce,
            self.assertRaises(RuntimeError) as raised,
        ):
            mooncake_load_back.around_load_back(None, self.wrapper, self.req)
        self.assertIs(raised.exception, error)
        reduce.assert_called_once_with(self.wrapper.cache, False)
        self.assertEqual(self.events, ["abort"])

    def test_disabled_queue_still_uses_ordinary_mooncake_revalidation(self):
        linker = self.wrapper.cache_linker
        linker._hcu_waiting_queue_prefetch_enabled = False
        linker.storage = SimpleNamespace(
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, 1),
            _tag_keys=list,
            _batch_exist=lambda keys: [],
        )
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda *args, **kw: [SimpleNamespace(keys=["p"])]
        )
        with patch.dict(sys.modules, self.modules), patch.object(
            mooncake_load_back, "_all_ranks", side_effect=lambda cache, ok: ok
        ):
            result = mooncake_load_back.around_load_back(Mock(), self.wrapper, self.req)
        self.assertEqual(result, (0, 7))
        self.assertEqual(self.events, ["abort"])

    def test_non_mooncake_backend_waits_for_peer_allocation_verdict(self):
        self.wrapper.cache_linker = SimpleNamespace(load=Mock())
        self.assertEqual(self.load([False]), ((0, 7), [True]))
        self.wrapper.cache_linker.load.assert_not_called()
        self.assertEqual(self.events, ["abort"])

    def test_non_mooncake_backend_success_uses_normal_queue_and_private_indices(self):
        self.wrapper.cache_linker = SimpleNamespace(load=Mock(return_value=True))
        self.assertEqual(self.load([True, True]), ((2, 7), [True, True]))
        self.wrapper.cache_linker.load.assert_called_once()
        self.assertEqual(self.events, ["prepare"])
        self.assertEqual(self.wrapper.private_load_indices, {"r": [1, 2]})

    def test_non_mooncake_enqueue_error_propagates_after_collective_rollback(self):
        error = RuntimeError("enqueue failed")
        self.wrapper.cache_linker = SimpleNamespace(load=Mock(side_effect=error))
        with (
            patch.dict(sys.modules, self.modules),
            patch.object(mooncake_load_back, "_all_ranks", side_effect=[True, False]) as reduce,
            self.assertRaises(RuntimeError) as raised,
        ):
            mooncake_load_back.around_load_back(None, self.wrapper, self.req)
        self.assertIs(raised.exception, error)
        self.assertEqual([call.args[1] for call in reduce.call_args_list], [True, False])
        self.assertEqual(self.events, ["abort"])


class TestMooncakeEarlySend(unittest.TestCase):
    def test_prefill_waits_for_private_load_with_staging_boundary_frozen(self):
        source = Path(__file__).resolve().parents[1] / "hcu_sglang" / "disagg" / "prefill.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                      and node.name == "maybe_send_cached_prefix_chunk")
        sent = []
        state = SimpleNamespace(
            Scheduler=object,
            Req=object,
            envs=SimpleNamespace(SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=
                                 SimpleNamespace(get=lambda: True)),
        )
        namespace = vars(state)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        send = namespace[method.name]
        req = SimpleNamespace(rid="r", prefix_len=16, host_hit_length=8, early_send_prefix_end=None,
                              pending_bootstrap=False, start_send_idx=0)
        linker = SimpleNamespace(private_load_indices={"r": [8]})
        scheduler = SimpleNamespace(
            enable_staging=True, enable_overlap=False, tree_cache=SimpleNamespace(linker=linker),
            token_to_kv_pool_allocator=SimpleNamespace(page_size=8),
            send_kv_chunk=lambda *args, **kwargs: sent.append(kwargs),
        )
        send(scheduler, req)
        self.assertEqual(sent, [])
        self.assertEqual(req.early_send_prefix_end, 8)
        linker.private_load_indices.clear()
        req.prefix_len = 24
        send(scheduler, req)
        self.assertEqual(sent, [{"last_chunk": False, "end_idx": 8}])


if __name__ == "__main__":
    unittest.main()
