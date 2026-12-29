"""HCU overlap admission must preserve the result snapshot and middle chunks."""
from array import array
from types import MethodType, SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from hcu_sglang import batch_overlap
from hcu_sglang.environ import register_envs
from sglang.srt.environ import envs


class AdmissionTest(TestCase):
    def setUp(self):
        register_envs()
        self.last, self.middle, self.done, self.long = [Mock() for _ in range(4)]
        for req in (self.last, self.middle, self.done, self.long):
            req.finished.return_value = req is self.done
            req.inflight_middle_chunks = int(req is self.middle)
        self.batch = SimpleNamespace(reqs=[self.last, self.middle, self.done, self.long], batch_is_full=True)
        self.snapshot = self.batch.reqs[:]
        self.batch.filter_batch = Mock(side_effect=self.filter_batch)
        self.scheduler = SimpleNamespace(
            enable_skip_finishing_decode=True,
            server_args=SimpleNamespace(enable_prefill_cp=True, dp_size=1, pp_size=1),
            spec_algorithm=Mock(), model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41")),
            result_queue=[(SimpleNamespace(reqs=self.snapshot, forward_mode=Mock()), None)],
            _reqs_finishing_inflight=Mock(return_value=[self.last, self.middle]),
        )
        self.scheduler.result_queue[0][0].forward_mode.is_extend.return_value = True
        self.scheduler.spec_algorithm.is_none.return_value = True
        self.original = Mock()

    def filter_batch(self, *, reqs_to_exclude):
        self.batch.reqs = [r for r in self.batch.reqs if not r.finished() and r not in reqs_to_exclude]

    def call_hook(self, enabled):
        with patch.object(batch_overlap, "is_hcu", return_value=True), patch.object(
            envs.SGLANG_DSV41_CP_PRUNE_FINISHING_PREFILL, "get", return_value=enabled
        ):
            result = batch_overlap.around_dsv41_prefill_admission(self.original, self.scheduler, self.batch)
        self.original.assert_called_once_with(self.scheduler, self.batch)
        self.assertIs(result, self.original.return_value)

    def test_final_and_finished_release_slots_but_preserve_result_snapshot(self):
        self.call_hook(True)
        self.assertEqual(self.batch.reqs, [self.middle, self.long])
        self.assertFalse(self.batch.batch_is_full)
        self.assertEqual(self.snapshot, [self.last, self.middle, self.done, self.long])

    def test_v1_requests_use_the_queued_extend_snapshot(self):
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.sampling.sampling_params import SamplingParams

        last, middle, long = [
            Req(rid, "", array("q", [1, 2, 3]), SamplingParams(max_new_tokens=limit))
            for rid, limit in (("last", 1), ("middle", 1), ("long", 2))
        ]
        launched = ScheduleBatch(
            reqs=[last, middle, long], chunked_req=middle, forward_mode=ForwardMode.EXTEND
        )
        launched.add_inflight_step()
        snapshot = launched.copy()
        self.scheduler.result_queue = [(snapshot, None)]
        self.scheduler._reqs_finishing_inflight = MethodType(
            Scheduler._reqs_finishing_inflight, self.scheduler
        )
        self.batch.reqs = launched.reqs
        self.call_hook(True)
        self.assertEqual(self.batch.reqs, [middle, long])
        self.assertFalse(self.batch.batch_is_full)
        self.assertEqual(snapshot.reqs, [last, middle, long])
        self.assertIs(snapshot.chunked_req, middle)
        snapshot.drop_inflight_step()
        self.assertEqual([req.inflight_steps for req in snapshot.reqs], [0, 0, 0])

    def test_decode_result_only_prunes_already_finished(self):
        self.scheduler.result_queue[0][0].forward_mode.is_extend.return_value = False
        self.call_hook(True)
        self.assertEqual(self.batch.reqs, [self.last, self.middle, self.long])
        self.scheduler._reqs_finishing_inflight.assert_not_called()

    def test_quick_disable_preserves_batch(self):
        self.call_hook(False)
        self.batch.filter_batch.assert_not_called()
        self.assertTrue(self.batch.batch_is_full)


if __name__ == "__main__":
    main()
