from types import SimpleNamespace, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.disagg import aux_single_sender as mod

SEND_AUX_ARGS = ("req", 11, [0x1000, 0x2000])


def manager(cp_rank=0, skip=False):
    m = NS(attn_cp_size=8, attn_cp_rank=cp_rank)
    m._should_skip_cp_replicated_state_transfer = Mock(return_value=skip)
    return m


class AuxSingleSenderTests(unittest.TestCase):
    def invoke(self, self_obj, on=True, tcp=False):
        original = Mock(return_value=0)
        with patch.object(mod, "_switch_on", return_value=on), patch.object(
            mod, "_tcp_aux_mode", return_value=tcp
        ):
            rc = mod.around_send_aux(original, self_obj, *SEND_AUX_ARGS)
        return rc, original

    def test_disabled_by_default_keeps_upstream_call(self):
        self_obj = manager(cp_rank=3, skip=True)
        rc, original = self.invoke(self_obj, on=False)
        original.assert_called_once_with(self_obj, *SEND_AUX_ARGS)
        self_obj._should_skip_cp_replicated_state_transfer.assert_not_called()
        self.assertEqual(rc, 0)

    def test_non_zero_cp_rank_skips_the_write(self):
        self_obj = manager(cp_rank=3, skip=True)
        rc, original = self.invoke(self_obj)
        original.assert_not_called()
        self.assertEqual(rc, 0)

    def test_cp_rank_zero_keeps_the_write(self):
        self_obj = manager(cp_rank=0, skip=False)
        rc, original = self.invoke(self_obj)
        original.assert_called_once_with(self_obj, *SEND_AUX_ARGS)
        self.assertEqual(rc, 0)

    def test_tcp_aux_path_is_not_skipped(self):
        self_obj = manager(cp_rank=3, skip=True)
        _, original = self.invoke(self_obj, tcp=True)
        original.assert_called_once_with(self_obj, *SEND_AUX_ARGS)

    def test_manager_without_predicate_keeps_the_write(self):
        self_obj = SimpleNamespace(attn_cp_size=8, attn_cp_rank=3)
        _, original = self.invoke(self_obj)
        original.assert_called_once_with(self_obj, *SEND_AUX_ARGS)


if __name__ == "__main__":
    unittest.main()
