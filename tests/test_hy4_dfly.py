import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.models.hy4_dfly import hooks
from hcu_sglang.models.hy4_dfly.draft_utils import split_dfly_drafts_for_verify


class TestHy4DFlyVerify(unittest.TestCase):
    def test_hcu_installs_only_the_target_hook_without_registering_an_algorithm(self):
        registry = Mock()
        hook_type = SimpleNamespace(AFTER="after")
        with (
            patch.dict(
                sys.modules,
                {
                    "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
                    "sglang.srt.plugins.hook_registry": SimpleNamespace(
                        HookType=hook_type, HookRegistry=registry
                    ),
                    "sglang.srt.speculative.spec_info": SimpleNamespace(),
                },
            ),
            patch.object(hooks, "find_spec", return_value=object()),
        ):
            hooks.register_hooks()
        registry.register.assert_called_once_with(
            "hcu_sglang.models.hy4_flash.model.HYV4FlashForConditionalGeneration.__init__",
            hooks.attach_draft,
            hook_type.AFTER,
        )

    def test_no_hook_without_flash_target(self):
        with (
            patch.dict(
                sys.modules,
                {
                    "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
                    "sglang.srt.plugins.hook_registry": None,
                },
            ),
            patch.object(hooks, "find_spec", return_value=None),
        ):
            hooks.register_hooks()

    def test_embedded_draft_is_bound_once_and_shares_target_weights(self):
        draft, parse = Mock(), Mock()
        target = SimpleNamespace(
            config=object(),
            dfly=None,
            model=SimpleNamespace(embed_tokens=object()),
            lm_head=object(),
        )
        spec = SimpleNamespace(
            speculative_algorithm="DFLY", speculative_num_draft_tokens=6
        )
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": SimpleNamespace(get_spec=lambda: spec),
                "hcu_sglang.models.hy4_flash.config": SimpleNamespace(
                    parse_dfly_config=parse
                ),
                "hcu_sglang.models.hy4_dfly.draft": SimpleNamespace(
                    HYV4FlashDFly=draft
                ),
            },
        ):
            for _ in range(2):
                self.assertIsNone(
                    hooks.attach_draft(None, target, target.config, "quant")
                )
        parse.assert_called_once_with(target.config, 6)
        draft.assert_called_once_with(target.config, parse.return_value, "quant")
        draft.return_value.bind_target.assert_called_once_with(
            target.model.embed_tokens, target.lm_head
        )
        self.assertIs(target.dfly, draft.return_value)

    def test_other_algorithms_do_not_load_the_embedded_draft(self):
        spec = SimpleNamespace(speculative_algorithm="DFLASH")
        target = SimpleNamespace(dfly=None)
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": SimpleNamespace(get_spec=lambda: spec),
                "hcu_sglang.models.hy4_dfly.draft": None,
            },
        ):
            hooks.attach_draft(None, target, None)
        self.assertIsNone(target.dfly)

    def test_inactive_slots_remain_unacceptable_but_never_index_embeddings(self):
        candidates, ids = split_dfly_drafts_for_verify(
            bonus_tokens=torch.tensor([2, 4]),
            draft_tokens=torch.tensor([[9, -1], [8, 7]]),
        )
        self.assertEqual(candidates.tolist(), [[2, 9, -1], [4, 8, 7]])
        self.assertEqual(ids.tolist(), [2, 9, 0, 4, 8, 7])
