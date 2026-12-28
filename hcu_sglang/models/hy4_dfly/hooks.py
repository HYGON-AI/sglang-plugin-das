from __future__ import annotations

from importlib.util import find_spec


def attach_draft(result, self, config, quant_config=None, prefix=""):
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    if spec.speculative_algorithm != "DFLY" or self.dfly is not None:
        return result
    from hcu_sglang.models.hy4_flash.config import parse_dfly_config
    from hcu_sglang.models.hy4_dfly.draft import HYV4FlashDFly

    text = self.config
    draft = HYV4FlashDFly(
        text, parse_dfly_config(text, spec.speculative_num_draft_tokens), quant_config
    )
    draft.bind_target(self.model.embed_tokens, self.lm_head)
    self.dfly = draft
    return result


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu() or find_spec("hcu_sglang.models.hy4_flash") is None:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "hcu_sglang.models.hy4_flash.model.HYV4FlashForConditionalGeneration.__init__",
        attach_draft,
        HookType.AFTER,
    )
