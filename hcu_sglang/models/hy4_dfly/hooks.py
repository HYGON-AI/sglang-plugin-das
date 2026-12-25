from __future__ import annotations

from importlib.util import find_spec


def resolve_settings(cfg):
    width = cfg.speculative_num_draft_tokens
    width = 6 if width is None else int(width)
    if width < 2:
        raise ValueError("DFLY requires at least two verify tokens")
    if cfg.speculative_draft_model_path:
        raise ValueError("DFLY uses the embedded HY4 Flash draft")
    cfg.speculative_eagle_topk = 1
    cfg.speculative_num_steps = 1
    cfg.speculative_num_draft_tokens = width
    cfg.enable_mixed_chunk = False
    if cfg.max_running_requests is None:
        cfg.max_running_requests = 48


def _worker(server_args):
    from hcu_sglang.models.hy4_dfly.worker import DFlyWorkerV2

    return DFlyWorkerV2


def attach_draft(result, self, config, quant_config=None, prefix=""):
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    if spec.speculative_algorithm != "DFLY":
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


def around_charge(original, kvc):
    if getattr(kvc.spec_algorithm, "name", None) == "DFLY":
        return False
    return original(kvc)


def around_capture(original, *, spec_algorithm, **kwargs):
    if getattr(spec_algorithm, "name", None) == "DFLY":
        return None
    return original(spec_algorithm=spec_algorithm, **kwargs)


def register_algorithm(api, base):
    class DFlyAlgorithm(base):
        def is_dflash_family(self):
            return True

        def supports_target_verify_for_draft(self):
            return True

        def supports_prefill_shared_read_done(self):
            return True

        def has_draft_kv(self):
            return False

        def handle_server_args(self, server_args):
            resolve_settings(server_args)

    api.register("DFLY", supports_overlap=True, spec_class=DFlyAlgorithm)(_worker)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu() or find_spec("hcu_sglang.models.hy4_flash") is None:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.speculative.spec_info import CustomSpecAlgo, SpeculativeAlgorithm

    register_algorithm(SpeculativeAlgorithm, CustomSpecAlgo)
    HookRegistry.register(
        "hcu_sglang.models.hy4_flash.model.HYV4FlashForConditionalGeneration.__init__",
        attach_draft,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.pool_configurator._charges_dflash_draft_kv_per_token",
        around_charge,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.pool_configurator.dflash_draft_kv_follows_target_swa",
        around_charge,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state._resolve_dflash_aux_hidden_state",
        around_capture,
        HookType.AROUND,
    )
