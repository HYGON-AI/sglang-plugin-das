from contextvars import ContextVar
from functools import wraps

ordered_hc = ContextVar("qwen38_flash_ordered_hc", default=False)


def enabled(config):
    return (
        getattr(config, "qwen38_flash_ordered_hc", False) is True
        and getattr(config, "model_type", None) == "qwen4_exp_text"
        and getattr(config, "source_model_type", None) is None
        and getattr(config, "num_experts", None) == 512
        and getattr(config, "hidden_size", None) == 2560
        and getattr(config, "hc_count", None) == 4
        and getattr(config, "hc_lowrank", None) == 320
    )


def scope_ordered_hc(forward):
    @wraps(forward)
    def scoped(original, model, *args, **kwargs):
        requested = enabled(getattr(model, "config", None))
        if requested == ordered_hc.get():
            return forward(original, model, *args, **kwargs)
        token = ordered_hc.set(requested)
        try:
            return forward(original, model, *args, **kwargs)
        finally:
            ordered_hc.reset(token)

    return scoped
