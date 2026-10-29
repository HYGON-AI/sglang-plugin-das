from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import logging
import os


logger = logging.getLogger(__name__)
_quant_cache = ContextVar("hcu_glm_quant_cache", default=None)


@lru_cache(maxsize=None)
def enabled(name, default=False):
    return os.environ.get("SGLANG_HCU_" + name, "1" if default else "0").lower() in ("1", "true")


@lru_cache(maxsize=None)
def operation(flag, name, default=False):
    if not enabled(flag, default):
        return None
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return None
    try:
        import hcu_ops
    except ImportError:
        return None
    return getattr(hcu_ops, name, None)


@contextmanager
def quant_scope():
    if not enabled("QUANT_REUSE") or _quant_cache.get() is not None:
        yield
        return
    token = _quant_cache.set({})
    try:
        yield
    finally:
        _quant_cache.reset(token)


def quantize_activation(original, x, scale, *, num_token_padding, use_per_token_if_dynamic):
    import torch

    cache = _quant_cache.get()
    if (cache is not None and scale is None and use_per_token_if_dynamic
        and x.dtype == torch.bfloat16 and not torch.compiler.is_compiling()):
        version = None if x.is_inference() else x._version
        key = (x.data_ptr(), x.shape, x.stride(), x.device, version, num_token_padding)
        if key not in cache:
            cache[key] = (x, original(
                x, None, num_token_padding=num_token_padding, use_per_token_if_dynamic=True
            ))
        return cache[key][1]
    return original(x, scale, num_token_padding=num_token_padding,
                    use_per_token_if_dynamic=use_per_token_if_dynamic)


def introduce_nn_layout(layer, min_n):
    import torch

    weight = layer.weight
    if (
        not getattr(layer, "_hcu_nn_checked", False)
        and weight.ndim == 2
        and weight.is_cuda
        and weight.dtype in (torch.bfloat16, torch.float16)
        and weight.is_contiguous()
        and weight.shape[0] >= min_n
        and not torch.cuda.is_current_stream_capturing()
    ):
        weight.data = weight.data.t().contiguous().t()
    layer._hcu_nn_checked = True


def around_unquantized_linear(original, method, layer, x, *args, **kwargs):
    if enabled("LINEAR_NN", True):
        introduce_nn_layout(layer, int(os.environ.get("SGLANG_HCU_LINEAR_NN_MIN_N", "1024")))
    return original(method, layer, x, *args, **kwargs)


def around_rms_norm(original, norm, x, residual=None, post_residual_addition=None, *args, **kwargs):
    import torch

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if (
        not args and not kwargs and post_residual_addition is None
        and (enabled("STRIDED_RMS") or getattr(norm, "_hcu_norm_quant", False))
        and not is_batch_invariant_mode_enabled()
        and not norm.cast_x_before_out_mul and norm.variance_size_override is None
        and not norm.fp32_residual and norm.override_orig_dtype is None
        and not torch.compiler.is_compiling()
        and x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16
    ):
        if (
            residual is None and enabled("STRIDED_RMS")
            and x.stride(-1) == 1 and x.shape[-1] in (512, 2048)
        ):
            from lightop import op

            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            op.rms_norm_opt(out, x, norm.weight.data, norm.variance_epsilon)
            return out
        if (
            residual is not None and getattr(norm, "_hcu_norm_quant", False)
            and 0 < x.shape[0] <= int(os.environ.get("SGLANG_HCU_NORM_QUANT_MAX_M", "4096"))
        ):
            supported = operation("NORM_QUANT", "norm_quant_supported")
            fused = operation("NORM_QUANT", "fused_add_rms_quant")
            stash = operation("NORM_QUANT", "norm_quant_stash_set")
            if supported and fused and stash and supported(x, residual, norm.weight.data):
                q, scale = fused(x, residual, norm.weight.data, norm.variance_epsilon)
                stash(x, q, scale)
                return x, residual
    return original(norm, x, residual, post_residual_addition, *args, **kwargs)


def after_sampler_init(result, sampler, *args, **kwargs):
    if not enabled("SAMPLER_WARMUP"):
        return result
    import torch
    from sglang.srt.layers import sampler as host

    if not torch.cuda.is_available():
        return result
    device = torch.device("cuda", torch.cuda.current_device())
    for attempt in range(3):
        try:
            with torch.random.fork_rng(devices=[device]):
                for rows in (1, 8):
                    probs = torch.softmax(torch.randn(rows, 155648, device=device) / 0.7, dim=-1)
                    torch.log(probs)
                    host.sampling_from_probs_torch(probs)
                    host.top_k_top_p_min_p_sampling_from_probs_torch(
                        probs,
                        torch.full((rows,), host.TOP_K_ALL, device=device, dtype=torch.int32),
                        torch.full((rows,), 0.95, device=device),
                        torch.zeros(rows, device=device),
                        False, None, None,
                    )
                    torch.argmax(probs, -1)
                torch.cuda.synchronize(device)
            return result
        except RuntimeError as error:
            if attempt == 2:
                raise
            logger.warning("HCU sampler warmup attempt %d failed: %s", attempt + 1, error)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, hook, kind in (
        ("sglang.srt.layers.layernorm.RMSNorm.forward_hip", around_rms_norm, HookType.AROUND),
        ("sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
         around_unquantized_linear, HookType.AROUND),
        ("sglang.srt.layers.sampler.Sampler.__init__", after_sampler_init, HookType.AFTER),
    ):
        HookRegistry.register(target, hook, kind)
