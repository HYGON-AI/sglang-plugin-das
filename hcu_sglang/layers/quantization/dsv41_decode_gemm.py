from functools import lru_cache

import torch
from sglang.srt.environ import envs

from .dsv41_gemm_configs import BF16, INT8, ROUTER


_warmed = set()


@lru_cache(maxsize=16)
def _supported(device):
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").partition(":")[0]
    return arch == "gfx938" and props.multi_processor_count in (64, 72)


def _enabled(x):
    return (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and envs.SGLANG_HCU_DSV41_DECODE_GEMM.get() == "hybrid"
        and not torch.is_autocast_enabled()
        and torch.cuda.current_device() == x.device.index
        and _supported(x.device)
    )


def _valid(tensor, device, dtype):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and tensor.data_ptr() % 16 == 0
    )


def _can_launch(key):
    return key in _warmed or not torch.cuda.is_current_stream_capturing()


def try_scaled_mm(x, w, xs, ws):
    if not _enabled(x) or x.ndim != 2 or w.ndim != 2 or w.shape[1] != x.shape[1]:
        return None
    m, k = x.shape
    n = w.shape[0]
    shape = (m, n, k)
    from . import dsv41_gemm_specializations as tuned

    specialized = shape in tuned.PANEL or shape in tuned.SPLIT
    config = INT8.get(shape)
    if not specialized and config is None:
        return None
    if not (_valid(x, x.device, torch.int8) and _valid(w, x.device, torch.int8)):
        return None
    if not (_valid(xs, x.device, torch.float32) and _valid(ws, x.device, torch.float32)):
        return None
    key = (x.device, "int8", m, n, k)
    if xs.numel() != m or ws.numel() != n or not _can_launch(key):
        return None
    from .dsv41_gemm_kernels import scaled_mm

    result = tuned.scaled(x, w, xs, ws) if specialized else scaled_mm(x, w, xs, ws, config)
    if result is None:
        return None
    _warmed.add(key)
    return result


def try_linear(x, w, *, fp32_output=False):
    if not _enabled(x) or x.ndim < 2 or w.ndim != 2 or x.shape[-1] != w.shape[1]:
        return None
    if fp32_output and x.ndim != 2:
        return None
    n, k = w.shape
    if k == 0:
        return None
    m = x.numel() // k
    config = (ROUTER if fp32_output else BF16).get((m, n, k))
    if config is None:
        return None
    if not (_valid(x, x.device, torch.bfloat16) and _valid(w, x.device, torch.bfloat16)):
        return None
    key = (x.device, "fp32" if fp32_output else "bf16", m, n, k)
    if not _can_launch(key):
        return None
    from . import dsv41_gemm_specializations as tuned
    from .dsv41_gemm_kernels import linear

    option = tuned.ROUTE.get((m, n, k)) if fp32_output else None
    result = (
        tuned.router(x, w, option)
        if option
        else linear(x.view(m, k), w, config, fp32_output=fp32_output)
    )
    _warmed.add(key)
    return result.view(*x.shape[:-1], n)


def try_markov(q, packed, xs, ws, layout):
    if not _enabled(q) or q.ndim != 3 or q.shape[0] not in (20, 32):
        return None
    m = q.shape[0]
    if q.shape != (m, 1, 256) or q.stride() != (256, 256, 1):
        return None
    if layout != (101, 1280, 327680, 256, False):
        return None
    if not (_valid(q, q.device, torch.int8) and _valid(packed, q.device, torch.int8)):
        return None
    if not (_valid(xs, q.device, torch.float32) and _valid(ws, q.device, torch.float32)):
        return None
    if packed.numel() != 129280 * 256 or xs.shape != (m, 1, 1) or ws.numel() != 129280:
        return None
    key = (q.device, "markov", m, 129280, 256)
    if not _can_launch(key):
        return None
    from .dsv41_gemm_kernels import markov

    result = markov(q, packed, xs, ws)
    _warmed.add(key)
    return result
