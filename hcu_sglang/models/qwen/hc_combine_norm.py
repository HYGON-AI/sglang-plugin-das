# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

BRANCHES = 4
HIDDEN = 2048
WIDTH = BRANCHES * HIDDEN


@triton.jit
def _hc_combine_norm(
    Block, Residual, Normed, Inject, Weight, Combined, Normalized,
    Epsilon: tl.constexpr, Hidden: tl.constexpr, Branches: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    width: tl.constexpr = Hidden * Branches
    gate_input = tl.arange(0, width)
    vector = tl.load(Normed + row * width + gate_input).to(tl.float32)
    inject_weight = tl.load(Inject + branch * width + gate_input).to(tl.float32)
    gate = 2.0 * tl.sigmoid(tl.sum(vector * inject_weight, 0) / Branches)

    column = tl.arange(0, Hidden)
    offset = row * width + branch * Hidden + column
    residual = tl.load(Residual + offset).to(tl.float32)
    block = tl.load(Block + row * Hidden + column).to(tl.float32)
    combined = tl.cast(residual + gate * block, tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Combined + offset, combined)

    values = combined.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(values * values, 0) / Hidden + Epsilon)
    weight = tl.load(Weight + branch * Hidden + column).to(tl.float32)
    output = tl.cast(values * inv_rms * (1.0 + weight), tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Normalized + offset, output)


def _valid_inputs(block, residual, normed, inject, weight, eps):
    rows = residual.shape[0] if residual.ndim == 2 else -1
    shapes = ((rows, HIDDEN), (rows, WIDTH), (rows, WIDTH), (BRANCHES, WIDTH), (WIDTH,))
    return (
        math.isfinite(eps) and eps > 0
        and all(tensor.shape == shape and tensor.is_contiguous()
                and tensor.device == residual.device and tensor.dtype == torch.bfloat16
                for tensor, shape in zip((block, residual, normed, inject, weight), shapes))
    )


def _validate(block, residual, normed, inject, weight, eps):
    if not _valid_inputs(block, residual, normed, inject, weight, eps):
        raise ValueError("expected contiguous shape and BF16 inputs on one device, with positive epsilon")
    return residual.shape[0]


def _launch(block, residual, normed, inject, weight, eps, warps):
    rows = residual.shape[0]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    if rows:
        _hc_combine_norm[(rows, BRANCHES)](
            block, residual, normed, inject, weight, combined, normalized,
            eps, HIDDEN, BRANCHES, num_warps=warps, enable_fp_fusion=False,
        )
    return combined, normalized


def fused(block, residual, normed, inject, weight, eps=1e-6, *, warps=4):
    _validate(block, residual, normed, inject, weight, eps)
    if not residual.is_cuda or torch.version.hip is None:
        raise ValueError("a gfx938 HIP device is required")
    arch = torch.cuda.get_device_properties(residual.device).gcnArchName.split(":")[0]
    if arch != "gfx938":
        raise ValueError(f"expected gfx938, got {arch}")
    with torch.cuda.device(residual.device):
        return _launch(block, residual, normed, inject, weight, eps, warps)



@lru_cache(maxsize=8)
def _log_active(device):
    logging.getLogger(__name__).info("Qwen4 HC combine + RMSNorm active on %s", device)


def around_combine_and_normalize(original, layer, block_output, residuals, next_norm):
    from sglang.srt.environ import envs
    from hcu_sglang.utils.detection import get_gcn_arch

    if envs.SGLANG_QWEN4_HC_COMBINE_NORM.get() and next_norm is not None:
        residual, normed, partials = residuals
        if (
            partials is None and layer.config.hc_per_branch_norm
            and layer.hc_count == BRANCHES and layer.hidden_size == HIDDEN
            and next_norm.group_size == HIDDEN and residual.is_cuda
            and residual.ndim == 2 and residual.shape[0] > 0
            and torch.version.hip is not None
            and get_gcn_arch(residual.device.index or 0).split(":")[0] == "gfx938"
        ):
            inputs = (block_output, residual, normed, layer.block_inject_weight.weight,
                      next_norm.weight, next_norm.variance_epsilon)
            if _valid_inputs(*inputs):
                with torch.cuda.device(residual.device):
                    outputs = _launch(*inputs, 4)
                _log_active(residual.device)
                return outputs
    return original(layer, block_output, residuals, next_norm)
