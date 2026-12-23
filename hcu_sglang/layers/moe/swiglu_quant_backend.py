# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools

from sglang.srt.environ import envs


def swiglu_quant_backend() -> str:
    value = envs.SGLANG_DSV41_SWIGLU_QUANT_BACKEND.get().strip().lower()
    if value not in ("lightop", "aiter"):
        raise ValueError(
            f"Invalid SGLANG_DSV41_SWIGLU_QUANT_BACKEND={value!r} (expected lightop or aiter)"
        )
    return value


@functools.cache
def _aiter_swiglu_ops():
    from aiter.ops.dsv4_swiglu_quant import (
        fuse_silu_mul_clamp_quant,
        fuse_silu_mul_clamp_quant_ep,
    )
    return fuse_silu_mul_clamp_quant, fuse_silu_mul_clamp_quant_ep


@functools.cache
def _lightop_swiglu_ops():
    try:
        from lightop.activation import fuse_silu_mul_clamp_quant
    except ImportError:
        from lightop import fuse_silu_mul_clamp_quant
    try:
        from lightop import fuse_silu_mul_clamp_quant_ep
    except ImportError:
        fuse_silu_mul_clamp_quant_ep = None
    return fuse_silu_mul_clamp_quant, fuse_silu_mul_clamp_quant_ep


def get_fuse_silu_mul_clamp_quant():
    if swiglu_quant_backend() == "aiter":
        return _aiter_swiglu_ops()[0]
    return _lightop_swiglu_ops()[0]


def get_fuse_silu_mul_clamp_quant_ep():
    if swiglu_quant_backend() == "aiter":
        return _aiter_swiglu_ops()[1]
    return _lightop_swiglu_ops()[1]
