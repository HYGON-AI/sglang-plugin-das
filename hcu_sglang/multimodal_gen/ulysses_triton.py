# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _to_fp8(x):
    x = x.to(tl.float32)
    return tl.where(x > 448.0, 448.0, tl.where(x < -448.0, -448.0, x)).to(tl.float8e4nv)


@triton.jit
def _pack_kernel(
    Q, K, V, Dst, rows, n,
    qr, qh, kr, kh, vr, vh,
    LOCAL: tl.constexpr, DIM: tl.constexpr,
    START: tl.constexpr, COUNT: tl.constexpr, FP8: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    slot = offset // DIM
    rank_row = slot // COUNT
    row = rank_row % rows
    head = (rank_row // rows) * LOCAL + START + slot % COUNT
    col = offset % DIM
    mask = offset < n
    q = tl.load(Q + row * qr + head * qh + col, mask=mask, other=0)
    k = tl.load(K + row * kr + head * kh + col, mask=mask, other=0)
    v = tl.load(V + row * vr + head * vh + col, mask=mask, other=0)
    dst = Dst + slot * (3 * DIM) + col
    if FP8:
        q = _to_fp8(q)
        k = _to_fp8(k)
        v = _to_fp8(v)
    tl.store(dst, q, mask=mask)
    tl.store(dst + DIM, k, mask=mask)
    tl.store(dst + 2 * DIM, v, mask=mask)


def pack(q, k, v, world_size, start, count, *, fp8=False):
    rows, heads, dim = q.shape
    dtype = torch.float8_e4m3fn if fp8 else q.dtype
    dst = torch.empty((world_size, rows, count, 3 * dim), device=q.device, dtype=dtype)
    n = world_size * rows * count * dim
    _pack_kernel[(triton.cdiv(n, 1024),)](
        q, k, v, dst, rows, n,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        heads // world_size, dim, start, count, fp8, num_warps=4,
    )
    return dst


def pack_fp8(q, k, v, world_size, start, count):
    return pack(q, k, v, world_size, start, count, fp8=True)


@triton.jit
def _merge_kernel(First, Second, Out, rows, world_size,
                  FIRST: tl.constexpr, SECOND: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64)
    rank = slot // rows
    row = slot % rows
    i = tl.arange(0, BLOCK)
    first = tl.load(First + slot * FIRST + i, mask=i < FIRST, other=0)
    second = tl.load(Second + slot * SECOND + i, mask=i < SECOND, other=0)
    dst = Out + (row * world_size + rank) * (FIRST + SECOND)
    tl.store(dst + i, first, mask=i < FIRST)
    tl.store(dst + FIRST + i, second, mask=i < SECOND)


def merge(first, second):
    world_size, rows, n_first, dim = first.shape
    n_second = second.shape[2]
    block = triton.next_power_of_2(max(n_first, n_second) * dim)
    if block > 4096:
        return torch.cat((first.transpose(0, 1), second.transpose(0, 1)), dim=2).flatten(1, 2)
    out = first.new_empty(rows, world_size * (n_first + n_second), dim)
    _merge_kernel[(rows * world_size,)](
        first, second, out, rows, world_size, n_first * dim, n_second * dim, block, num_warps=4
    )
    return out
