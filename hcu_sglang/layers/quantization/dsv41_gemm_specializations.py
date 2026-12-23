# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

PANEL = {(192, 5120, 8192): (128, 1), (192, 4608, 5120): (16, 0), (192, 5120, 2304): (128, 0)}
SPLIT = {
    (192, 1792, 5120): (64, 128, 3, 8, 2, 0, 1, 1024, 4, 64),
    (160, 512, 5120): (32, 256, 6, 4, 1, 1, 2, 512, 2, 0),
}
ROUTE = {
    (192, 384, 5120): (64, 64, 128, 7, 4, 2, 0, 16, 2, 0, False, 1, 512, 1),
    (160, 128, 5120): (32, 64, 128, 14, 2, 1, 1, 16, 1, 0, True, 1, 256, 1),
    (192, 1024, 5120): (64, 128, 128, 5, 4, 1, 0, 16, 1, 0, True, 1, 1024, 4),
}


@triton.jit
def _dsv41_int8_panel_gemm_kernel(
    A,
    W,
    SX,
    SW,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    ORDER: tl.constexpr,
    PACK: tl.constexpr,
    PANEL: tl.constexpr,
):
    tl.static_assert(M % BM == 0 and N % BN == 0 and K % (BK * SK) == 0)
    p = tl.program_id(0)
    z = tl.program_id(1)
    if ORDER == 1:
        i, j = p % (M // BM), p // (M // BM)
    elif ORDER == 2:
        i, j = (p // 8) % (M // BM), p // (M // BM * 8) * 8 + p % 8
    else:
        i, j = p // (N // BN), p % (N // BN)
    rows = i * BM + tl.arange(0, BM)
    cols = j * BN + tl.arange(0, BN)
    r = z * BK + tl.arange(0, BK)
    a = A + rows[:, None] * K + r[None, :]
    tl.static_assert(SK == 1)
    w = (
        W
        + (cols[:, None] // PANEL) * PANEL * K
        + (r[None, :] // PACK) * PANEL * PACK
        + (cols[:, None] % PANEL) * PACK
        + r[None, :] % PACK
    )
    acc = tl.full((BM, BN), 0, tl.int32)
    for _ in range(K // BK):
        x = tl.load(a)
        v = tl.load(w)
        acc = tl.dot(x, tl.trans(v), acc, out_dtype=tl.int32)
        a += BK
        w += BK * PANEL
    sx, sw = tl.load(SX + rows), tl.load(SW + cols)
    tl.store(
        Y + rows[:, None] * N + cols[None, :], acc.to(tl.float32) * (sx[:, None] * sw[None, :])
    )


@triton.jit
def _dsv41_int8_splitk_gemm_kernel(
    A,
    W,
    T,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    ORDER: tl.constexpr,
    STRIPED: tl.constexpr,
    UNROLL: tl.constexpr,
    PACK: tl.constexpr,
    PAD: tl.constexpr,
):
    tl.static_assert(M % BM == 0 and N % BN == 0 and K % BK == 0)
    pid = tl.program_id(0)
    split = tl.program_id(1)
    if ORDER:
        i, j = pid % (M // BM), pid // (M // BM)
    else:
        i, j = pid // (N // BN), pid % (N // BN)
    rm = i * BM + tl.arange(0, BM)
    rn = j * BN + tl.arange(0, BN)
    CNT: tl.constexpr = K // (BK * SK)
    EXTRA: tl.constexpr = K // BK % SK
    STRIDE: tl.constexpr = SK * BK if STRIPED else BK
    start = split if STRIPED else split * CNT + tl.minimum(split, EXTRA)
    rk = start * BK + tl.arange(0, BK)
    a = A + rm[:, None] * K + rk[None, :]
    if PACK:
        tl.static_assert(BK % PACK == 0 and STRIDE % PACK == 0)
        b = (
            W
            + j * (K // PACK) * (BN * PACK + PAD)
            + (rn[None, :] % BN) * PACK
            + (rk[:, None] // PACK) * (BN * PACK + PAD)
            + rk[:, None] % PACK
        )
    else:
        b = W + rn[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0, tl.int32)
    for _ in tl.range(CNT, loop_unroll_factor=UNROLL):
        av = tl.load(a)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += STRIDE
        b += (STRIDE // PACK) * (BN * PACK + PAD) if PACK else STRIDE
    if EXTRA:
        if split < EXTRA:
            acc = tl.dot(tl.load(a), tl.load(b), acc, out_dtype=tl.int32)
    tl.store(T + (split * M + rm[:, None]) * N + rn[None, :], acc)


@triton.jit
def _dsv41_int8_splitk_reduce_bf16_kernel(
    X, XS, WS, Y, M: tl.constexpr, N: tl.constexpr, SK: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(X + i)
    for j in tl.static_range(1, SK):
        z += tl.load(X + j * M * N + i)
    a = tl.load(XS + i // N)
    b = tl.load(WS + i % N)
    tl.store(Y + i, z.to(tl.float32) * (a * b))


@triton.jit
def _dsv41_router_bf16_splitk_gemm_kernel(
    A,
    W,
    T,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    ORDER: tl.constexpr,
    STRIPED: tl.constexpr,
    UNROLL: tl.constexpr,
):
    tl.static_assert(M % BM == 0 and N % BN == 0 and K % BK == 0)
    pid = tl.program_id(0)
    split = tl.program_id(1)
    if ORDER:
        i, j = pid % (M // BM), pid // (M // BM)
    else:
        i, j = pid // (N // BN), pid % (N // BN)
    rm = i * BM + tl.arange(0, BM)
    rn = j * BN + tl.arange(0, BN)
    CNT: tl.constexpr = K // (BK * SK)
    EXTRA: tl.constexpr = K // BK % SK
    STRIDE: tl.constexpr = SK * BK if STRIPED else BK
    start = split if STRIPED else split * CNT + tl.minimum(split, EXTRA)
    rk = start * BK + tl.arange(0, BK)
    a = A + rm[:, None] * K + rk[None, :]
    b = W + rn[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for _ in tl.range(CNT, loop_unroll_factor=UNROLL):
        av = tl.load(a)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc)
        a += STRIDE
        b += STRIDE
    if EXTRA:
        if split < EXTRA:
            acc = tl.dot(tl.load(a), tl.load(b), acc)
    tl.store(T + (split * M + rm[:, None]) * N + rn[None, :], acc)


@triton.jit
def _dsv41_router_fp32_splitk_reduce_kernel(X, Y, MN: tl.constexpr, SK: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    result = tl.load(X + idx)
    for z in tl.static_range(1, SK):
        result += tl.load(X + z * MN + idx)
    tl.store(Y + idx, result)


def router(x, w, config):
    m, k = x.shape
    n = w.shape[0]
    bm, bn, bk, sk, warps, stages, order, mi, kp, we, striped, unroll, block, rw = config
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    tmp = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
    _dsv41_router_bf16_splitk_gemm_kernel[(m // bm * (n // bn), sk)](
        x,
        w,
        tmp,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        sk,
        order,
        striped,
        unroll,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=mi,
        kpack=kp,
        waves_per_eu=we,
    )
    _dsv41_router_fp32_splitk_reduce_kernel[(m * n // block,)](tmp, out, m * n, sk, block, num_warps=rw)
    return out


def _panel(w, panel, pack):
    try:
        version = w._version
    except RuntimeError:
        version = None
    key = (w.data_ptr(), version, w.shape, panel, pack)
    cached = getattr(w, "_dsv41_int8_weight_panel", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    n, k = w.shape
    tiled = w.view(n // panel, panel, k // pack, pack).transpose(1, 2).contiguous().view(n, k)
    w._dsv41_int8_weight_panel = (key, tiled)
    return tiled


def scaled(a, w, xs, ws):
    m, k = a.shape
    n = w.shape[0]
    shape = (m, n, k)
    if shape in PANEL:
        panel, order = PANEL[shape]
        packed = _panel(w, panel, 16)
        if packed is None:
            return None
        y = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
        _dsv41_int8_panel_gemm_kernel[(m // 64 * (n // 128), 1)](
            a,
            packed,
            xs,
            ws,
            y,
            m,
            n,
            k,
            64,
            128,
            128,
            1,
            order,
            16,
            panel,
            num_warps=4,
            num_stages=2,
            matrix_instr_nonkdim=16,
            kpack=2,
            waves_per_eu=2,
        )
        return y
    bm, bk, sk, nw, ns, order, unroll, block, rw, pack = SPLIT[shape]
    packed = _panel(w, 128, pack) if pack else w
    if packed is None:
        return None
    y = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    buf = torch.empty((sk, m, n), device=a.device, dtype=torch.int32)
    _dsv41_int8_splitk_gemm_kernel[(m // bm * (n // 128), sk)](
        a,
        packed,
        buf,
        m,
        n,
        k,
        bm,
        128,
        bk,
        sk,
        order,
        False,
        unroll,
        pack,
        0,
        num_warps=nw,
        num_stages=ns,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2 if pack else 0,
    )
    _dsv41_int8_splitk_reduce_bf16_kernel[(m * n // block,)](buf, xs, ws, y, m, n, sk, block, num_warps=rw)
    return y
