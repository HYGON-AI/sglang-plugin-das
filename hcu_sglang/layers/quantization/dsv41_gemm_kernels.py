import torch
import triton
import triton.language as tl


@triton.jit
def _dsv41_int8_scaled_gemm_kernel(
    A, B, S, T, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr, ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    z = tl.program_id(1)
    if ORDER:
        px = pid % tl.cdiv(M, BM)
        py = pid // tl.cdiv(M, BM)
    else:
        px = pid // (N // BN)
        py = pid % (N // BN)
    rm = px * BM + tl.arange(0, BM)
    rn = py * BN + tl.arange(0, BN)
    am = tl.where(rm < M, rm, 0)
    rk = z * BK + tl.arange(0, BK)
    pa = A + am[:, None] * K + rk[None, :]
    pb = B + rn[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(K // (BK * SK)):
        x = tl.load(pa)
        w = tl.load(pb)
        acc = tl.dot(x, w, acc, out_dtype=tl.int32)
        pa += SK * BK
        pb += SK * BK
    if SK == 1:
        sx = tl.load(S + am)
        sw = tl.load(T + rn)
        y = acc.to(tl.float32) * (sx[:, None] * sw[None, :])
        tl.store(Y + rm[:, None] * N + rn[None, :], y, mask=rm[:, None] < M)
    else:
        tl.store(Y + (z * M + rm[:, None]) * N + rn[None, :], acc, mask=rm[:, None] < M)


@triton.jit
def _dsv41_int8_splitk_reduce_scale_kernel(
    X, S, T, Y, M, N: tl.constexpr, SK: tl.constexpr, B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.int32)
    for j in tl.static_range(SK):
        acc += tl.load(X + j * M * N + i, mask=i < M * N, other=0)
    sx = tl.load(S + i // N, mask=i < M * N, other=0.0)
    sw = tl.load(T + i % N)
    tl.store(Y + i, acc.to(tl.float32) * (sx * sw), mask=i < M * N)


@triton.jit
def _dsv41_bf16_gemm_kernel(
    X, W, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, SK: tl.constexpr, ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    z = tl.program_id(1)
    if ORDER:
        px = pid % tl.cdiv(M, BM)
        py = pid // tl.cdiv(M, BM)
    else:
        px = pid // tl.cdiv(N, BN)
        py = pid % tl.cdiv(N, BN)
    rm = px * BM + tl.arange(0, BM)
    rn = py * BN + tl.arange(0, BN)
    rk = z * BK + tl.arange(0, BK)
    a = X + tl.where(rm < M, rm, 0)[:, None] * K + rk[None, :]
    b = W + tl.where(rn < N, rn, 0)[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // (BK * SK)):
        x = tl.load(a)
        w = tl.load(b)
        acc = tl.dot(x, w, acc, input_precision='ieee')
        a += SK * BK
        b += SK * BK
    tl.store(Y + (z * M + rm[:, None]) * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _dsv41_bf16_fp32_gemm_kernel(
    X, W, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, SK: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    rm = pid // (N // BN) * BM + tl.arange(0, BM)
    rn = pid % (N // BN) * BN + tl.arange(0, BN)
    rk = split * BK + tl.arange(0, BK)
    a = X + tl.where(rm < M, rm, 0)[:, None] * K + rk[None, :]
    b = W + rn[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // (BK * SK)):
        x = tl.load(a)
        w = tl.load(b)
        acc = tl.dot(x, w, acc)
        a += SK * BK
        b += SK * BK
    tl.store(Y + (split * M + rm[:, None]) * N + rn[None, :], acc, mask=rm[:, None] < M)


@triton.jit
def _dsv41_fp32_splitk_reduce_kernel(
    X, Y, M, N: tl.constexpr, SK: tl.constexpr, B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(SK):
        acc += tl.load(X + j * M * N + i, mask=i < M * N, other=0.0)
    tl.store(Y + i, acc, mask=i < M * N)


@triton.jit
def _dsv41_markov_int8_gemm_kernel(
    X, W, S, T, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    WIDTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) // (N // BN) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) % (N // BN) * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    x = X + rows[:, None] * K + r[None, :]
    offsets = cols // WIDTH * (K * WIDTH) + cols % WIDTH
    w = W + offsets[None, :] + r[:, None] * WIDTH
    acc = tl.full((BM, BN), 0, tl.int32)
    for _ in range(K // BK):
        a = tl.load(x, mask=rows[:, None] < M, other=0)
        acc = tl.dot(a, tl.load(w), acc, out_dtype=tl.int32)
        x += BK
        w += BK * WIDTH
    sx = tl.load(S + rows, mask=rows < M, other=0.0)
    sw = tl.load(T + cols)
    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        (acc.to(tl.float32) * sx[:, None]) * sw[None, :],
        mask=rows[:, None] < M,
    )


def markov(q, packed, xs, ws):
    m, _, k = q.shape
    n = ws.numel()
    out = torch.empty((m, 1, n), device=q.device, dtype=torch.bfloat16)
    bk, stages = (64, 1) if m == 32 else (32, 2)
    _dsv41_markov_int8_gemm_kernel[(n // 256, 1)](
        q, packed, xs, ws, out, m, n, k, 1280, 32, 256, bk,
        num_warps=4, num_stages=stages, matrix_instr_nonkdim=16,
        kpack=1, enable_fp_fusion=False,
    )
    return out


def _options(config):
    if len(config) == 7:
        return {}
    mi, kpack, waves = config[7:]
    return dict(matrix_instr_nonkdim=mi, kpack=kpack, waves_per_eu=waves)


def scaled_mm(x, w, xs, ws, config):
    m, k = x.shape
    n = w.shape[0]
    bm, bn, bk, split, warps, stages, order = config[:7]
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    tmp = out
    if split > 1:
        tmp = torch.empty((split, m, n), device=x.device, dtype=torch.int32)
    _dsv41_int8_scaled_gemm_kernel[(triton.cdiv(m, bm) * (n // bn), split)](
        x, w, xs, ws, tmp, m, n, k, bm, bn, bk, split, order,
        num_warps=warps, num_stages=stages, **_options(config),
    )
    if split > 1:
        _dsv41_int8_splitk_reduce_scale_kernel[(triton.cdiv(m * n, 256),)](
            tmp, xs, ws, out, m, n, split, 256, num_warps=2,
        )
    return out


def linear(x, w, config, *, fp32_output):
    m, k = x.shape
    n = w.shape[0]
    bm, bn, bk, split, warps, stages = config[:6]
    dtype = torch.float32 if fp32_output else torch.bfloat16
    out = torch.empty((m, n), device=x.device, dtype=dtype)
    tmp = out
    if split > 1:
        tmp = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), split)
    if fp32_output:
        _dsv41_bf16_fp32_gemm_kernel[grid](
            x, w, tmp, m, n, k, bm, bn, bk, split, num_warps=warps, num_stages=stages,
        )
    else:
        _dsv41_bf16_gemm_kernel[grid](
            x, w, tmp, m, n, k, bm, bn, bk, split, config[6],
            num_warps=warps, num_stages=stages, **_options(config),
        )
    if split > 1:
        _dsv41_fp32_splitk_reduce_kernel[(triton.cdiv(m * n, 128),)](
            tmp, out, m, n, split, 128, num_warps=1,
        )
    return out
