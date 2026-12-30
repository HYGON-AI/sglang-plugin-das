import logging

from functools import partial

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.environ import envs
from hcu_sglang.models.qwen.qwen38_hc import ordered_hc
from hcu_sglang.utils.detection import get_gcn_arch


_logged = False


@triton.jit
def _down_partial(X, W, P, M: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                  SPLITS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    m = tl.arange(0, 16)
    k = split * triton.cdiv(K, SPLITS * BK) * BK + tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for chunk in range(triton.cdiv(K, SPLITS * BK)):
        kk = k + chunk * BK
        x = tl.load(X + m[:, None] * K + kk[None, :],
                    (m[:, None] < M) & (kk[None, :] < K), 0)
        w = tl.load(W + n[:, None] * K + kk[None, :],
                    (n[:, None] < R) & (kk[None, :] < K), 0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(P + split * 16 * R + m[:, None] * R + n[None, :], acc,
             n[None, :] < R)


@triton.jit
def _reduce_silu(P, T, R: tl.constexpr, HC: tl.constexpr, SPLITS: tl.constexpr,
                 B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    s = tl.arange(0, SPLITS)
    partial = tl.load(P + s[:, None] * 16 * R + idx[None, :],
                      (s[:, None] < SPLITS) & (idx[None, :] < 16 * R), 0)
    value = tl.sum(partial, 0) / HC
    tl.store(T + idx, value * tl.sigmoid(value), idx < 16 * R)


@triton.jit
def _up_gate(X, T, W, Y, M: tl.constexpr, R: tl.constexpr, HC: tl.constexpr,
             HS: tl.constexpr, BJ: tl.constexpr, BR: tl.constexpr):
    m = tl.arange(0, 16)
    j = tl.program_id(0) * BJ + tl.arange(0, BJ)
    g = tl.arange(0, HC)
    n = tl.reshape(g[:, None] * HS + j[None, :], (HC * BJ,))
    nr = tl.reshape(tl.broadcast_to(j[None, :] < HS, (HC, BJ)), (HC * BJ,))
    r = tl.arange(0, BR)
    acc = tl.zeros((16, HC * BJ), tl.float32)
    for i in range(triton.cdiv(R, BR)):
        rr = i * BR + r
        t = tl.load(T + m[:, None] * R + rr[None, :], rr[None, :] < R, 0)
        w = tl.load(W + n[:, None] * R + rr[None, :],
                    nr[:, None] & (rr[None, :] < R), 0)
        acc = tl.dot(t, tl.trans(w), acc)
    gate = tl.sigmoid(tl.reshape(acc, (16, HC, BJ)))
    x = tl.load(X + m[:, None, None] * HC * HS + g[None, :, None] * HS + j[None, None, :],
                (m[:, None, None] < M) & (j[None, None, :] < HS), 0).to(tl.float32)
    y = tl.sum(gate * x, 1) / HC
    tl.store(Y + m[:, None] * HS + j[None, :], y,
             (m[:, None] < M) & (j[None, :] < HS))


def split_mix(x, down, up, hc, hs, splits=32, bn=32, bj=32):
    m, k = x.shape
    rank = down.shape[0]
    partial = torch.empty((splits, 16, rank), device=x.device, dtype=torch.float32)
    intermediate = torch.empty((16, rank), device=x.device, dtype=x.dtype)
    output = torch.empty((m, hs), device=x.device, dtype=x.dtype)
    _down_partial[(triton.cdiv(rank, bn), splits)](
        x, down, partial, m, k, rank, splits, bn, 512, num_warps=4)
    _reduce_silu[(triton.cdiv(16 * rank, 256),)](
        partial, intermediate, rank, hc, splits, 256, num_warps=4)
    _up_gate[(triton.cdiv(hs, bj),)](
        x, intermediate, up, output, m, rank, hc, hs, bj, 64, num_warps=4)
    return output


@triton.jit
def _ordered_silu(P, T, R: tl.constexpr, HC: tl.constexpr, PARTS: tl.constexpr,
                  B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    for block in tl.static_range(PARTS):
        acc += tl.load(P + block * 16 * R + idx)
    value = acc / HC
    tl.store(T + idx, value * tl.sigmoid(value))


def _ordered_mix(x, down, up, hc, hs):
    m, k = x.shape
    rank = down.shape[0]
    parts = k // 256
    partial = torch.empty((parts, 16, rank), device=x.device, dtype=torch.float32)
    intermediate = x.new_empty((16, rank))
    output = x.new_empty((m, hs))
    _down_partial[(rank // 32, parts)](
        x, down, partial, m, k, rank, parts, 32, 256, num_warps=4)
    _ordered_silu[(16 * rank // 64,)](partial, intermediate, rank, hc, parts, 64, num_warps=1)
    _up_gate[(hs // 32,)](
        x, intermediate, up, output, m, rank, hc, hs, 32, 64, num_warps=4)
    return output


def _hc_div_silu_kernel(x_ptr, out_ptr, n_elems, inv_hc, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_hc
    out = v * tl.sigmoid(v)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hc_sigmoid_mul_mean4_kernel(
    y_ptr,
    x_ptr,
    out_ptr,
    HS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < HS
    base = pid_m * (4 * HS) + d
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for c in tl.static_range(4):
        idx = base + c * HS
        yv = tl.load(y_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(yv) * xv
    acc = acc * 0.25
    tl.store(out_ptr + pid_m * HS + d, acc.to(out_ptr.dtype.element_ty), mask=mask)


def blas_mix(x, down, up):
    m, hs = x.shape[0], 2048
    h = F.linear(x, down)
    activated = torch.empty_like(h)
    n = h.numel()
    block = 256 if n <= 2048 else 1024
    _hc_div_silu_kernel[(triton.cdiv(n, block),)](
        h, activated, n, 0.25, BLOCK=block, num_warps=4
    )
    y = F.linear(activated, up)
    out = x.new_empty((m, hs))
    block = 256 if m <= 8 else 512
    _hc_sigmoid_mul_mean4_kernel[(m, triton.cdiv(hs, block))](
        y, x, out, HS=hs, BLOCK_D=block, num_warps=4
    )
    return out


def _supports_blas_mix(x, down, up, hc, hs):
    from sglang.kernels.ops.gemm.hc_mix import _deterministic_inference

    return (
        hc == 4 and hs == 2048 and x.is_cuda and x.dtype == torch.bfloat16
        and x.ndim == 2 and 0 < x.shape[0] <= 128 and x.shape[1] == 8192
        and down.shape == (256, 8192) and up.shape == (8192, 256)
        and down.dtype == up.dtype == x.dtype and down.device == up.device == x.device
        and x.is_contiguous() and down.is_contiguous() and up.is_contiguous()
        and get_gcn_arch(x.device.index).split(":", 1)[0] == "gfx938"
        and not _deterministic_inference()
    )


def _around_compute(original, hyper_input_normed, input_mix_weight_down, input_mix_weight_up, hc, hs):
    args = (hyper_input_normed, input_mix_weight_down, input_mix_weight_up)
    if _supports_blas_mix(*args, hc, hs):
        return blas_mix(*args)
    return original(*args, hc, hs)


def after_init(result, self, config, *args, **kwargs):
    if config.hc_count == 4 and config.hidden_size == 2048 and config.hc_lowrank == 256:
        self._mix_compute = partial(_around_compute, self._mix_compute)
    return result


def around_fused_hc_mix(original, hyper_input_normed, w_down, w_up, hc, hs):
    if envs.SGLANG_QWEN4_BLAS_HC_MIX.get() and _supports_blas_mix(
        hyper_input_normed, w_down, w_up, hc, hs
    ):
        return blas_mix(hyper_input_normed, w_down, w_up)
    split = envs.SGLANG_QWEN4_SPLIT_HC_MIX.get()
    if not split and not ordered_hc.get():
        return original(hyper_input_normed, w_down, w_up, hc, hs)
    x = hyper_input_normed
    if not (
        x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2
        and 0 < x.shape[0] <= 16 and x.shape[1] == 10240
        and hc == 4 and hs == 2560 and get_gcn_arch(x.device.index or 0).split(":", 1)[0] in ("gfx936", "gfx938")
        and w_down.shape == (320, 10240) and w_up.shape == (10240, 320)
        and w_down.dtype == w_up.dtype == x.dtype
        and w_down.device == w_up.device == x.device
        and x.is_contiguous() and w_down.is_contiguous() and w_up.is_contiguous()
    ):
        return original(hyper_input_normed, w_down, w_up, hc, hs)
    if not split:
        return _ordered_mix(x, w_down, w_up, hc, hs)
    global _logged
    output = split_mix(x, w_down, w_up, hc, hs)
    if not _logged:
        logging.getLogger(__name__).info("Qwen4 split HC mix active")
        _logged = True
    return output
