# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .qsa_tuning import _device_arch


logger = logging.getLogger(__name__)


@triton.jit
def _paged_mqa_scores(
    Q, K, Pages, Lengths, Scores, inv_scale,
    q_row_stride: tl.constexpr, q_head_stride: tl.constexpr,
    k_page_stride: tl.constexpr, k_token_stride: tl.constexpr,
    page_row_stride: tl.constexpr, page_col_stride: tl.constexpr,
    length_stride: tl.constexpr, score_row_stride: tl.constexpr,
    key_width: tl.constexpr, page_size: tl.constexpr,
    heads: tl.constexpr, head_dim: tl.constexpr, min_scored_len: tl.constexpr,
    keys_per_tile: tl.constexpr,
):
    row = tl.program_id(0)
    first_tile = tl.program_id(1)
    length = tl.load(Lengths + row * length_stride)
    score_length = tl.minimum(length, key_width)
    if length > min_scored_len and first_tile * keys_per_tile < score_length:
        dim = tl.arange(0, head_dim)
        head = tl.arange(0, 16)
        q = tl.load(
            Q + row.to(tl.int64) * q_row_stride + dim[:, None] + head[None, :] * q_head_stride,
            head[None, :] < heads,
            0,
        )
        for tile in range(first_tile, tl.cdiv(score_length, keys_per_tile), tl.num_programs(1)):
            position = tile * keys_per_tile + tl.arange(0, keys_per_tile)
            valid = position < score_length
            page = tl.load(
                Pages + row.to(tl.int64) * page_row_stride + (position // page_size) * page_col_stride,
                valid,
                0,
            )
            key_base = tl.maximum(page, 0).to(tl.int64) * k_page_stride
            key_base += (position % page_size) * k_token_stride
            k = tl.load(K + key_base[:, None] + dim[None, :], valid[:, None], 0)
            scores = tl.dot(k, q, out_dtype=tl.float32)
            positive = tl.maximum(scores, 0.0, propagate_nan=tl.PropagateNan.ALL)
            scores = tl.where(head[None, :] < heads, positive, 0.0)
            logits = tl.sum(scores, axis=1) * inv_scale
            tl.store(Scores + row.to(tl.int64) * score_row_stride + position, logits, valid)


def _score(q, k_cache, page_table, context_lens, logits, score_scale, min_scored_len):
    rows, heads, head_dim = q.shape
    page_size = k_cache.shape[1]
    key_width = min(logits.shape[1], page_table.shape[1] * page_size)
    if rows == 0 or key_width == 0:
        return
    keys_per_tile = 64
    ctas_per_row = min(triton.cdiv(key_width, keys_per_tile), triton.cdiv(256, rows))
    _paged_mqa_scores[(rows, ctas_per_row)](
        q, k_cache, page_table, context_lens, logits,
        1.0 / (score_scale or math.sqrt(head_dim)),
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
        page_table.stride(0), page_table.stride(1), context_lens.stride(0), logits.stride(0),
        key_width, page_size, heads, head_dim, min_scored_len, keys_per_tile,
        num_warps=4,
    )


@lru_cache(maxsize=8)
def _log_active(device):
    logger.info("HCU QSA Triton BF16 paged decode MQA active on %s", device)


def around_decode_mqa(
    original, q, k_cache, page_table, context_lens, max_model_len, score_scale=None,
    *, min_scored_len=0,
):
    from sglang.srt.environ import envs

    if (
        envs.SGLANG_HCU_QSA_TRITON_DECODE_MQA.get()
        and min_scored_len == 512
        and torch.version.hip is not None
        and q.is_cuda
        and q.device == k_cache.device == page_table.device == context_lens.device
        and q.ndim == 3 and q.shape[1] in (4, 8, 16) and q.shape[2] == 128
        and k_cache.ndim == 4 and k_cache.shape[2:] == (1, 128)
        and k_cache.shape[1] in (8, 16, 32, 64)
        and q.dtype == k_cache.dtype == torch.bfloat16
        and q.stride(-1) == k_cache.stride(-1) == 1
        and page_table.ndim == 2 and page_table.shape[0] == q.shape[0]
        and context_lens.shape == (q.shape[0],)
        and page_table.dtype in (torch.int32, torch.int64)
        and context_lens.dtype in (torch.int32, torch.int64)
        and q.shape[0] and k_cache.shape[0] and page_table.shape[1]
        and page_table.shape[1] * k_cache.shape[1] >= max_model_len > 0
        and _device_arch(q.device) == "gfx938"
    ):
        logits = torch.empty((q.shape[0], max_model_len), dtype=torch.float32, device=q.device)
        _score(q, k_cache, page_table, context_lens, logits, score_scale, min_scored_len)
        _log_active(q.device)
        return logits

    return original(
        q, k_cache, page_table, context_lens, max_model_len, score_scale,
        min_scored_len=min_scored_len,
    )
