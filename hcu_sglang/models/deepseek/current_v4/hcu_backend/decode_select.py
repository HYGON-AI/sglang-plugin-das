from __future__ import annotations

import functools
import inspect
import logging
import os

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs


@functools.cache
def _backend():
    from . import lightop_indexer

    if (
        not lightop_indexer._is_hcu
        or not envs.SGLANG_HCU_DSV41_BF16_DEEPSELECT.get()
        or lightop_indexer._fp4_paged_logits_backend() != "deepgemm"
        or os.getenv("DG_FP4_PAGED_MQA_KERNEL", "auto").lower() == "bf8"
    ):
        return None
    dg = lightop_indexer._deepgemm_module()
    try:
        if "out_dtype" not in inspect.signature(getattr(dg, "paged_mqa_logits_fp4", None)).parameters:
            return None
    except (ValueError, TypeError):
        return None
    try:
        import deep_select
    except (ImportError, OSError):
        return None
    if not callable(getattr(deep_select, "get_stride_requirement", None)) or not callable(
        getattr(deep_select, "topk", None)
    ):
        return None
    os.environ.setdefault("DEEP_SELECT_SPLIT_MODE", "global_histogram")
    return deep_select


def eligible(page_indices, raw_indices):
    return (
        raw_indices is None
        and page_indices.shape[-1] == 512
        and page_indices.dtype == torch.int32
        and page_indices.stride(-1) == 1
        and _backend() is not None
    )


@triton.jit
def _ds41_select_to_slots(
    indices, lengths, pages, slots,
    index_stride, page_stride, slot_stride,
    PAGE_SIZE: tl.constexpr, K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, K)
    length = tl.load(lengths + row)
    idx = tl.load(indices + row * index_stride + offsets)
    idx = tl.where(length <= K, offsets, idx)
    valid = (idx >= 0) & (idx < length)
    page = tl.load(pages + row * page_stride + idx // PAGE_SIZE, mask=valid, other=-1)
    mapped = tl.where(valid & (page >= 0), page * PAGE_SIZE + idx % PAGE_SIZE, -1)
    tl.store(slots + row * slot_stride + offsets, mapped)


@functools.cache
def _log_selection(page_size, dtype, backend):
    logging.getLogger(__name__).info(
        "DSV4.1 DeepSelect TopK 512, scores=%s, page_size=%s, backend=%s",
        dtype, page_size, backend,
    )


def transform(scores, lengths, pages, slots, page_size):
    rows, width = scores.shape
    if not rows:
        return
    assert scores.dtype == torch.bfloat16
    assert pages.stride(1) == slots.stride(1) == 1
    assert slots.shape == (rows, 512) and slots.dtype == torch.int32
    assert pages.size(0) == rows == lengths.numel()
    backend = _backend()
    end = lengths.reshape(-1).to(torch.int32).contiguous()
    alignment = backend.get_stride_requirement()[0] // scores.element_size()
    if scores.stride(1) != 1 or scores.stride(0) % alignment or width < 512:
        pitch = triton.cdiv(max(width, 512), alignment) * alignment
        padded = scores.new_empty((rows, pitch))
        padded[:, :width].copy_(scores)
        scores = padded[:, :max(width, 512)]
    _, indices = backend.topk(
        scores, 512, end=end, sorted=False, sorted_index=False,
        indices_type=torch.int32, idx_oob_fill_value=-1, return_value=False,
    )
    _ds41_select_to_slots[(rows,)](
        indices, end, pages, slots, indices.stride(0), pages.stride(0),
        slots.stride(0), page_size, 512, num_warps=2,
    )
    _log_selection(page_size, scores.dtype, getattr(backend, "__file__", None))
