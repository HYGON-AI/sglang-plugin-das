"""QSA fused token selection for the paged decode modes.

Upstream ``QSAIndexer.select_decode_tokens`` builds the sparse selection with
three launches and a high-bandwidth-memory round trip between each: the paged
MQA score kernel, the top-k block selector and the Triton index expander.

HCU FlashAttention exposes ``qsa_paged_select_tokens_func``, which scores the
paged compressed keys, takes the top-k compressed groups, expands them to
request-relative token positions and appends the visible unfinished group inside
one function. Its result keeps the upstream contract: int32
``[rows, token_topk + compress_ratio - 1]``, request-relative positions, ``-1``
in unused slots, ascending order inside a block.

Two consequences shape this hook:

1. The fused result only promises ``-1`` in *unused* slots, not that every valid
   entry precedes the padding. ``qwen_sparse_kv_extraction_compact_triton``
   packs each row into ``[cu_k[b], cu_k[b+1])`` from a valid count, so it needs
   prefix-packed rows and would mis-gather a holed result. The HCU FA paged
   sparse attention masks negative entries wherever they sit and keeps
   duplicates, so it consumes the fused result unchanged. The hook therefore
   only engages when decode is configured for ``native-paged``.
2. Deferred block expansion exists purely to postpone the third launch until
   the attention backend. The fused selector already returns expanded token
   positions, so it supersedes ``defer_expansion`` instead of honoring it.

Prefill is untouched: ``select_prefill_tokens`` scores a packed ragged key
layout through ``qsa_mqa_prefill`` rather than the compressed page table, so the
paged selector does not apply.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_activated = False


def _is_hcu_gfx936(tensor) -> bool:
    from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

    if not is_hcu():
        return False
    device_index = getattr(getattr(tensor, "device", None), "index", None)
    return get_gcn_arch(device_index or 0).split(":", 1)[0] == "gfx936"


def eligible(indexer, q, compressed_cache, compressed_page_table,
             compressed_lengths, query_positions, sequence_lengths,
             max_model_len: int) -> bool:
    """Whether the fused selector reproduces this call's contract.

    Every rejection keeps the caller on the upstream chain, so an unsupported
    pool, dtype or shape costs the fast path only, never correctness.
    """
    import torch
    from sglang.srt.environ import envs

    if envs.SGLANG_HCU_QSA_DECODE_IMPL.get() != "native-paged":
        return False
    if not getattr(q, "is_cuda", False) or q.dim() != 3 or q.shape[0] == 0:
        return False
    if q.dtype != torch.bfloat16 or compressed_cache.dtype != torch.bfloat16:
        return False
    if indexer.compress_ratio < 2 or indexer.token_topk % indexer.compress_ratio:
        return False
    if indexer.index_kv_heads != 1:
        return False
    if q.shape[1] < indexer.index_n_heads or q.shape[2] != indexer.index_head_dim:
        return False
    if compressed_cache.dim() != 4 or compressed_cache.shape[2] != 1:
        return False
    if compressed_cache.shape[3] != indexer.index_head_dim:
        return False
    rows = q.shape[0]
    if compressed_page_table.dim() != 2 or compressed_page_table.shape[0] != rows:
        return False
    if compressed_lengths.numel() != rows:
        return False
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        return False
    if max_model_len < indexer.token_topk:
        return False
    return _is_hcu_gfx936(q)


def select(indexer, q, compressed_cache, compressed_page_table,
           query_positions, sequence_lengths):
    """Run the fused selector and validate the returned contract."""
    import torch
    from flash_attn.flash_attn_interface import qsa_paged_select_tokens_func

    rows = q.shape[0]
    ratio = indexer.compress_ratio
    width = indexer.token_topk + ratio - 1
    token_to_req = torch.arange(rows, dtype=torch.int32, device=q.device)
    selected = qsa_paged_select_tokens_func(
        q[:, :indexer.index_n_heads].contiguous(),
        compressed_cache,
        compressed_page_table,
        token_to_req,
        query_positions.to(device=q.device, dtype=torch.int64).contiguous(),
        sequence_lengths.to(device=q.device, dtype=torch.int32).contiguous(),
        indexer.token_topk,
        ratio,
    )
    if (selected.dtype != torch.int32 or selected.dim() != 2
            or tuple(selected.shape) != (rows, width)):
        raise RuntimeError(
            "QSA fused select returned an unexpected contract: "
            f"dtype={selected.dtype} shape={tuple(selected.shape)}, "
            f"expected int32 {(rows, width)}"
        )
    global _activated
    if not _activated:
        logger.info(
            "Qwen4 QSA fused paged selection active: Q=%s, KV=%s, topk=%s, ratio=%s",
            tuple(q.shape), tuple(compressed_cache.shape),
            indexer.token_topk, ratio)
        _activated = True
    return selected


def around_select_decode_tokens(
    original,
    indexer,
    q,
    compressed_cache,
    compressed_page_table,
    compressed_lengths,
    max_model_len,
    query_positions,
    sequence_lengths,
    defer_expansion: bool = False,
):
    from sglang.srt.environ import envs

    def delegate():
        return original(
            indexer, q, compressed_cache, compressed_page_table,
            compressed_lengths, max_model_len, query_positions,
            sequence_lengths, defer_expansion=defer_expansion,
        )

    if not envs.SGLANG_HCU_QSA_FUSED_SELECT.get():
        return delegate()
    if not eligible(
        indexer, q, compressed_cache, compressed_page_table,
        compressed_lengths, query_positions, sequence_lengths, max_model_len,
    ):
        return delegate()
    return select(indexer, q, compressed_cache, compressed_page_table,
                  query_positions, sequence_lengths)
