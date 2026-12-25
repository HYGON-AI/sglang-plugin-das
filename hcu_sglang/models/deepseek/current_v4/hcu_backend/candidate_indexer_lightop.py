"""The two-level low-ratio decode indexer on LightOp (HCU).

Same protocol and numerics contract as ``DeepGemmCandidateIndexer``:

* publish (candidate-source layer): dense paged logits, the layer's own plain
  top-k, and, on a side stream, the candidate block table -- the
  ``topk_blocks`` best blocks of 8 by block maximum, the newest block always
  kept, ascending, as pool slots / 8.
* select (consumer layers): logits of the published blocks only, then the
  top-k over the sparse row.

The sparse logits need no separate kernel: ``phys_blocks`` is a block table at
block size 8, so the dense LightOp kernel scores column ``j`` of the sparse row
at pool slot ``phys_blocks[b, j // 8] * 8 + j % 8``, and the plain paged top-k
maps its picks back through the same table.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import os
import torch
import triton
import triton.language as tl
from hcu_sglang.models.deepseek.current_v4.hcu_backend import decode_select, lightop_indexer
from hcu_sglang.models.deepseek.current_v4.hcu_backend.topk import (
    topk_transform_paged,
    topk_transform_paged_v2,
)


def _use_fast_candidate_topk() -> bool:
    from sglang.srt.environ import envs
    return envs.SGLANG_HCU_FAST_CANDIDATE_TOPK.get()


@triton.jit
def _hcu_block_max_vec_kernel(
    logits_ptr,
    seq_lens_ptr,
    block_max_ptr,
    nblocks_ptr,
    valid_lens_ptr,
    stride_lr,
    stride_br,
    topk_blocks: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_ELEMS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    r = tl.program_id(0)
    sp = tl.program_id(1)
    slen = tl.load(seq_lens_ptr + r)
    nb = (slen + BLOCK_SIZE - 1) // BLOCK_SIZE
    if sp == 0:
        tl.store(nblocks_ptr + r, nb)
        kept = tl.minimum(nb, topk_blocks)
        last_len = slen - (nb - 1) * BLOCK_SIZE
        vlen = tl.where(slen > 0, (kept - 1) * BLOCK_SIZE + last_len, 0)
        tl.store(valid_lens_ptr + r, vlen)

    TILE_BLOCKS: tl.constexpr = TILE_ELEMS // BLOCK_SIZE
    total_tiles = (nb + TILE_BLOCKS - 1) // TILE_BLOCKS
    row_l = logits_ptr + r * stride_lr
    row_b = block_max_ptr + r * stride_br
    offs_1d = tl.arange(0, TILE_ELEMS)
    offs_b = tl.arange(0, TILE_BLOCKS)

    for t in range(sp, total_tiles, NUM_SPLITS):
        e_base = t * TILE_ELEMS
        b_base = t * TILE_BLOCKS
        if e_base + TILE_ELEMS <= slen:
            vals = tl.load(row_l + e_base + offs_1d)
        else:
            vals = tl.load(
                row_l + e_base + offs_1d,
                mask=(e_base + offs_1d) < slen,
                other=-float("inf"),
            )
        bmax = tl.max(tl.reshape(vals, (TILE_BLOCKS, BLOCK_SIZE)), axis=1)
        b_idx = b_base + offs_b
        bmax = tl.where(b_idx == nb - 1, float("inf"), bmax)
        if b_base + TILE_BLOCKS <= nb:
            tl.store(row_b + b_idx, bmax)
        else:
            tl.store(row_b + b_idx, bmax, mask=b_idx < nb)


@triton.jit
def _hcu_sort_and_map_blocks_kernel(
    raw_blks_ptr,
    nblocks_ptr,
    page_table_ptr,
    phys_blocks_ptr,
    stride_pt,
    BLOCKS_PER_PAGE: tl.constexpr,
    K: tl.constexpr,
):
    r = tl.program_id(0)
    nb = tl.load(nblocks_ptr + r)
    kept = tl.minimum(nb, K)
    k_offs = tl.arange(0, K)
    raw = tl.load(raw_blks_ptr + r * K + k_offs)
    key = tl.where(raw >= 0, raw, 0x7FFFFFFF)
    s = tl.sort(key)
    valid = k_offs < kept
    blk = tl.where(valid, s, 0)
    page_idx = blk // BLOCKS_PER_PAGE
    blk_in_page = blk % BLOCKS_PER_PAGE
    phys_page = tl.load(
        page_table_ptr + r * stride_pt + page_idx, mask=valid, other=0
    )
    phys_blk = tl.where(valid, phys_page * BLOCKS_PER_PAGE + blk_in_page, 0)
    tl.store(phys_blocks_ptr + r * K + k_offs, phys_blk)


def _fast_candidate_block_table(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    topk_blocks: int,
    block_size: int,
    topk_plan: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = logits.shape
    max_nblocks = (width + block_size - 1) // block_size
    stride_b = ((max_nblocks + 3) // 4) * 4
    block_max = torch.empty((rows, stride_b), dtype=torch.float32, device=logits.device)
    nblocks = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    valid_lens = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    _hcu_block_max_vec_kernel[(rows, 2)](
        logits,
        seq_lens,
        block_max,
        nblocks,
        valid_lens,
        logits.stride(0),
        block_max.stride(0),
        topk_blocks=topk_blocks,
        BLOCK_SIZE=block_size,
        TILE_ELEMS=2048,
        NUM_SPLITS=2,
        num_warps=4,
    )
    raw_blks = torch.empty((rows, topk_blocks), dtype=torch.int32, device=logits.device)
    topk_transform_paged_v2(
        block_max[:, :max_nblocks], nblocks, None, raw_blks, 1, topk_plan
    )
    phys_blocks = torch.empty(
        (rows, topk_blocks), dtype=torch.int32, device=logits.device
    )
    _hcu_sort_and_map_blocks_kernel[(rows,)](
        raw_blks,
        nblocks,
        page_table,
        phys_blocks,
        page_table.stride(0),
        BLOCKS_PER_PAGE=page_size // block_size,
        K=topk_blocks,
        num_warps=8,
    )
    return phys_blocks, valid_lens
from hcu_sglang.models.deepseek.current_v4.hcu_backend.candidate_indexer import CandidateMetadata, IndexerInputs, get_candidate_stream
from hcu_sglang.models.deepseek.current_v4.hcu_backend.indexer import deep_gemm_fp4_paged_mqa_logits

@dataclass
class LightopBlockTable(CandidateMetadata):
    phys_blocks: torch.Tensor
    valid_lens: torch.Tensor
    schedule: Optional[torch.Tensor]
    logical_blocks: Optional[torch.Tensor] = None

def _int32_lens(seq_lens: torch.Tensor) -> torch.Tensor:
    seq_lens = seq_lens.reshape(-1)
    if seq_lens.dtype != torch.int32:
        seq_lens = seq_lens.to(torch.int32)
    return seq_lens.contiguous()

class LightopCandidateIndexer:

    def __init__(self, topk_blocks: int, block_size: int):
        if block_size not in lightop_indexer.SUPPORTED_CANDIDATE_BLOCK_SIZES:
            raise ValueError(f'LightOp candidate block sizes are {lightop_indexer.SUPPORTED_CANDIDATE_BLOCK_SIZES}, got {block_size}')
        self.topk_blocks = topk_blocks
        self.block_size = block_size
        self.alt_stream = get_candidate_stream()

    def publish_decode(self, inputs: IndexerInputs, page_indices: torch.Tensor, raw_indices: Optional[torch.Tensor]=None) -> LightopBlockTable:
        metadata = inputs.metadata
        seq_lens = _int32_lens(metadata.compressed_seq_lens)
        if inputs.native_int8:
            logits = lightop_indexer.paged_mqa_logits_int8(
                inputs.q_fp4, inputs.k_cache, inputs.weights, seq_lens,
                metadata.page_table, metadata.max_compressed_seq_len, metadata.compressed_page_size,
            )
        else:
            use_deep_select = (
                self.topk_blocks == 2048
                and self._can_use_fast_blocks(metadata, seq_lens.numel())
                and decode_select.eligible(page_indices, raw_indices)
            )
            logits = deep_gemm_fp4_paged_mqa_logits(
                (inputs.q_fp4, inputs.q_sf), inputs.k_cache, inputs.weights,
                seq_lens, metadata.page_table, metadata.deep_gemm_metadata,
                metadata.max_compressed_seq_len, table_block_size=metadata.compressed_page_size,
                rows_per_request=metadata.rows_per_request, bf16=use_deep_select,
            )
        main_stream = torch.cuda.current_stream()
        producer_ready = torch.cuda.Event()
        producer_ready.record(main_stream)
        logits.record_stream(self.alt_stream)
        self._dense_topk(logits, seq_lens, metadata, page_indices, raw_indices)
        with torch.cuda.stream(self.alt_stream):
            self.alt_stream.wait_event(producer_ready)
            table = self._block_table(
                logits, seq_lens, metadata, need_raw_indices=raw_indices is not None,
                native_int8=inputs.native_int8,
            )
            for t in (table.phys_blocks, table.valid_lens, table.schedule, table.logical_blocks):
                if t is not None:
                    t.record_stream(main_stream)
            join = torch.cuda.Event()
            join.record(self.alt_stream)
        main_stream.wait_event(join)
        return table

    @staticmethod
    def _dense_topk(logits, seq_lens, metadata, page_indices, raw_indices) -> None:
        if logits.dtype == torch.bfloat16:
            return decode_select.transform(
                logits, seq_lens, metadata.page_table, page_indices, metadata.compressed_page_size,
            )
        if (
            _use_fast_candidate_topk()
            and metadata.use_topk_v2
            and logits.dtype == torch.float32
            and logits.stride(0) % 4 == 0
            and metadata.topk_metadata.ndim == 2
            and metadata.topk_metadata.shape[0] == logits.shape[0] + 1
        ):
            topk_transform_paged_v2(
                logits,
                seq_lens,
                metadata.page_table,
                page_indices,
                metadata.compressed_page_size,
                metadata.topk_metadata,
                raw_indices,
            )
            return
        topk_transform_paged(logits, seq_lens, metadata.page_table, page_indices, metadata.compressed_page_size, raw_indices)

    def _can_use_fast_blocks(self, metadata, rows: int) -> bool:
        return (
            _use_fast_candidate_topk()
            and metadata.use_topk_v2
            and self.block_size == 8
            and (self.topk_blocks & (self.topk_blocks - 1)) == 0
            and self.topk_blocks <= 2048
            and metadata.compressed_page_size % self.block_size == 0
            and metadata.topk_metadata.ndim == 2
            and metadata.topk_metadata.shape[0] == rows + 1
        )

    def _block_table(self, logits: torch.Tensor, seq_lens: torch.Tensor, metadata, need_raw_indices=False, native_int8=False) -> LightopBlockTable:
        page_table = metadata.page_table
        if need_raw_indices:
            assert metadata.compressed_page_size % self.block_size == 0
            page_table = torch.arange(page_table.shape[1], dtype=page_table.dtype, device=page_table.device).repeat(page_table.shape[0], 1)
        if (
            not need_raw_indices
            and logits.dtype in (torch.float32, torch.bfloat16)
            and self._can_use_fast_blocks(metadata, logits.shape[0])
        ):
            phys_blocks, valid_lens = _fast_candidate_block_table(
                logits,
                seq_lens,
                page_table,
                metadata.compressed_page_size,
                self.topk_blocks,
                self.block_size,
                metadata.topk_metadata,
            )
        else:
            (phys_blocks, valid_lens) = lightop_indexer.candidate_block_table(logits, seq_lens, page_table, metadata.compressed_page_size, self.topk_blocks, self.block_size)
        logical_blocks = None
        if need_raw_indices:
            kept = torch.arange(self.topk_blocks, device=logits.device)[None, :] * self.block_size < valid_lens[:, None]
            logical_blocks = torch.where(kept, phys_blocks, -1)
            starts = logical_blocks.clamp_min(0).long() * self.block_size
            page_size = metadata.compressed_page_size
            slots = metadata.page_table.gather(1, starts // page_size) * page_size + starts % page_size
            phys_blocks = torch.where(kept, slots // self.block_size, -1).to(torch.int32)
        schedule = None
        if not native_int8 and lightop_indexer.schedule_rows_supported(valid_lens.numel()):
            schedule = lightop_indexer.get_paged_mqa_logits_schedule(valid_lens)
        return LightopBlockTable(phys_blocks=phys_blocks, valid_lens=valid_lens, schedule=schedule, logical_blocks=logical_blocks)

    def select_decode(self, candidate_metadata: LightopBlockTable, inputs: IndexerInputs, page_indices: torch.Tensor, raw_indices: Optional[torch.Tensor]=None) -> None:
        table = candidate_metadata
        assert isinstance(table, LightopBlockTable), type(table)
        if raw_indices is not None:
            assert table.logical_blocks is not None, "HiSparse requires logical candidate blocks"
        if inputs.native_int8:
            from lightop.attention import sparse_paged_mqa_logits

            logits = sparse_paged_mqa_logits(
                inputs.q_fp4, inputs.k_cache, inputs.weights, table.valid_lens,
                table.phys_blocks, self.topk_blocks * self.block_size, is_prefill=False,
                table_block_size=self.block_size, clean_logits=False,
            )
        else:
            use_deep_select = decode_select.eligible(page_indices, raw_indices)
            logits = lightop_indexer.paged_mqa_logits_fp4(
                (inputs.q_fp4, inputs.q_sf), inputs.k_cache, inputs.weights,
                table.valid_lens, table.phys_blocks, table.schedule,
                self.topk_blocks * self.block_size, table_block_size=self.block_size,
                bf16=use_deep_select,
            )
            if use_deep_select:
                return decode_select.transform(
                    logits, table.valid_lens, table.phys_blocks, page_indices, self.block_size,
                )
        if (
            _use_fast_candidate_topk()
            and inputs.metadata.use_topk_v2
            and logits.dtype == torch.float32
            and logits.stride(0) % 4 == 0
            and inputs.metadata.topk_metadata.ndim == 2
            and inputs.metadata.topk_metadata.shape[0] == logits.shape[0] + 1
        ):
            topk_transform_paged_v2(
                logits,
                table.valid_lens,
                table.phys_blocks,
                page_indices,
                self.block_size,
                inputs.metadata.topk_metadata,
                raw_indices,
            )
        else:
            topk_transform_paged(logits, table.valid_lens, table.phys_blocks, page_indices, self.block_size, raw_indices)
        if raw_indices is not None:
            compact = raw_indices.long()
            blocks = table.logical_blocks.gather(1, compact.clamp_min(0) // self.block_size)
            logical = blocks * self.block_size + compact % self.block_size
            raw_indices.copy_(torch.where(compact >= 0, logical, -1))
