from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False

_CPP_DECL = """
#include <torch/extension.h>
void launch_fused_waterfill_remap_pad(
    torch::Tensor topk_ids,
    c10::optional<torch::Tensor> topk_weights,
    torch::Tensor all_map,
    torch::Tensor num_valid,
    c10::optional<torch::Tensor> num_token_non_padded,
    bool zero_weights,
    int ep_size,
    int experts_per_rank,
    int source_rank
);
void launch_fused_striped_remap_pad(
    torch::Tensor topk_ids,
    c10::optional<torch::Tensor> topk_weights,
    torch::Tensor all_map,
    torch::Tensor num_valid,
    c10::optional<torch::Tensor> num_token_non_padded,
    bool zero_weights,
    int source_rank
);
"""

_HIP_SRC = r"""
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ int fast_div_epr(int x, float inv_epr, int epr) {
    int q = static_cast<int>(static_cast<float>(x) * inv_epr);
    if ((q + 1) * epr <= x) ++q;
    return q;
}

template <typename IdT, typename WeightT, bool HAS_PAD_MASK, bool ZERO_WEIGHTS, bool K_IS_8>
__global__ __launch_bounds__(256) void fused_waterfill_remap_pad_kernel(
    IdT* __restrict__ topk_ids,
    WeightT* __restrict__ topk_weights,
    const int32_t* __restrict__ all_map,
    const int32_t* __restrict__ num_valid,
    const int32_t* __restrict__ num_token_non_padded,
    int num_tokens,
    int k,
    int stride_im,
    int stride_ik,
    int stride_wm,
    int stride_wk,
    int all_map_stride0,
    int num_logical,
    int ep_size,
    int experts_per_rank,
    float inv_epr,
    int source_rank
) {
    constexpr int MAX_LOGICAL = 512;
    constexpr int MAX_REP = 128;
    constexpr int MAX_COPIES = 16;
    constexpr int MAX_EP = 64;
    constexpr int REG_CACHE = 8;

    __shared__ uint32_t s_lcnt[MAX_LOGICAL];
    __shared__ uint16_t s_rep_lids[MAX_REP];
    __shared__ uint8_t s_rep_nv[MAX_REP];
    __shared__ int8_t s_rep_ranks[MAX_REP][MAX_COPIES];
    __shared__ int16_t s_rep_pids[MAX_REP][MAX_COPIES];
    __shared__ uint16_t s_rep_slot[MAX_LOGICAL];
    __shared__ int16_t s_single_pid[MAX_LOGICAL];
    __shared__ uint32_t s_rep_num;
    __shared__ int32_t s_rank_load[MAX_EP];
    __shared__ int16_t s_alloc[MAX_REP][MAX_COPIES];
    __shared__ uint32_t s_emitted[MAX_REP];
    __shared__ int32_t s_wf_loads[MAX_COPIES];
    __shared__ int32_t s_wf_alloc[MAX_COPIES];

    const int tid = threadIdx.x;
    for (int i = tid; i < num_logical; i += 256) {
        s_lcnt[i] = 0;
        s_rep_slot[i] = 0xFFFF;
    }
    if (tid < ep_size) s_rank_load[tid] = 0;
    if (tid == 0) s_rep_num = 0;
    __syncthreads();

    const int valid_rows = HAS_PAD_MASK ? static_cast<int>(num_token_non_padded[0]) : num_tokens;
    const int total = K_IS_8 ? (num_tokens << 3) : (num_tokens * k);

    int16_t cached_lid[REG_CACHE];
    int step = 0;
    for (int idx = tid; idx < total; idx += 256, ++step) {
        int r = K_IS_8 ? (idx >> 3) : (idx / k);
        int c = K_IS_8 ? (idx & 7) : (idx - r * k);
        int16_t lid_val = -1;
        if (r < valid_rows) {
            int lid = static_cast<int>(topk_ids[r * stride_im + c * stride_ik]);
            lid_val = static_cast<int16_t>(lid);
            if (lid >= 0 && lid < num_logical) {
                atomicAdd(&s_lcnt[lid], 1u);
            }
        }
        if (step < REG_CACHE) {
            cached_lid[step] = lid_val;
        }
    }
    __syncthreads();

    for (int lid = tid; lid < num_logical; lid += 256) {
        uint32_t cnt = s_lcnt[lid];
        if (cnt == 0) continue;
        int nv = num_valid[lid];
        const int32_t* row_map = all_map + lid * all_map_stride0;
        int pid0 = row_map[0];
        // Overflow experts keep the single-replica sentinel. Count their
        // first replica's load before balancing the tracked experts.
        uint32_t slot = nv > 1 ? atomicAdd(&s_rep_num, 1u) : MAX_REP;
        if (slot >= MAX_REP) {
            s_single_pid[lid] = static_cast<int16_t>(pid0);
            int rk = fast_div_epr(pid0, inv_epr, experts_per_rank);
            if (rk >= 0 && rk < ep_size) {
                atomicAdd(&s_rank_load[rk], static_cast<int32_t>(cnt));
            }
        } else {
            int n = nv < MAX_COPIES ? nv : MAX_COPIES;
            s_rep_lids[slot] = static_cast<uint16_t>(lid);
            s_rep_nv[slot] = static_cast<uint8_t>(n);
            s_rep_slot[lid] = static_cast<uint16_t>(slot);
            s_emitted[slot] = 0;
            for (int j = 0; j < n; ++j) {
                int pid = row_map[j];
                s_rep_pids[slot][j] = static_cast<int16_t>(pid);
                s_rep_ranks[slot][j] = static_cast<int8_t>(fast_div_epr(pid, inv_epr, experts_per_rank));
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int nrep_active = static_cast<int>(s_rep_num);
        if (nrep_active > MAX_REP) nrep_active = MAX_REP;
        for (int s = 0; s < nrep_active; ++s) {
            int lid = static_cast<int>(s_rep_lids[s]);
            int cnt = static_cast<int>(s_lcnt[lid]);
            int n = static_cast<int>(s_rep_nv[s]);
            if (n == 2) {
                int r0 = static_cast<int>(s_rep_ranks[s][0]);
                int r1 = static_cast<int>(s_rep_ranks[s][1]);
                int l0 = (r0 >= 0 && r0 < ep_size) ? s_rank_load[r0] : 1000000000;
                int l1 = (r1 >= 0 && r1 < ep_size) ? s_rank_load[r1] : 1000000000;
                int diff = l1 - l0;
                int a0;
                if (diff >= cnt) {
                    a0 = cnt;
                } else if (diff <= -cnt) {
                    a0 = 0;
                } else {
                    a0 = (cnt + diff + (source_rank & 1)) >> 1;
                }
                int a1 = cnt - a0;
                s_alloc[s][0] = static_cast<int16_t>(a0);
                s_alloc[s][1] = static_cast<int16_t>(cnt);
                if (r0 >= 0 && r0 < ep_size) s_rank_load[r0] = l0 + a0;
                if (r1 >= 0 && r1 < ep_size) s_rank_load[r1] = l1 + a1;
            } else {
                for (int j = 0; j < n; ++j) {
                    int rk = static_cast<int>(s_rep_ranks[s][j]);
                    s_wf_loads[j] = (rk >= 0 && rk < ep_size) ? s_rank_load[rk] : 1000000000;
                }
                float level = 1e20f;
                for (int j = 0; j < n; ++j) {
                    int lj = s_wf_loads[j];
                    int le_sum = 0;
                    int le_cnt = 0;
                    for (int m = 0; m < n; ++m) {
                        int lm = s_wf_loads[m];
                        if (lm <= lj) {
                            le_sum += lm;
                            ++le_cnt;
                        }
                    }
                    float cand = static_cast<float>(le_sum + cnt) / static_cast<float>(le_cnt);
                    if (cand < level) level = cand;
                }
                int sum_a = 0;
                for (int j = 0; j < n; ++j) {
                    float raw = level - static_cast<float>(s_wf_loads[j]);
                    int a = raw > 0.0f ? static_cast<int>(raw) : 0;
                    s_wf_alloc[j] = a;
                    sum_a += a;
                }
                int rem = cnt - sum_a;
                if (rem > 0) {
                    for (int t = 0; t < n && rem > 0; ++t) {
                        int j = (t + source_rank) % n;
                        s_wf_alloc[j] += 1;
                        --rem;
                    }
                } else if (rem < 0) {
                    for (int t = 0; t < n && rem < 0; ++t) {
                        int j = (t + source_rank) % n;
                        if (s_wf_alloc[j] > 0) {
                            s_wf_alloc[j] -= 1;
                            ++rem;
                        }
                    }
                }
                int pref = 0;
                for (int j = 0; j < n; ++j) {
                    int a = s_wf_alloc[j];
                    pref += a;
                    s_alloc[s][j] = static_cast<int16_t>(pref);
                    int rk = static_cast<int>(s_rep_ranks[s][j]);
                    if (rk >= 0 && rk < ep_size && a > 0) {
                        s_rank_load[rk] += a;
                    }
                }
            }
        }
    }
    __syncthreads();

    step = 0;
    for (int idx = tid; idx < total; idx += 256, ++step) {
        int r = K_IS_8 ? (idx >> 3) : (idx / k);
        int c = K_IS_8 ? (idx & 7) : (idx - r * k);
        int i_off = r * stride_im + c * stride_ik;
        if (r < valid_rows) {
            int lid = (step < REG_CACHE) ? static_cast<int>(cached_lid[step]) : static_cast<int>(topk_ids[i_off]);
            if (lid >= 0 && lid < num_logical) {
                uint16_t slot = s_rep_slot[lid];
                int pid;
                if (slot == 0xFFFF) {
                    pid = static_cast<int>(s_single_pid[lid]);
                } else {
                    int n = static_cast<int>(s_rep_nv[slot]);
                    int pos = static_cast<int>(atomicAdd(&s_emitted[slot], 1u));
                    int pick = n - 1;
                    for (int j = 0; j < n - 1; ++j) {
                        if (pos < static_cast<int>(s_alloc[slot][j])) { pick = j; break; }
                    }
                    pid = static_cast<int>(s_rep_pids[slot][pick]);
                }
                topk_ids[i_off] = static_cast<IdT>(pid);
            }
        } else {
            if constexpr (HAS_PAD_MASK) topk_ids[i_off] = static_cast<IdT>(-1);
            if constexpr (ZERO_WEIGHTS) topk_weights[r * stride_wm + c * stride_wk] = static_cast<WeightT>(0);
        }
    }
}

template <typename IdT, typename WeightT, bool HAS_PAD_MASK, bool ZERO_WEIGHTS, bool K_IS_8>
__global__ __launch_bounds__(256) void fused_striped_remap_pad_kernel(
    IdT* __restrict__ topk_ids,
    WeightT* __restrict__ topk_weights,
    const int32_t* __restrict__ all_map,
    const int32_t* __restrict__ num_valid,
    const int32_t* __restrict__ num_token_non_padded,
    int num_tokens,
    int k,
    int stride_im,
    int stride_ik,
    int stride_wm,
    int stride_wk,
    int all_map_stride0,
    int num_logical,
    int source_rank
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = K_IS_8 ? (num_tokens << 3) : (num_tokens * k);
    if (idx >= total) return;

    const int valid_rows = HAS_PAD_MASK ? static_cast<int>(num_token_non_padded[0]) : num_tokens;
    const int r = K_IS_8 ? (idx >> 3) : (idx / k);
    const int c = K_IS_8 ? (idx & 7) : (idx - r * k);
    const int i_off = r * stride_im + c * stride_ik;
    if (r < valid_rows) {
        int lid = static_cast<int>(topk_ids[i_off]);
        if (lid >= 0 && lid < num_logical) {
            int nv = num_valid[lid];
            int col = (nv > 1) ? ((r + source_rank) % nv) : 0;
            topk_ids[i_off] = static_cast<IdT>(all_map[lid * all_map_stride0 + col]);
        }
    } else {
        if constexpr (HAS_PAD_MASK) topk_ids[i_off] = static_cast<IdT>(-1);
        if constexpr (ZERO_WEIGHTS) topk_weights[r * stride_wm + c * stride_wk] = static_cast<WeightT>(0);
    }
}

template <typename IdT, typename WeightT, bool K_IS_8>
void dispatch_wf_pad_flags(
    torch::Tensor& topk_ids,
    c10::optional<torch::Tensor>& topk_weights,
    torch::Tensor& all_map,
    torch::Tensor& num_valid,
    c10::optional<torch::Tensor>& num_token_non_padded,
    bool zero_weights,
    int ep_size,
    int experts_per_rank,
    int source_rank
) {
    auto stream = at::hip::getCurrentHIPStream().stream();
    int num_tokens = static_cast<int>(topk_ids.size(0));
    int k = static_cast<int>(topk_ids.size(1));
    int num_logical = static_cast<int>(num_valid.size(0));
    float inv_epr = 1.0f / static_cast<float>(experts_per_rank);
    const bool has_pad = num_token_non_padded.has_value();
    const bool do_zero = has_pad && zero_weights && topk_weights.has_value();
    auto* id_ptr = topk_ids.data_ptr<IdT>();
    auto* w_ptr = do_zero ? reinterpret_cast<WeightT*>(topk_weights->data_ptr()) : nullptr;
    auto* np_ptr = has_pad ? num_token_non_padded->data_ptr<int32_t>() : nullptr;
    int s_im = static_cast<int>(topk_ids.stride(0));
    int s_ik = static_cast<int>(topk_ids.stride(1));
    int s_wm = do_zero ? static_cast<int>(topk_weights->stride(0)) : 0;
    int s_wk = do_zero ? static_cast<int>(topk_weights->stride(1)) : 0;
    int am_s0 = static_cast<int>(all_map.stride(0));
    if (has_pad && do_zero) {
        hipLaunchKernelGGL((fused_waterfill_remap_pad_kernel<IdT, WeightT, true, true, K_IS_8>),
            dim3(1), dim3(256), 0, stream,
            id_ptr, w_ptr, all_map.data_ptr<int32_t>(), num_valid.data_ptr<int32_t>(), np_ptr,
            num_tokens, k, s_im, s_ik, s_wm, s_wk, am_s0, num_logical, ep_size, experts_per_rank, inv_epr, source_rank);
    } else if (has_pad) {
        hipLaunchKernelGGL((fused_waterfill_remap_pad_kernel<IdT, WeightT, true, false, K_IS_8>),
            dim3(1), dim3(256), 0, stream,
            id_ptr, w_ptr, all_map.data_ptr<int32_t>(), num_valid.data_ptr<int32_t>(), np_ptr,
            num_tokens, k, s_im, s_ik, s_wm, s_wk, am_s0, num_logical, ep_size, experts_per_rank, inv_epr, source_rank);
    } else {
        hipLaunchKernelGGL((fused_waterfill_remap_pad_kernel<IdT, WeightT, false, false, K_IS_8>),
            dim3(1), dim3(256), 0, stream,
            id_ptr, w_ptr, all_map.data_ptr<int32_t>(), num_valid.data_ptr<int32_t>(), np_ptr,
            num_tokens, k, s_im, s_ik, s_wm, s_wk, am_s0, num_logical, ep_size, experts_per_rank, inv_epr, source_rank);
    }
}

template <typename IdT, typename WeightT>
void dispatch_wf_k(
    torch::Tensor& topk_ids,
    c10::optional<torch::Tensor>& topk_weights,
    torch::Tensor& all_map,
    torch::Tensor& num_valid,
    c10::optional<torch::Tensor>& num_token_non_padded,
    bool zero_weights,
    int ep_size,
    int experts_per_rank,
    int source_rank
) {
    if (topk_ids.size(1) == 8) {
        dispatch_wf_pad_flags<IdT, WeightT, true>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, ep_size, experts_per_rank, source_rank);
    } else {
        dispatch_wf_pad_flags<IdT, WeightT, false>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, ep_size, experts_per_rank, source_rank);
    }
}

template <typename IdT>
void dispatch_wf_weight_dtype(
    torch::Tensor& topk_ids,
    c10::optional<torch::Tensor>& topk_weights,
    torch::Tensor& all_map,
    torch::Tensor& num_valid,
    c10::optional<torch::Tensor>& num_token_non_padded,
    bool zero_weights,
    int ep_size,
    int experts_per_rank,
    int source_rank
) {
    if (zero_weights && topk_weights.has_value()) {
        auto wt = topk_weights->scalar_type();
        if (wt == at::kBFloat16 || wt == at::kHalf) {
            dispatch_wf_k<IdT, uint16_t>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, true, ep_size, experts_per_rank, source_rank);
            return;
        }
    }
    dispatch_wf_k<IdT, float>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, ep_size, experts_per_rank, source_rank);
}

template <typename IdT, typename WeightT, bool K_IS_8>
void dispatch_st_pad_flags(
    torch::Tensor& topk_ids,
    c10::optional<torch::Tensor>& topk_weights,
    torch::Tensor& all_map,
    torch::Tensor& num_valid,
    c10::optional<torch::Tensor>& num_token_non_padded,
    bool zero_weights,
    int source_rank
) {
    auto stream = at::hip::getCurrentHIPStream().stream();
    int num_tokens = static_cast<int>(topk_ids.size(0));
    int k = static_cast<int>(topk_ids.size(1));
    int num_logical = static_cast<int>(num_valid.size(0));
    int total = num_tokens * k;
    int grid = (total + 255) >> 8;
    const bool has_pad = num_token_non_padded.has_value();
    const bool do_zero = has_pad && zero_weights && topk_weights.has_value();
    auto* id_ptr = topk_ids.data_ptr<IdT>();
    auto* w_ptr = do_zero ? reinterpret_cast<WeightT*>(topk_weights->data_ptr()) : nullptr;
    auto* np_ptr = has_pad ? num_token_non_padded->data_ptr<int32_t>() : nullptr;
    int s_im = static_cast<int>(topk_ids.stride(0));
    int s_ik = static_cast<int>(topk_ids.stride(1));
    int s_wm = do_zero ? static_cast<int>(topk_weights->stride(0)) : 0;
    int s_wk = do_zero ? static_cast<int>(topk_weights->stride(1)) : 0;
    int am_s0 = static_cast<int>(all_map.stride(0));
    if (has_pad && do_zero) {
        hipLaunchKernelGGL((fused_striped_remap_pad_kernel<IdT, WeightT, true, true, K_IS_8>),
            dim3(grid), dim3(256), 0, stream,
            id_ptr, w_ptr, all_map.data_ptr<int32_t>(), num_valid.data_ptr<int32_t>(), np_ptr,
            num_tokens, k, s_im, s_ik, s_wm, s_wk, am_s0, num_logical, source_rank);
    } else if (has_pad) {
        hipLaunchKernelGGL((fused_striped_remap_pad_kernel<IdT, WeightT, true, false, K_IS_8>),
            dim3(grid), dim3(256), 0, stream,
            id_ptr, w_ptr, all_map.data_ptr<int32_t>(), num_valid.data_ptr<int32_t>(), np_ptr,
            num_tokens, k, s_im, s_ik, s_wm, s_wk, am_s0, num_logical, source_rank);
    } else {
        hipLaunchKernelGGL((fused_striped_remap_pad_kernel<IdT, WeightT, false, false, K_IS_8>),
            dim3(grid), dim3(256), 0, stream,
            id_ptr, w_ptr, all_map.data_ptr<int32_t>(), num_valid.data_ptr<int32_t>(), np_ptr,
            num_tokens, k, s_im, s_ik, s_wm, s_wk, am_s0, num_logical, source_rank);
    }
}

template <typename IdT, typename WeightT>
void dispatch_st_k(
    torch::Tensor& topk_ids,
    c10::optional<torch::Tensor>& topk_weights,
    torch::Tensor& all_map,
    torch::Tensor& num_valid,
    c10::optional<torch::Tensor>& num_token_non_padded,
    bool zero_weights,
    int source_rank
) {
    if (topk_ids.size(1) == 8) {
        dispatch_st_pad_flags<IdT, WeightT, true>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, source_rank);
    } else {
        dispatch_st_pad_flags<IdT, WeightT, false>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, source_rank);
    }
}

template <typename IdT>
void dispatch_st_weight_dtype(
    torch::Tensor& topk_ids,
    c10::optional<torch::Tensor>& topk_weights,
    torch::Tensor& all_map,
    torch::Tensor& num_valid,
    c10::optional<torch::Tensor>& num_token_non_padded,
    bool zero_weights,
    int source_rank
) {
    if (zero_weights && topk_weights.has_value()) {
        auto wt = topk_weights->scalar_type();
        if (wt == at::kBFloat16 || wt == at::kHalf) {
            dispatch_st_k<IdT, uint16_t>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, true, source_rank);
            return;
        }
    }
    dispatch_st_k<IdT, float>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, source_rank);
}

} // namespace

void launch_fused_waterfill_remap_pad(
    torch::Tensor topk_ids,
    c10::optional<torch::Tensor> topk_weights,
    torch::Tensor all_map,
    torch::Tensor num_valid,
    c10::optional<torch::Tensor> num_token_non_padded,
    bool zero_weights,
    int ep_size,
    int experts_per_rank,
    int source_rank
) {
    if (topk_ids.scalar_type() == at::kLong) {
        dispatch_wf_weight_dtype<int64_t>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, ep_size, experts_per_rank, source_rank);
    } else {
        dispatch_wf_weight_dtype<int32_t>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, ep_size, experts_per_rank, source_rank);
    }
}

void launch_fused_striped_remap_pad(
    torch::Tensor topk_ids,
    c10::optional<torch::Tensor> topk_weights,
    torch::Tensor all_map,
    torch::Tensor num_valid,
    c10::optional<torch::Tensor> num_token_non_padded,
    bool zero_weights,
    int source_rank
) {
    if (topk_ids.scalar_type() == at::kLong) {
        dispatch_st_weight_dtype<int64_t>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, source_rank);
    } else {
        dispatch_st_weight_dtype<int32_t>(topk_ids, topk_weights, all_map, num_valid, num_token_non_padded, zero_weights, source_rank);
    }
}
"""


def _get_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="hcu_fused_waterfill_remap_pad_v3",
            cpp_sources=_CPP_DECL,
            cuda_sources=_HIP_SRC,
            functions=["launch_fused_waterfill_remap_pad", "launch_fused_striped_remap_pad"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        return _EXT
    except Exception as exc:
        _EXT_FAILED = True
        logger.warning("Failed to compile hcu_fused_waterfill_remap_pad_v3: %s", exc)
        return None


def fused_hip_waterfill_remap_and_pad(
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    all_physical_map: torch.Tensor,
    num_valid: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    *,
    zero_weights: bool,
    ep_size: int,
    num_physical_experts: int,
    source_rank: int = 0,
) -> bool:
    if (
        not topk_ids.is_cuda
        or topk_ids.ndim != 2
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not all_physical_map.is_cuda
        or all_physical_map.dtype != torch.int32
        or not num_valid.is_cuda
        or num_valid.dtype != torch.int32
    ):
        return False
    num_tokens, k = topk_ids.shape
    num_logical = int(num_valid.shape[0])
    if (
        num_tokens <= 0
        or k <= 0
        or num_logical <= 0
        or num_logical > 512
        or ep_size <= 0
        or ep_size > 64
        or num_physical_experts <= 0
        or num_physical_experts % ep_size != 0
    ):
        return False
    if num_token_non_padded is not None and (
        not num_token_non_padded.is_cuda or num_token_non_padded.dtype != torch.int32
    ):
        return False
    if zero_weights and topk_weights is not None and topk_weights.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        return False
    ext = _get_ext()
    if ext is None:
        return False
    experts_per_rank = num_physical_experts // ep_size
    ext.launch_fused_waterfill_remap_pad(
        topk_ids,
        topk_weights,
        all_physical_map,
        num_valid,
        num_token_non_padded,
        bool(zero_weights),
        int(ep_size),
        int(experts_per_rank),
        int(source_rank),
    )
    return True


def fused_hip_striped_remap_and_pad(
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    all_physical_map: torch.Tensor,
    num_valid: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    *,
    zero_weights: bool,
    source_rank: int = 0,
) -> bool:
    if (
        not topk_ids.is_cuda
        or topk_ids.ndim != 2
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not all_physical_map.is_cuda
        or all_physical_map.dtype != torch.int32
        or not num_valid.is_cuda
        or num_valid.dtype != torch.int32
    ):
        return False
    num_tokens, k = topk_ids.shape
    num_logical = int(num_valid.shape[0])
    if num_tokens <= 0 or k <= 0 or num_logical <= 0:
        return False
    if num_token_non_padded is not None and (
        not num_token_non_padded.is_cuda or num_token_non_padded.dtype != torch.int32
    ):
        return False
    if zero_weights and topk_weights is not None and topk_weights.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        return False
    ext = _get_ext()
    if ext is None:
        return False
    ext.launch_fused_striped_remap_pad(
        topk_ids,
        topk_weights,
        all_physical_map,
        num_valid,
        num_token_non_padded,
        bool(zero_weights),
        int(source_rank),
    )
    return True
