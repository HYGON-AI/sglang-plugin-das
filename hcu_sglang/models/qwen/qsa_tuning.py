"""QSA prefill 调优与 HIP 平台守卫。

两部分：
1. row_chunk_size / around_row_chunk_size —— logits 预算切分（原有逻辑）。
2. around_mqa_prefill —— key 分段 + HIP 上的 TileLang 守卫（见下）。

关于 TileLang 守卫
------------------
上游 sglang 的 `qsa_mqa_prefill` 在不同版本里对 HIP 的处理不一致：

- 0.5.18（如 dtk2604 镜像）带守卫，注释写明原因：
    # HIP: TileLang QSA MQA has been observed to VMFault during warmup
    # Prefer the Torch reference until the HIP TileLang path is stable.
    if q.is_cuda and HAS_TILELANG and not is_hip():
  HIP 上走 torch_qsa_mqa_prefill。

- 0.5.22（如 dtk2610 镜像）守卫被去掉了，变成：
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(...)
  而该 TileLang kernel 的 shared memory 需求是
    q_shared  = block_q * heads * head_dim * 2B
    k_shared  = block_n * head_dim * 2B   × num_stages(3)
  合计 80 KiB，超过设备 shared_memory_per_block = 64 KiB，
  hipModuleLaunchKernel 直接返回 invalid argument，prefill 首次请求即崩。

因此这里在 HIP 上主动改走 torch 参考实现，不依赖上游是否带守卫：
对已带守卫的版本是幂等无操作（它本来就不进 TileLang），
对缺失守卫的版本修复崩溃。
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache


logger = logging.getLogger(__name__)


def row_chunk_size(budget_mib, rows, keys, heads, original):
    if budget_mib == 0:
        return original(rows, keys, heads)
    if not 1 <= budget_mib <= 2048:
        raise ValueError('QSA prefill logits budget must be 0 or 1..2048 MiB')
    if rows <= 0 or keys <= 0:
        return original(rows, keys, heads)
    if heads <= 0:
        raise ValueError('QSA query head count must be positive')
    block_q = max(1, 128 // heads)
    padded_rows = max(block_q, budget_mib * 1024 * 1024 // (keys * 4))
    padded_rows = max(block_q, padded_rows // block_q * block_q)
    return min(rows, padded_rows)


def around_row_chunk_size(original, rows, keys, heads):
    from sglang.srt.environ import envs
    return row_chunk_size(envs.SGLANG_HCU_QSA_PREFILL_LOGITS_MIB.get(),
                          rows, keys, heads, original)


def _hip_torch_fallback(q, k, row_starts, row_ends, score_scale):
    """HIP 上绕过 TileLang，直接走上游 torch 参考实现。

    返回 None 表示不适用（非 HIP、或该 sglang 版本没有 torch 参考实现、
    或 torch 路径不可用），调用方应回落到 original。
    """
    try:
        from sglang.srt.utils import is_hip
    except Exception:
        return None
    if not is_hip():
        return None
    try:
        from sglang.srt.layers.attention.qsa.mqa import torch_qsa_mqa_prefill
    except Exception:
        return None
    try:
        return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    except Exception:
        # torch 路径也不可用时交回上游，让它自己报错，避免掩盖真实问题。
        return None


@lru_cache(maxsize=1)
def _boltops_prefill():
    try:
        from boltops.mqa_logits import tilelang_qsa_mqa_prefill
    except ModuleNotFoundError as exc:
        if exc.name not in {"boltops", "boltops.mqa_logits"}:
            raise
        logger.warning("HCU QSA BoltOps MQA is unavailable; retaining the baseline")
        return None
    return tilelang_qsa_mqa_prefill


@lru_cache(maxsize=8)
def _device_arch(device):
    import torch

    return torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]


@lru_cache(maxsize=8)
def _log_boltops_active(device):
    logger.info("HCU QSA BoltOps BF16 MQA prefill active on %s (gfx938)", device)


@lru_cache(maxsize=1)
def _lightop_mqa_logits():
    from lightop.gemmopt import mqa_logits

    return mqa_logits


@lru_cache(maxsize=8)
def _log_lightop_active(device):
    logger.info("HCU QSA LightOp BF16 MQA prefill active on %s (gfx938)", device)


def _lightop_prefill(q, k, row_starts, row_ends, score_scale):
    import torch

    mqa_logits = _lightop_mqa_logits()
    q = q.contiguous()
    k = k[:, 0, :].contiguous()
    # A contiguous view may still start at an unaligned storage offset.
    if q.data_ptr() % 16:
        q = q.clone()
    if k.data_ptr() % 16:
        k = k.clone()

    # QSA applies the same scale to every head after rectifying its score.
    weights = torch.full(
        (q.shape[0], q.shape[1]),
        1.0 / (score_scale or math.sqrt(128)),
        dtype=torch.float32,
        device=q.device,
    )
    return mqa_logits(
        q,
        k,
        weights,
        row_starts.to(torch.int32).contiguous(),
        row_ends.to(torch.int32).contiguous(),
        clean_logit=True,
    )


def around_mqa_prefill(original, q, k, row_starts, row_ends, score_scale=None):
    import torch
    from sglang.srt.environ import envs

    impl = envs.SGLANG_HCU_QSA_PREFILL_MQA_IMPL.get()
    if impl not in ("split-key", "boltops", "lightop"):
        raise ValueError("HCU QSA prefill MQA implementation must be split-key, boltops, or lightop")
    key_span = envs.SGLANG_HCU_QSA_PREFILL_KEY_SPAN.get()
    if key_span not in (0, 1024, 2048, 4096, 8192):
        raise ValueError('QSA prefill key span must be 0, 1024, 2048, 4096 or 8192')

    if (
        (key_span != 0 or impl in ("boltops", "lightop"))
        and q.is_cuda and k.device == q.device
        and q.dtype == k.dtype == torch.bfloat16
        and q.ndim == k.ndim == 3
        and q.shape[1:] == (4, 128) and k.shape[1:] == (1, 128)
        and k.shape[0] >= 8192
        and row_starts.device == row_ends.device == q.device
        and row_starts.ndim == row_ends.ndim == 1
        and row_starts.numel() == row_ends.numel() == q.shape[0]
    ):
        if (
            impl in ("boltops", "lightop")
            and torch.version.hip is not None
            and q.shape[0] >= (512 if impl == "boltops" else 1)
            and _device_arch(q.device) == "gfx938"
        ):
            with torch.cuda.device(q.device):
                if not torch.cuda.is_current_stream_capturing():
                    if impl == "lightop":
                        result = _lightop_prefill(q, k, row_starts, row_ends, score_scale)
                        _log_lightop_active(q.device)
                        return result

                    kernel = _boltops_prefill()
                    if kernel is not None:
                        result = kernel(
                            q.contiguous(), k.contiguous(),
                            row_starts.to(torch.int32).contiguous(),
                            row_ends.to(torch.int32).contiguous(),
                            score_scale,
                        )
                        _log_boltops_active(q.device)
                        return result
        if key_span != 0:
            from hcu_sglang.models.qwen.qsa_mqa_split_key import prefill

            return prefill(q, k, row_starts, row_ends, score_scale, key_span=key_span)

    # 2) HIP 守卫：key_span 未命中的形状会落到上游 tilelang 分支，
    #    而该分支在 HIP 上 smem 超限。改走 torch 参考实现。
    fallback = _hip_torch_fallback(q, k, row_starts, row_ends, score_scale)
    if fallback is not None:
        return fallback

    return original(q, k, row_starts, row_ends, score_scale)

