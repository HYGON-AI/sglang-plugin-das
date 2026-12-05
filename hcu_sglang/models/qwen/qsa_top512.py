# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
from functools import lru_cache

import torch

from hcu_sglang.utils.detection import get_gcn_arch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _provider():
    try:
        from lightop.fuse_topk_transform import topk_transform_ragged_v2
    except ImportError:
        logger.warning("Qwen4 LightOp prefill Top512 provider unavailable")
        return None
    return topk_transform_ragged_v2


@lru_cache(maxsize=8)
def _log_active(device):
    logger.info("Qwen4 QSA LightOp prefill Top512 active on %s", device)


def around_prefill_topk(original, logits, row_starts, row_ends, topk):
    from sglang.srt.environ import envs

    if (
        envs.SGLANG_QWEN4_LIGHTOP_PREFILL_TOP512.get()
        and topk == 512 and logits.is_cuda and torch.version.hip is not None
        and logits.ndim == 2 and logits.dtype == torch.float32
        and logits.shape[0] >= 512 and logits.shape[1] >= 512
        and logits.stride(1) == 1 and logits.stride(0) >= logits.shape[1]
        and row_starts.shape == row_ends.shape == (logits.shape[0],)
        and row_starts.device == row_ends.device == logits.device
        and row_starts.dtype in (torch.int64, torch.int32)
        and row_ends.dtype in (torch.int64, torch.int32)
        and get_gcn_arch(logits.device.index or 0).split(":")[0] == "gfx938"
    ):
        with torch.cuda.device(logits.device):
            provider = None if torch.cuda.is_current_stream_capturing() else _provider()
            if provider is not None:
                starts = row_starts.to(torch.int32).contiguous()
                lengths = (row_ends - row_starts).to(torch.int32).contiguous()
                output = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
                provider(logits, lengths, out_offsets=torch.zeros_like(starts),
                         out_indices=output, row_starts=starts)
                _log_active(logits.device)
                return output
    return original(logits, row_starts, row_ends, topk)
