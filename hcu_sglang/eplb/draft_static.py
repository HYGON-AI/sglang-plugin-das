# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

from hcu_sglang.eplb.placement import (
    compute_logical_to_rank_dispatch_physical_map,
)
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


def _build_full_logical_to_all_physical_map(
    p2l: torch.Tensor,
    num_logical: int,
) -> torch.Tensor:
    num_layers, num_physical = p2l.shape
    rows = [[[] for _ in range(num_logical)] for _ in range(num_layers)]
    p2l_list = p2l.cpu().tolist()
    max_len = 1
    for l_idx in range(num_layers):
        row = rows[l_idx]
        for pid, eid in enumerate(p2l_list[l_idx]):
            row[eid].append(pid)
        for lst in row:
            if len(lst) > max_len:
                max_len = len(lst)
    out = torch.full((num_layers, num_logical, max_len), -1, dtype=torch.int64)
    for l_idx in range(num_layers):
        for eid, lst in enumerate(rows[l_idx]):
            for j, pid in enumerate(lst):
                out[l_idx, eid, j] = pid
    return out


@functools.cache
def _load_draft_maps(map_path: str, ep_size: int, ep_rank: int):
    data = torch.load(map_path, map_location="cpu", weights_only=False)
    p2l = data["physical_to_logical_map"].to(torch.int64)
    num_layers, num_physical = p2l.shape
    num_logical = int(data.get("num_logical_experts", int(p2l.max().item()) + 1))
    l2a = _build_full_logical_to_all_physical_map(p2l, num_logical)
    num_valid = (l2a >= 0).sum(dim=-1)
    l2r = compute_logical_to_rank_dispatch_physical_map(
        l2a,
        ep_size=ep_size,
        num_physical_experts=num_physical,
        ep_rank=ep_rank,
    )
    logger.info(
        "Loaded draft static EPLB map %s: layers=%d logical=%d physical=%d ep=%d rank=%d policy=%s",
        map_path, num_layers, num_logical, num_physical, ep_size, ep_rank,
        os.environ.get("HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY", "default"),
    )
    return p2l, l2a, num_valid, l2r, num_physical


def maybe_attach_draft_eplb(experts_module, stage_id: int, device: Optional[torch.device] = None) -> bool:
    map_path = os.environ.get("HCU_PLUGIN_EP_DRAFT_MAP", "").strip()
    if not map_path:
        return False
    if not os.path.isfile(map_path):
        raise FileNotFoundError(f"HCU_PLUGIN_EP_DRAFT_MAP not found: {map_path}")
    parallel = get_parallel()
    ep_size = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    p2l, l2a, num_valid, l2r, num_physical = _load_draft_maps(map_path, ep_size, ep_rank)
    if stage_id < 0 or stage_id >= p2l.shape[0]:
        raise ValueError(f"draft stage_id {stage_id} out of range for map shape {tuple(p2l.shape)}")
    target_device = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    experts_module._draft_logical_to_all_physical_map = l2a[stage_id].cpu().tolist()
    experts_module._draft_dispatch_info = ExpertLocationDispatchInfo(
        ep_dispatch_algorithm="static",
        rank_invariant=False,
        partial_logical_to_rank_dispatch_physical_map=l2r[stage_id].to(device=target_device, dtype=torch.int32).contiguous(),
        partial_logical_to_all_physical_map=l2a[stage_id].to(device=target_device, dtype=torch.int32).contiguous(),
        partial_logical_to_all_physical_map_num_valid=num_valid[stage_id].to(device=target_device, dtype=torch.int32).contiguous(),
        num_physical_experts=num_physical,
    )
    return True
