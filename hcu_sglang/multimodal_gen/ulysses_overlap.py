# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from collections import deque
from collections.abc import Callable

import torch
import torch.distributed as dist


def _wire_view(tensor):
    return tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor


class _Exchange:
    def __init__(self, src, group):
        self.src = src
        self.dst = torch.empty_like(src)
        self.work = dist.all_to_all_single(
            _wire_view(self.dst), _wire_view(src), group=group, async_op=True
        )

    def wait(self):
        self.work.wait()
        self.src = None
        return self.dst


def resolve_groups(heads: int, world_size: int, groups: int) -> int:
    if world_size <= 1 or heads % world_size:
        return 0
    if groups < 0:
        groups = 2
    return groups if 2 <= groups <= heads // world_size else 0


def head_groups(heads: int, world_size: int, groups: int) -> list[tuple[int, int]]:
    groups = resolve_groups(heads, world_size, groups)
    if not groups:
        return []
    local = heads // world_size
    edges = [i * local // groups for i in range(groups + 1)]
    return [(start, end - start) for start, end in zip(edges, edges[1:])]


def pack_qkv(q, k, v, world_size, start, count):
    if q.is_cuda and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1:
        from hcu_sglang.multimodal_gen.ulysses_triton import pack

        return pack(q, k, v, world_size, start, count)
    shards = (x.unflatten(1, (world_size, -1)).transpose(0, 1) for x in (q, k, v))
    return torch.cat([x[:, :, start:start + count] for x in shards], dim=-1)


def _merge(parts):
    if len(parts) == 2 and parts[0].is_cuda:
        from hcu_sglang.multimodal_gen.ulysses_triton import merge

        return merge(*parts)
    return torch.cat([x.transpose(0, 1) for x in parts], dim=2).flatten(1, 2)


def pipelined_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group: dist.ProcessGroup,
    attend: Callable,
    *,
    groups: int = 2,
    pack: Callable = pack_qkv,
) -> torch.Tensor:
    if (
        q.ndim != 3 or not q.numel()
        or not (q.shape == k.shape == v.shape)
        or not (q.dtype == k.dtype == v.dtype)
        or not (q.device == k.device == v.device)
    ):
        raise ValueError("Ulysses requires matching nonempty [tokens, heads, dim] QKV tensors")
    rows, heads, dim = q.shape
    world_size = dist.get_world_size(group)
    splits = head_groups(heads, world_size, groups)
    if not splits:
        raise ValueError("Ulysses needs equal rank shards with at least one head per group")

    inputs = deque(
        _Exchange(pack(q, k, v, world_size, start, count), group)
        for start, count in splits
    )
    outputs = []
    for _, count in splits:
        data = inputs.popleft().wait().flatten(0, 1)
        out = attend(*data.split(dim, dim=-1))
        if out.ndim != 3 or out.shape[:2] != (world_size * rows, count):
            raise ValueError("Grouped attention must preserve token and head counts")
        outputs.append(_Exchange(out.contiguous().view(world_size, rows, count, -1), group))
    return _merge([exchange.wait() for exchange in outputs])
