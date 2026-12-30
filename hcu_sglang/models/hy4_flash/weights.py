from __future__ import annotations
from contextvars import ContextVar
import re
from typing import Optional

_allowed_experts = ContextVar("hy4_flash_experts", default=None)


def hy4_flash_expert_range(num_experts, ep_size, ep_rank, moe) -> Optional[range]:
    """Skip remote experts only for a known contiguous EP placement."""
    if (
        not num_experts
        or num_experts < 0
        or ep_size <= 1
        or num_experts % ep_size
        or not 0 <= ep_rank < ep_size
        or moe.enable_eplb
        or moe.ep_num_redundant_experts
        or moe.init_expert_location != "trivial"
    ):
        return None
    width = num_experts // ep_size
    return range(ep_rank * width, (ep_rank + 1) * width)


def _local_expert_key(name: str, expert_range: Optional[range]) -> bool:
    if expert_range is None:
        return True
    match = re.search(r"\.mlp\.experts\.([0-9]+)\.", name)
    return match is None or int(match[1]) in expert_range


def around_iterator(original, self, source, *args, **kwargs):
    config = getattr(source, "model_config", None)
    if getattr(getattr(config, "hf_config", None), "model_type", None) != "hy_v4_flash":
        return original(self, source, *args, **kwargs)
    from sglang.srt.runtime_context import get_parallel, get_exec

    parallel = get_parallel()
    experts = hy4_flash_expert_range(
        getattr(config.hf_text_config, "n_routed_experts", 0),
        parallel.moe_ep_size,
        parallel.moe_ep_rank,
        get_exec().moe,
    )
    token = _allowed_experts.set(experts)
    try:
        return original(self, source, *args, **kwargs)
    finally:
        _allowed_experts.reset(token)


def around_safetensors(
    original,
    hf_weights_files,
    disable_mmap=False,
    prefetch=False,
    prefetch_num_threads=4,
    drop_cache_after_load=False,
):
    experts = _allowed_experts.get()
    if experts is None or disable_mmap or prefetch or drop_cache_after_load:
        return original(
            hf_weights_files,
            disable_mmap=disable_mmap,
            prefetch=prefetch,
            prefetch_num_threads=prefetch_num_threads,
            drop_cache_after_load=drop_cache_after_load,
        )
    return _local_tensors(hf_weights_files, experts)


def _local_tensors(files, experts):
    from safetensors import safe_open

    for path in files:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if _local_expert_key(name, experts):
                    yield name, shard.get_tensor(name)


def around_buffered(
    original,
    hf_weights_files,
    max_workers,
    disable_mmap=False,
    prefetch=False,
    prefetch_num_threads=4,
    drop_cache_after_load=False,
    max_inflight_bytes=None,
    **kwargs,
):
    experts = _allowed_experts.get()
    # The bounded-window path only honours the arguments it was written for.
    # sglang v1.0.1 added max_inflight_bytes to the upstream loader, and any
    # later keyword has the same problem: the hook used to raise TypeError on
    # the whole model load. Those calls now go to the upstream loader instead
    # of silently dropping the bound.
    if experts is None or disable_mmap or max_inflight_bytes is not None or kwargs:
        passthrough = dict(
            disable_mmap=disable_mmap,
            prefetch=prefetch,
            prefetch_num_threads=prefetch_num_threads,
            drop_cache_after_load=drop_cache_after_load,
            **kwargs,
        )
        if max_inflight_bytes is not None:
            # Only forwarded when set: older trees reject the keyword outright.
            passthrough["max_inflight_bytes"] = max_inflight_bytes
        return original(hf_weights_files, max_workers, **passthrough)
    return _buffered(
        hf_weights_files,
        experts,
        max_workers,
        prefetch,
        prefetch_num_threads,
        drop_cache_after_load,
    )


def _buffered(files, experts, max_workers, prefetch, threads, drop_cache):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice
    from sglang.srt.model_loader import weight_utils

    def load(path):
        return dict(_local_tensors([path], experts))

    handle = (
        weight_utils._prefetch_all_checkpoints(sorted(files), num_threads=threads)
        if prefetch
        else None
    )
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            shards = iter(files)
            pending = deque(
                (path, pool.submit(load, path))
                for path in islice(shards, max_workers + 1)
            )
            while pending:
                path, future = pending.popleft()
                tensors = future.result()
                del future
                next_path = next(shards, None)
                if next_path is not None:
                    pending.append((next_path, pool.submit(load, next_path)))
                for name in sorted(tensors):
                    yield name, tensors[name]
                del tensors
                if drop_cache:
                    weight_utils._drop_file_cache_after_load(path)
    finally:
        if handle is not None:
            handle.stop()
