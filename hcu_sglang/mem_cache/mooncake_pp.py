from __future__ import annotations


def around_lookup(original, linker, rid, transfers):
    storage = linker.storage
    pp_size = getattr(storage, "pp_size", 1)
    if pp_size <= 1:
        return original(linker, rid, transfers)

    from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName

    expanded = linker.pool_group.resolve_transfers(transfers)
    if not expanded:
        return []
    page_keys = list(next(transfer for transfer in transfers if transfer.name == PoolName.KV).keys)
    if not page_keys:
        return []

    marker = f"_pp{storage.pp_rank}_"
    batch_keys = []
    pools = []
    for transfer in expanded:
        local_keys, components = storage._get_hybrid_page_component_keys(page_keys, transfer)
        if components <= 0 or len(local_keys) != len(page_keys) * components:
            return []
        start = len(batch_keys)
        for key in local_keys:
            prefix, separator, suffix = key.rpartition(marker)
            if not separator:
                return []
            batch_keys.extend(f"{prefix}_pp{rank}_{suffix}" for rank in range(pp_size))
        pools.append((transfer, start, len(batch_keys), components * pp_size))

    states = list(storage._batch_exist(storage._tag_keys(batch_keys)))
    linker.stats["lookup"] += 1
    if len(states) != len(batch_keys):
        return []
    restorable = list(range(1, len(page_keys) + 1))
    for transfer, start, end, width in pools:
        pages = [
            all(state == 1 for state in states[index:index + width])
            for index in range(start, end, width)
        ]
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            boundary = next((i for i, exists in enumerate(pages) if not exists), len(pages))
            restorable = [page for page in restorable if page <= boundary]
        elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
            trailing = max(1, len(transfer.keys or ()))
            restorable = [
                page for page in restorable if all(pages[max(0, page - trailing):page])
            ]
        else:
            raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")
    return restorable


def around_match(original, wrapper, key, req, result):
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import MooncakeDirectLinker

    cache = wrapper.cache
    if cache.pp_size <= 1 or not isinstance(wrapper.cache_linker, MooncakeDirectLinker):
        return original(wrapper, key, req, result)

    wrapper.hit_markers.pop(req.rid, None)
    normalized_key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
    boundary = req.external_cache_hit_length
    if boundary is None:
        matched = original(wrapper, key, req, result)
        hit = matched.device_prefix_len + matched.host_hit_length
        req.external_cache_hit_length = hit + int(normalized_key.is_bigram) if hit else 0
        return matched

    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.unified_cache.components import LinkerTransferPhase
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import ExternalCacheHitMarker

    device_hit = result.device_prefix_len
    limit = max(0, boundary - int(normalized_key.is_bigram))
    key = normalized_key[:limit]
    if device_hit >= len(key):
        return result
    hashes = wrapper._tail_hashes(key, result, device_hit)
    if not hashes:
        return result
    by_pool = {}
    for component in wrapper._components:
        transfer = component.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
        if transfer is None:
            return result
        by_pool[transfer.name] = transfer

    hit_tokens = len(hashes) * cache.page_size
    swa = by_pool.get(PoolName.SWA)
    wrapper.hit_markers[req.rid] = ExternalCacheHitMarker(
        tail_hashes=list(hashes), device_hit_len=device_hit
    )
    return result._replace(
        last_host_node=result.best_match_node,
        host_hit_length=hit_tokens,
        swa_host_hit_length=max(
            result.swa_host_hit_length,
            min(len(swa.keys), len(hashes)) * cache.page_size if swa is not None else 0,
        ),
        mamba_host_hit_length=max(
            result.mamba_host_hit_length, int(PoolName.MAMBA in by_pool)
        ),
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.MooncakeDirectLinker.lookup",
        around_lookup,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper.match",
        around_match,
        HookType.AROUND,
    )
