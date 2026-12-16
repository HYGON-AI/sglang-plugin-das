"""Refresh reused Mooncake sessions before external-cache load admission."""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


def _lease_bases(linker):
    getter = getattr(linker, "_lease_bases", None)
    if callable(getter):
        return getter()
    return getattr(linker, "session_lease_base", {})


def _refresh_session_keys(linker, keys: list[str]) -> bool:
    """Refresh reused sessions unless their private lease is still young."""
    if not keys:
        return False
    lock = getattr(linker, "session_lock", None)
    if lock is None:
        return False
    with lock:
        refcounts = getattr(linker, "session_refcounts", {})
        bases_map = _lease_bases(linker)
        bases = [bases_map.get(key) for key in keys]
        private = all(refcounts.get(key, 0) == 1 for key in keys)
    refresh_age = float(getattr(linker, "session_refresh_age_s", 0.0))
    oldest = None if None in bases else min(bases)
    age = float("inf") if oldest is None else time.monotonic() - oldest
    if refresh_age > 0 and private and age < refresh_age:
        return True

    refresh = getattr(getattr(linker, "storage", None), "store", None)
    refresh = getattr(refresh, "batch_get_session_refresh", None)
    if not callable(refresh):
        return False
    lease_base = time.monotonic()
    try:
        results = list(refresh(keys))
    except BaseException:
        logger.warning("Mooncake session refresh failed", exc_info=True)
        results = []
    ok = len(results) == len(keys) and all(result == 0 for result in results)
    with lock:
        bases_map = _lease_bases(linker)
        for key in keys:
            if not ok:
                bases_map.pop(key, None)
            elif key in bases_map and refcounts.get(key, 0) == 1:
                bases_map[key] = lease_base
    return ok


def around_prepare_expanded_load(original, linker, rid, transfers):
    """Refresh reused keys after the direct linker's session preparation."""
    prepared = original(linker, rid, transfers)
    if not prepared:
        return prepared
    keys = list(getattr(linker, "prepared_load_sessions", {}).get(rid, ()))
    lock = getattr(linker, "session_lock", None)
    if lock is None:
        return prepared
    with lock:
        refcounts = getattr(linker, "session_refcounts", {})
        reused = [key for key in keys if refcounts.get(key, 0) > 1]
    if reused and not _refresh_session_keys(linker, reused):
        abort = getattr(linker, "_abort_prepared_load_now", None)
        if callable(abort):
            abort(rid)
        return False
    return prepared


def around_revalidate_load(original, linker, transfers):
    """Fail closed if load revalidation raises unexpectedly."""
    try:
        valid = bool(original(linker, transfers))
    except BaseException:
        logger.exception("Mooncake direct linker load revalidation error")
        return False
    if not valid:
        return False
    storage = getattr(linker, "storage", None)
    try:
        pool_group = linker.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        keys = []
        for transfer in pool_group:
            component_keys, _ = storage._get_hybrid_page_component_keys(
                list(transfer.keys), transfer
            )
            keys.extend(storage._tag_keys(component_keys))
        if not keys:
            return True
        states = list(storage._batch_exist(keys))
        return len(states) == len(keys) and all(state == 1 for state in states)
    except BaseException:
        logger.exception("Mooncake direct linker load revalidation error")
        return False


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    direct = (
        "sglang.srt.mem_cache.storage.mooncake_store."
        "mooncake_direct_linker.MooncakeDirectLinker"
    )
    HookRegistry.register(
        direct + ".revalidate_load", around_revalidate_load, HookType.AROUND
    )
    HookRegistry.register(
        direct + "._prepare_expanded_load",
        around_prepare_expanded_load,
        HookType.AROUND,
    )
