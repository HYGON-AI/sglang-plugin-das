import logging
import os
import time
from collections import ChainMap
from copy import copy

from hcu_sglang.mem_cache import external_linker_config
from hcu_sglang.mem_cache.mooncake_compat import supports_feature
from hcu_sglang.mem_cache.mooncake_dfs_integration import observe_timeout
from hcu_sglang.mem_cache.dsa_layer_split_linker import apply_storage_layout

logger = logging.getLogger(__name__)


class _SessionReadOS:
    environ = ChainMap(
        {"SGLANG_MOONCAKE_READ_PLAN": "0", "SGLANG_MOONCAKE_READ_PLAN_REUSE_RANGES": "0"},
        os.environ,
    )

    def __getattr__(self, name):
        return getattr(os, name)


def around_init(original, linker, server_args, params, **kwargs):
    page_wise = getattr(server_args, "_hcu_mooncake_enable_page_wise_load",
                        getattr(server_args, "mooncake_enable_page_wise_load", False))
    if getattr(server_args, "mooncake_page_wise_load_threshold", 1) <= 0:
        server_args = copy(server_args)
        object.__setattr__(server_args, "mooncake_page_wise_load_threshold", 1)
    result = external_linker_config.with_linker_config(
        original, linker, server_args, params, **kwargs
    )
    apply_storage_layout(linker)
    linker._hcu_mooncake_read_options = (
        page_wise, supports_feature(linker.storage.store, "read_layout")
    )
    from hcu_sglang.mem_cache.mooncake_prefetch import initialize
    from hcu_sglang.mem_cache.mooncake_metrics import MooncakeLoadMetrics

    linker._hcu_l4_metrics = (
        MooncakeLoadMetrics(getattr(linker.storage, "_hcu_storage_config", None) or params)
        if getattr(server_args, "enable_metrics", False) else None
    )
    linker._hcu_load_started = {}
    initialize(linker, server_args, params)
    return result


def _batches(linker, request_transfers):
    batches = {}
    for transfers in request_transfers:
        for transfer in transfers:
            keys, locations = batches.setdefault(transfer.name, ([], []))
            components, _ = linker.storage._get_hybrid_page_component_keys(
                list(transfer.keys), transfer
            )
            keys.extend(linker.storage._tag_keys(components))
            locations.extend(
                linker.pools[transfer.name].prepare_locations(transfer.host_indices)
            )
    return batches


def _read_ranges(linker, keys, ptrs, sizes, offsets):
    result = linker.storage.store.batch_get_into_multi_buffer_ranges(
        keys, ptrs, sizes, offsets
    )
    observe_timeout(linker.storage, result, "read")
    expected = [sum(parts) for parts in sizes]
    if result is None or isinstance(result, int) or list(result) != expected:
        raise RuntimeError(f"Mooncake range get returned {result!r}, expected {expected!r}")


def _read_pages(linker, batches):
    all_keys, ptrs, sizes, offsets = [], [], [], []
    for name, (keys, locations) in batches.items():
        by_key = [([], [], []) for _ in keys]
        for layer in range(linker.num_layers):
            meta = linker.pools[name].get_prepared_layer_range_meta(locations, layer)
            if meta is None:
                continue
            for target, parts in zip(by_key, zip(*meta, strict=True), strict=True):
                for flat, values in zip(target, parts):
                    flat.extend(values)
        for key, (key_ptrs, key_sizes, key_offsets) in zip(keys, by_key, strict=True):
            all_keys.append(key)
            ptrs.append(key_ptrs)
            sizes.append(key_sizes)
            offsets.append(key_offsets)
    _read_ranges(linker, all_keys, ptrs, sizes, offsets)


def _layer_components(pool, layer):
    get_components = getattr(pool, "get_layer_range_components", None)
    if get_components is not None:
        return get_components(layer) or []
    mapped = pool.layer_mapping.get(layer)
    if mapped is None:
        return []
    indices = (mapped,) if isinstance(mapped, int) else mapped
    return [
        (*component[index], offsets[index])
        for component, offsets in zip(pool.buffer_meta, pool._component_offsets)
        for index in indices
    ]


def _read_layout(keys, locations, items, packed):
    from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

    return ReadLayout(
        keys=keys, rows=locations,
        key_mapping=ReadKeyMapping.PER_ROW if packed else ReadKeyMapping.PER_ROW_COMPONENT,
        components=[
            ReadComponent(destination_base=base, destination_stride=stride,
                          byte_count=size, source_offset=offset)
            for base, stride, size, offset in items
        ],
    )


def _read_layouts(linker, batches, layer):
    layouts, expected = [], []
    for name, (keys, locations) in batches.items():
        pool = linker.pools[name]
        items = _layer_components(pool, layer)
        if not items:
            continue
        layouts.append(_read_layout(keys, locations, items, pool.packed))
        expected.append(
            [sum(item[2] for item in items)] * len(keys)
            if pool.packed else [item[2] for _ in locations for item in items]
        )
    _execute_layouts(linker, layouts, expected)


def _read_pages_with_layout(linker, batches):
    layouts, expected = [], []
    for name, (keys, locations) in batches.items():
        pool = linker.pools[name]
        object_count = 1 if pool.packed else len(pool.buffer_meta)
        if not object_count or len(keys) != len(locations) * object_count:
            raise ValueError(f"Mooncake pool {name} page-wise key/row mismatch")
        by_object = [[] for _ in range(object_count)]
        for layer in range(linker.num_layers):
            items = _layer_components(pool, layer)
            width, remainder = divmod(len(items), object_count)
            if remainder:
                raise ValueError(f"Mooncake pool {name} page-wise component mismatch")
            for index, components in enumerate(by_object):
                components.extend(items[index * width : (index + 1) * width])
        for index, items in enumerate(by_object):
            if items:
                object_keys = keys[index::object_count]
                layouts.append(_read_layout(object_keys, locations, items, True))
                expected.append([sum(item[2] for item in items)] * len(object_keys))
    _execute_layouts(linker, layouts, expected)


def _execute_layouts(linker, layouts, expected):
    if not layouts:
        return
    result = linker.storage.store.batch_get_into_layouts(layouts)
    groups = result if isinstance(result, (list, tuple)) else ()
    statuses = [
        code for group in groups if isinstance(group, (list, tuple)) for code in group
    ]
    observe_timeout(linker.storage, result if isinstance(result, int) else statuses, "read")
    if len(groups) != len(expected) or any(
        not isinstance(group, (list, tuple)) or list(group) != sizes
        for group, sizes in zip(groups, expected)
    ):
        raise RuntimeError(f"Mooncake layout get returned {result!r}, expected {expected!r}")


def _start_sessions(storage, pending, started):
    store = storage.store
    for attempt in range(2):
        try:
            result = list(store.batch_get_session_start(pending))
        except BaseException:
            started.extend(pending)
            raise
        started.extend(key for key, code in zip(pending, result) if code == 0)
        failed = [
            key for index, key in enumerate(pending)
            if index >= len(result) or result[index] != 0
        ]
        if not failed and len(result) == len(pending):
            return
        if attempt or len(result) > len(pending):
            break
        logger.warning("Retrying Mooncake session start for %d failed keys", len(failed))
        pending = failed
    failed_cache = getattr(storage, "failed_get_cache", None)
    if failed_cache is not None and failed:
        failed_cache.update_batch([], failed)
    raise RuntimeError(f"Mooncake session start failed with {result!r}")


def _load_layer_wise(original, linker, counter_index, request_transfers):
    options = getattr(linker, "_hcu_mooncake_read_options", None)
    if options is None:
        return original(linker, counter_index, request_transfers)
    page_wise, read_layout = options
    counter = linker.layer_done_counter
    store = linker.storage.store
    batches = _batches(linker, request_transfers)
    prefetch = getattr(linker, "_hcu_waiting_queue", None)
    prefetch_enabled = getattr(
        linker, "_hcu_waiting_queue_prefetch_enabled", prefetch is not None
    )
    session_keys = list(dict.fromkeys(key for keys, _ in batches.values() for key in keys))
    borrowed = prefetch_enabled and prefetch is not None
    started = []
    error = None
    try:
        if session_keys and borrowed:
            started = prefetch.retain_prepared(session_keys)
        elif session_keys:
            _start_sessions(linker.storage, session_keys, started)

        all_memory = getattr(store, "all_get_sessions_memory", None)
        complete_page = page_wise
        if complete_page and callable(all_memory):
            try:
                complete_page = not all_memory(session_keys)
            except Exception:
                logger.warning("Mooncake session source inspection failed; treating sources as unknown",
                               exc_info=True)
        if complete_page:
            if read_layout:
                _read_pages_with_layout(linker, batches)
            else:
                _read_pages(linker, batches)
            for layer in range(linker.num_layers):
                counter.complete(counter_index, layer)
        else:
            for layer in range(linker.num_layers):
                if read_layout:
                    _read_layouts(linker, batches, layer)
                else:
                    for name, (keys, locations) in batches.items():
                        meta = linker.pools[name].get_prepared_layer_range_meta(locations, layer)
                        if meta is not None:
                            _read_ranges(linker, keys, *meta)
                counter.complete(counter_index, layer)
    except BaseException as caught:
        error = caught
    finally:
        if started:
            try:
                if borrowed:
                    prefetch.release(started)
                else:
                    store.batch_get_session_end(started)
            except BaseException as caught:
                error = error or caught
                logger.exception("Mooncake read session cleanup failed")
    if error is not None:
        raise error


def around_load(original, linker, rid, transfers):
    queued = original(linker, rid, transfers)
    if queued:
        pending = linker.pending_loads[rid]
        tokens = len({key for transfer in pending for key in transfer.keys}) * linker.page_size
        linker._hcu_load_started[id(pending)] = pending, tokens, time.perf_counter()
    return queued


def around_cancel_queued_load(original, linker, rid):
    pending = linker.pending_loads.get(rid)
    cancelled = original(linker, rid)
    if pending is not None and cancelled:
        linker._hcu_load_started.pop(id(pending), None)
    return cancelled


def _record_completed_loads(linker, request_transfers, success):
    started = getattr(linker, "_hcu_load_started", {})
    metrics = getattr(linker, "_hcu_l4_metrics", None)
    collector = getattr(linker, "storage_metrics_collector", None)
    log_load = getattr(collector, "log_l4_prefetch", None)
    completed = time.perf_counter()
    restored = 0
    for transfers in request_transfers:
        record = started.pop(id(transfers), None)
        if record is None:
            continue
        _, tokens, admitted_at = record
        if not tokens:
            continue
        duration = completed - admitted_at
        try:
            if callable(log_load):
                log_load("mooncake", tokens, duration, success)
            elif metrics is not None:
                metrics.load(tokens, duration, success)
        except Exception:
            logger.warning("Failed to record Mooncake load metrics", exc_info=True)
        if success:
            restored += tokens
    recorder = getattr(linker.storage.store, "record_prefetched_tokens", None)
    if restored and callable(recorder):
        try:
            recorder(restored)
        except Exception:
            logger.warning("Failed to record native Mooncake restored tokens", exc_info=True)


def around_load_layer_wise(original, linker, counter_index, request_transfers):
    if getattr(linker, "_hcu_mooncake_read_options", None) is None:
        return original(linker, counter_index, request_transfers)
    transfers = [
        item[1] if isinstance(item, tuple) and isinstance(item[0], str) else item
        for item in request_transfers
    ]
    success = False
    try:
        result = _load_layer_wise(original, linker, counter_index, transfers)
        success = result is not False
        return result
    finally:
        _record_completed_loads(linker, transfers, success)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.mem_cache.storage.mooncake_store import mooncake_direct_linker as native

    if getattr(native, "os", None) is os:
        native.os = _SessionReadOS()

    external_linker_config.register_hooks(HookRegistry, HookType.AROUND)
    direct = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.MooncakeDirectLinker"
    HookRegistry.register(direct + ".__init__", around_init, HookType.AROUND)
    HookRegistry.register(direct + ".load", around_load, HookType.AROUND)
    HookRegistry.register(direct + ".cancel_queued_load", around_cancel_queued_load, HookType.AROUND)
    HookRegistry.register(direct + ".load_layer_wise", around_load_layer_wise, HookType.AROUND)
