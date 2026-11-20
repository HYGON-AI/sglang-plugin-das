import logging
import os
import re
import threading
import time

from hcu_sglang.mem_cache.mooncake_compat import (
    resolve_read_plan_options,
    supports_feature,
)
from hcu_sglang.mem_cache.mooncake_dfs_integration import observe_timeout
from hcu_sglang.mem_cache.dsa_layer_split_linker import apply_storage_layout

logger = logging.getLogger(__name__)


def around_init(original, linker, server_args, params, **kwargs):
    page_wise = getattr(server_args, "_hcu_mooncake_enable_page_wise_load", False)
    threshold = getattr(server_args, "_hcu_mooncake_page_wise_load_threshold", 10)
    if threshold <= 0:
        raise ValueError("--mooncake-page-wise-load-threshold must be positive")
    read_plan = os.environ.get("SGLANG_MOONCAKE_READ_PLAN", "0") == "1"
    reuse = os.environ.get("SGLANG_MOONCAKE_READ_PLAN_REUSE_RANGES", "0") == "1"
    result = original(linker, server_args, params, **kwargs)
    apply_storage_layout(linker)
    store = linker.storage.store
    read_plan, reuse = resolve_read_plan_options(store, read_plan, reuse)
    if reuse and (not read_plan or page_wise):
        linker.close()
        raise ValueError("ReadPlan address reuse requires ReadPlan and layer-wise loading")
    linker._hcu_mooncake_read_options = (
        page_wise, threshold, read_plan, reuse, supports_feature(store, "read_layout")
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


def _read_layouts(linker, batches, layer):
    from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

    layouts, expected = [], []
    for name, (keys, locations) in batches.items():
        pool = linker.pools[name]
        items = _layer_components(pool, layer)
        if not items:
            continue
        layouts.append(
            ReadLayout(
                keys=keys,
                rows=locations,
                key_mapping=(
                    ReadKeyMapping.PER_ROW if pool.packed else ReadKeyMapping.PER_ROW_COMPONENT
                ),
                components=[
                    ReadComponent(destination_base=base, destination_stride=stride,
                                  byte_count=size, source_offset=offset)
                    for base, stride, size, offset in items
                ],
            )
        )
        expected.append(
            [sum(item[2] for item in items)] * len(keys)
            if pool.packed else [item[2] for _ in locations for item in items]
        )
    if layouts:
        result = linker.storage.store.batch_get_into_layouts(layouts)
        if result is None or isinstance(result, int):
            observe_timeout(linker.storage, result, "read")
            raise RuntimeError(f"Mooncake layout get returned {result!r}, expected {expected!r}")
        transferred = [list(status) for status in result]
        for status in transferred:
            observe_timeout(linker.storage, status, "read")
        if transferred != expected:
            raise RuntimeError(f"Mooncake layout get returned {transferred!r}, expected {expected!r}")


def _read_plan(linker, batches, batch_id, page_wise, reuse, borrowed=False):
    layouts = [
        (
            keys, locations, linker.pools[name].packed,
            [_layer_components(linker.pools[name], layer)
             for layer in range(linker.num_layers)],
        )
        for name, (keys, locations) in batches.items()
    ]
    plan = linker.storage.store.create_read_plan(
        layouts, linker.num_layers, reuse_ranges=reuse, page_wise=page_wise,
        borrowed_sessions=borrowed, buffer_owners=linker.pools,
    )
    counter = linker.layer_done_counter
    if page_wise or linker.num_layers <= 1:
        plan.run()
        for layer in range(linker.num_layers - 1):
            counter.complete(batch_id, layer)
        return

    errors = []

    def publish_layers():
        try:
            for layer in range(linker.num_layers - 1):
                plan.wait(layer)
                counter.complete(batch_id, layer)
        except BaseException as error:
            errors.append(error)

    publisher = threading.Thread(target=publish_layers, name="hcu-mooncake-read-plan")
    publisher.start()
    try:
        plan.run()
    finally:
        publisher.join()
    if errors:
        raise errors[0]


def _load_layer_wise(original, linker, counter_index, request_transfers):
    options = getattr(linker, "_hcu_mooncake_read_options", None)
    if options is None:
        return original(linker, counter_index, request_transfers)
    page_wise, threshold, read_plan, reuse, read_layout = options
    counter = linker.layer_done_counter
    store = linker.storage.store
    batches = _batches(linker, request_transfers)
    prefetch = getattr(linker, "_hcu_waiting_queue", None)
    prefetch_enabled = getattr(
        linker, "_hcu_waiting_queue_prefetch_enabled", prefetch is not None
    )
    if read_plan:
        acquired = ()
        try:
            if prefetch_enabled and prefetch is not None:
                acquired = prefetch.retain_prepared(
                    key for keys, _ in batches.values() for key in keys
                )
                if acquired:
                    prefetch.reselect_for_read_plan(acquired)
            _read_plan(linker, batches, counter_index, page_wise, reuse, bool(acquired))
        except RuntimeError as error:
            if re.search(r"(?<!\w)rc=-1607(?!\d)", str(error)):
                observe_timeout(linker.storage, -1607, "read")
            raise
        finally:
            if acquired:
                prefetch.release(acquired)
        if linker.num_layers:
            counter.complete(counter_index, linker.num_layers - 1)
        return

    started = []
    error = None
    last = linker.num_layers - 1
    try:
        for keys, _ in batches.values():
            if prefetch_enabled and prefetch is not None:
                acquired = prefetch.retain_prepared(keys)
                started.append(acquired)
                continue
            started.append(keys)
            result = list(store.batch_get_session_start(keys))
            if result != [0] * len(keys):
                result = list(store.batch_get_session_start(keys))
                if result != [0] * len(keys):
                    raise RuntimeError(f"Mooncake session start failed with {result!r}")

        complete_page = page_wise and any(len(keys) >= threshold for keys, _ in batches.values())
        if complete_page:
            _read_pages(linker, batches)
        else:
            for layer in range(linker.num_layers):
                if read_layout:
                    _read_layouts(linker, batches, layer)
                else:
                    for name, (keys, locations) in batches.items():
                        meta = linker.pools[name].get_prepared_layer_range_meta(locations, layer)
                        if meta is not None:
                            _read_ranges(linker, keys, *meta)
                if layer != last:
                    counter.complete(counter_index, layer)
    except BaseException as caught:
        error = caught
    finally:
        for keys in started:
            try:
                if not prefetch_enabled or prefetch is None:
                    store.batch_get_session_end(keys)
                else:
                    prefetch.release(keys)
            except BaseException as caught:
                error = error or caught
                logger.exception("Mooncake read session cleanup failed")
    if error is not None:
        raise error
    if complete_page:
        for layer in range(last):
            counter.complete(counter_index, layer)
    if last >= 0:
        counter.complete(counter_index, last)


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

    direct = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.MooncakeDirectLinker"
    HookRegistry.register(direct + ".__init__", around_init, HookType.AROUND)
    HookRegistry.register(direct + ".load", around_load, HookType.AROUND)
    HookRegistry.register(direct + ".cancel_queued_load", around_cancel_queued_load, HookType.AROUND)
    HookRegistry.register(direct + ".load_layer_wise", around_load_layer_wise, HookType.AROUND)
