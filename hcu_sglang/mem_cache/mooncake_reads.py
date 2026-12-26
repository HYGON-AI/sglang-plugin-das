from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
import logging
import os
import threading
import time
from collections import ChainMap
from copy import copy

from hcu_sglang.mem_cache import external_linker_config
from hcu_sglang.mem_cache.mooncake_compat import supports_feature
from hcu_sglang.mem_cache.mooncake_dfs_integration import observe_timeout
from hcu_sglang.mem_cache.dsa_layer_split_linker import apply_storage_layout

logger = logging.getLogger(__name__)

POOL_SPINUP_TIMEOUT_S = 30
LOAD_IO_WARMUP_TIMEOUT_S = 300


@dataclass
class _LoadThreadWarmupState:
    device: int
    entered: threading.Event
    proceed: threading.Event
    ready: threading.Event
    lock: threading.Lock = field(default_factory=threading.Lock)
    abandoned: bool = False


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_device_id(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str):
        text = value.strip()
        for prefix in ("cuda:", "hip:"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        if text.isdigit():
            return int(text)
    return None


def _supports_optional_feature(store, feature: str) -> bool:
    if store is None:
        return False
    try:
        return supports_feature(store, feature)
    except Exception:
        logger.warning(
            "Mooncake %s capability check failed; using fallback path.",
            feature,
            exc_info=True,
        )
        return False


def _resolve_hip_device_id():
    try:
        import torch
    except ImportError:
        return None
    if getattr(getattr(torch, "version", None), "hip", None) is None:
        return None
    rank_device = None
    try:
        from sglang.srt.runtime_context import get_device

        raw_gpu_id = getattr(get_device(), "gpu_id", None)
        if raw_gpu_id is not None:
            rank_device = _parse_device_id(raw_gpu_id)
    except Exception:
        rank_device = None
    current_device = None
    try:
        current_device = int(torch.cuda.current_device())
    except Exception:
        if rank_device is None:
            logger.warning(
                "Failed to resolve current HIP device for Mooncake DFS H2D warm-up",
                exc_info=True,
            )
            return None
    if rank_device is not None:
        if current_device is not None and current_device != rank_device:
            logger.warning(
                "Mooncake DFS H2D warm-up device mismatch: runtime_context "
                "gpu_id=%d differs from current_device=%d; using gpu_id=%d.",
                rank_device,
                current_device,
                rank_device,
            )
        return rank_device
    return current_device


def _resolve_pool_workers(linker, executor):
    declared = getattr(linker, "load_threads", None)
    pool_max = getattr(executor, "_max_workers", None)
    has_declared = _is_positive_int(declared)
    has_pool_max = _is_positive_int(pool_max)
    if has_declared and has_pool_max:
        if declared != pool_max:
            logger.warning(
                "Mooncake load-io pool max_workers=%d differs from load_threads=%d; "
                "warming max_workers=%d threads.",
                pool_max,
                declared,
                pool_max,
            )
            return pool_max
        return declared
    if has_pool_max:
        return pool_max
    if has_declared:
        return declared
    return 0


def _warm_load_io_pool(linker, device: int) -> None:
    executor = getattr(linker, "load_io_executor", None)
    if executor is None:
        return
    store = getattr(getattr(linker, "storage", None), "store", None)
    if not _supports_optional_feature(store, "dfs_h2d_warmup"):
        return
    workers = _resolve_pool_workers(linker, executor)
    if workers <= 0:
        return

    barrier = threading.Barrier(workers)
    warmed_threads = set()
    state_lock = threading.Lock()
    barrier_broken = False

    def warm() -> int:
        nonlocal barrier_broken
        try:
            barrier.wait(timeout=POOL_SPINUP_TIMEOUT_S)
        except threading.BrokenBarrierError:
            with state_lock:
                barrier_broken = True
        with state_lock:
            warmed_threads.add(threading.get_ident())
        return store.warmup_dfs_h2d(device)

    futures = []
    for _ in range(workers):
        try:
            futures.append(executor.submit(warm))
        except Exception:
            logger.warning(
                "Mooncake load-io H2D warm-up task submission failed; aborting "
                "barrier and continuing startup.",
                exc_info=True,
            )
            barrier.abort()
            break

    deadline = time.monotonic() + LOAD_IO_WARMUP_TIMEOUT_S
    for index, future in enumerate(futures):
        remaining = max(0.0, deadline - time.monotonic())
        try:
            status = future.result(timeout=remaining)
            if status != 0:
                logger.warning(
                    "Mooncake load-io H2D warm-up failed (rc=%s); the first "
                    "load on that thread carries the initialization cost.",
                    status,
                )
        except (TimeoutError, FuturesTimeoutError) as exc:
            if future.done():
                try:
                    future_exc = future.exception(timeout=0)
                except Exception:
                    future_exc = None
                if future_exc is exc:
                    logger.warning(
                        "Mooncake load-io H2D warm-up did not finish; the first "
                        "load on that thread carries the initialization cost.",
                        exc_info=True,
                    )
                    continue
            unfinished = 0
            for pending in futures[index:]:
                if not pending.done():
                    pending.cancel()
                    if not pending.done():
                        unfinished += 1
            logger.warning(
                "Mooncake load-io H2D warm-up reached total deadline (%ss) "
                "with %d task(s) still running; continuing initialization.",
                LOAD_IO_WARMUP_TIMEOUT_S,
                unfinished,
            )
            break
        except Exception:
            logger.warning(
                "Mooncake load-io H2D warm-up did not finish; the first "
                "load on that thread carries the initialization cost.",
                exc_info=True,
            )

    if barrier_broken:
        with state_lock:
            covered = len(warmed_threads)
        if covered < workers:
            logger.warning(
                "Mooncake load-io H2D warm-up barrier broke: warmed %d/%d distinct workers.",
                covered,
                workers,
            )


def before_load_thread_func(linker, *args, **kwargs) -> None:
    state = getattr(linker, "_hcu_load_thread_warmup_state", None)
    if state is None:
        return
    with state.lock:
        if state.abandoned:
            return
        state.entered.set()
    try:
        if not state.proceed.wait(timeout=POOL_SPINUP_TIMEOUT_S):
            with state.lock:
                state.abandoned = True
            return
        with state.lock:
            if state.abandoned:
                return
        store = getattr(getattr(linker, "storage", None), "store", None)
        if store is None or not callable(getattr(store, "warmup_dfs_h2d", None)):
            return
        status = store.warmup_dfs_h2d(state.device)
        if status != 0:
            logger.warning(
                "Mooncake load-thread H2D warm-up failed (rc=%s); the "
                "first load carries the initialization cost instead.",
                status,
            )
    except Exception:
        logger.warning("Mooncake load-thread H2D warm-up failed", exc_info=True)
    finally:
        state.ready.set()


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
    warmup_device = _resolve_hip_device_id()
    warmup_state = (
        _LoadThreadWarmupState(
            warmup_device, threading.Event(), threading.Event(), threading.Event()
        )
        if warmup_device is not None else None
    )
    if warmup_state is not None:
        linker._hcu_load_thread_warmup_state = warmup_state
    try:
        result = external_linker_config.with_linker_config(
            original, linker, server_args, params, **kwargs
        )
    except BaseException:
        if warmup_state is not None:
            with warmup_state.lock:
                warmup_state.abandoned = True
            warmup_state.proceed.set()
        raise
    apply_storage_layout(linker)
    store = getattr(getattr(linker, "storage", None), "store", None)
    can_warmup = warmup_device is not None and _supports_optional_feature(
        store, "dfs_h2d_warmup"
    )
    if warmup_state is not None:
        load_thread = getattr(linker, "load_thread", None)
        thread_alive = isinstance(load_thread, threading.Thread) and load_thread.is_alive()
        if can_warmup and thread_alive:
            warmup_state.proceed.set()
            entered = warmup_state.entered.wait(timeout=POOL_SPINUP_TIMEOUT_S)
            if not entered:
                with warmup_state.lock:
                    if not warmup_state.entered.is_set():
                        warmup_state.abandoned = True
                    else:
                        entered = True
                if not entered:
                    logger.warning(
                        "Mooncake load-thread H2D warm-up hook did not run within %ss; "
                        "skipping load-thread warm-up so it cannot run unsupervised.",
                        POOL_SPINUP_TIMEOUT_S,
                    )
            if entered:
                if not warmup_state.ready.wait(timeout=LOAD_IO_WARMUP_TIMEOUT_S):
                    raise RuntimeError(
                        f"Mooncake load-thread H2D warm-up timed out after "
                        f"{LOAD_IO_WARMUP_TIMEOUT_S}s; load thread is blocked "
                        f"and cannot serve reads."
                    )
        else:
            with warmup_state.lock:
                warmup_state.abandoned = True
            warmup_state.proceed.set()
    if can_warmup:
        _warm_load_io_pool(linker, warmup_device)
    linker._hcu_mooncake_read_options = (
        page_wise, _supports_optional_feature(linker.storage.store, "read_layout")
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
    HookRegistry.register(direct + ".load_thread_func", before_load_thread_func, HookType.BEFORE)
    HookRegistry.register(direct + ".load", around_load, HookType.AROUND)
    HookRegistry.register(direct + ".cancel_queued_load", around_cancel_queued_load, HookType.AROUND)
    HookRegistry.register(direct + ".load_layer_wise", around_load_layer_wise, HookType.AROUND)
