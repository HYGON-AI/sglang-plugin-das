import logging
import os
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, Lock, RLock
from typing import NamedTuple

from hcu_sglang.mem_cache.mooncake_compat import disable_dfs_prefetch, supports_feature
from hcu_sglang.mem_cache.mooncake_dfs_integration import dfs_read_allowed, observe_timeout
from hcu_sglang.mem_cache.mooncake_load_back import _all_ranks, _storage_keys
from hcu_sglang.mem_cache.mooncake_session_refresh import session_refresh_age

logger = logging.getLogger(__name__)


class PrefetchResult(NamedTuple):
    keys: tuple
    ready_at: float
    status: str


class PrefetchJob(NamedTuple):
    future: Future
    cancelled: Event


class WaitingQueuePrefetch:
    def __init__(self, storage, max_requests, workers, metrics=None):
        self.storage = storage
        self.store = storage.store
        self.metrics = metrics
        self.max_requests = max_requests
        self.max_workers = min(workers, max_requests)
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.jobs = {}
        self.claimed = set()
        self.refs = Counter()
        self.prepared_loads = {}
        self.lease_bases = {}
        self.lease_sources = {}
        self.refresh_age = session_refresh_age(storage)
        self.lock = RLock()
        self.jobs_lock = Lock()
        batching = os.environ.get("SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING", "0").lower()
        batch_read = getattr(self.store, "batch_get_session_prefetch_batch", None)
        self.batch_read = batch_read if batching in ("1", "true") and callable(batch_read) else None
        self.queued = deque()
        self.batch_workers = 0

    def acquire(self, keys, *, with_sources=False, private_keys=(), include_cached_sources=False):
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            new = [key for key in keys if key not in self.refs]
            cached = [key for key in keys if key in self.refs]
            if cached:
                cutoff = time.monotonic() - self.refresh_age
                young_and_private = self.refresh_age > 0 and all(
                    key in private_keys
                    and self.refs[key] == 1
                    and self.lease_bases.get(key, float("-inf")) > cutoff
                    for key in cached
                )
                young_and_private = young_and_private and dfs_read_allowed(self.storage)
                for key in cached:
                    self.lease_bases.pop(key, None)
                if not young_and_private:
                    results = list(self.store.batch_get_session_refresh(cached))
                    if results != [0] * len(cached):
                        raise RuntimeError("Mooncake session refresh failed")
            if not new:
                self.refs.update(keys)
                return keys, self._dfs_keys(cached) if include_cached_sources else []
            lease_base = time.monotonic()
            try:
                if with_sources:
                    results, sources = self.store.batch_get_session_start_with_sources(new)
                    sources = list(sources)
                else:
                    results = self.store.batch_get_session_start(new)
                    sources = ()
                results = list(results)
                if results != [0] * len(new):
                    raise RuntimeError(f"Mooncake session start failed with {results!r}")
            except BaseException:
                self.store.batch_get_session_end(new)
                raise
            self.refs.update(keys)
            self.lease_bases.update(dict.fromkeys(new, lease_base))
            if self.batch_read is not None:
                self.lease_sources.update(zip(new, (str(source).lower() for source in sources)))
                dfs_keys = self._dfs_keys(keys if include_cached_sources else new)
            else:
                dfs_keys = [
                    key for index, key in enumerate(new)
                    if index >= len(sources) or str(sources[index]).lower() in ("dfs", "unknown")
                ]
            return keys, dfs_keys

    def _dfs_keys(self, keys):
        return [key for key in keys if self.lease_sources.get(key, "unknown") in ("dfs", "unknown")]

    def release(self, keys):
        with self.lock:
            ended = []
            for key in keys:
                self.refs[key] -= 1
                if self.refs[key] == 0:
                    del self.refs[key]
                    self.lease_bases.pop(key, None)
                    if self.batch_read is not None:
                        self.lease_sources.pop(key, None)
                    ended.append(key)
            if ended:
                self.store.batch_get_session_end(ended)

    def _metric(self, method, *args):
        if self.metrics is not None:
            try:
                getattr(self.metrics, method)(*args)
            except Exception:
                logger.warning("Failed to record waiting-queue prefetch metrics", exc_info=True)

    def _prefetch(self, keys):
        acquired = ()
        retained = False
        try:
            acquired, dfs_keys = self.acquire(keys, with_sources=True)
            if not dfs_keys:
                return PrefetchResult((), 0, "no_prefetch_needed")
            results = list(self.store.batch_get_session_prefetch(dfs_keys))
            observe_timeout(self.storage, results, "read")
            retained = results == [0] * len(dfs_keys)
            if retained:
                return PrefetchResult(acquired, time.monotonic(), "dfs_prefetched")
            return PrefetchResult((), 0, "failed")
        except Exception:
            logger.warning("Mooncake waiting-queue prefetch failed", exc_info=True)
            return PrefetchResult((), 0, "failed")
        finally:
            if not retained and acquired:
                self.release(acquired)

    def _batch_worker(self):
        while True:
            with self.jobs_lock:
                if not self.queued:
                    self.batch_workers -= 1
                    return
                jobs = list(self.queued)
                self.queued.clear()
            self._prefetch_batch(jobs)

    def _prefetch_batch(self, jobs):
        reading = []
        for job, keys in jobs:
            if not job.future.set_running_or_notify_cancel():
                continue
            acquired = ()
            try:
                acquired, dfs_keys = self.acquire(keys, with_sources=True, include_cached_sources=True)
                if dfs_keys:
                    reading.append((job, acquired, dfs_keys))
                    continue
                self.release(acquired)
                job.future.set_result(PrefetchResult((), 0, "no_prefetch_needed"))
            except Exception as error:
                job.future.set_exception(error)
        active = []
        for job, acquired, dfs_keys in reading:
            if job.cancelled.is_set():
                self._finish_batch_job(job, acquired, "cancelled")
            else:
                active.append((job, acquired, dfs_keys))
        if not active:
            return
        try:
            results = [list(result) for result in self.batch_read([item[2] for item in active])]
            for result in results:
                observe_timeout(self.storage, result, "read")
        except Exception:
            logger.warning("Mooncake queued prefetch batch failed", exc_info=True)
            results = []
        for index, (job, acquired, dfs_keys) in enumerate(active):
            if len(results) == len(active) and results[index] == [0] * len(dfs_keys):
                job.future.set_result(PrefetchResult(acquired, time.monotonic(), "dfs_prefetched"))
            else:
                self._finish_batch_job(job, acquired, "failed")

    def _finish_batch_job(self, job, acquired, status):
        try:
            self.release(acquired)
        except Exception as error:
            job.future.set_exception(error)
        else:
            job.future.set_result(PrefetchResult((), 0, status))

    def submit(self, rid, keys):
        with self.jobs_lock:
            if rid in self.jobs or len(self.jobs) >= self.max_requests or not keys:
                return False
            submitted = time.monotonic()
            future = self.executor.submit(self._prefetch, keys) if self.batch_read is None else Future()
            job = self.jobs[rid] = PrefetchJob(future, Event())
            if self.batch_read is not None:
                self.queued.append((job, keys))
                if self.batch_workers < self.max_workers:
                    self.executor.submit(self._batch_worker)
                    self.batch_workers += 1
        if self.metrics is not None:
            self._metric("event", "submitted")

            def report_result(done):
                if job.cancelled.is_set() or done.cancelled():
                    status = "cancelled"
                else:
                    status = "failed" if done.exception() is not None else done.result().status
                self._metric("result", status, time.monotonic() - submitted)

            future.add_done_callback(report_result)
        return True

    def pending(self, rid):
        with self.jobs_lock:
            job = self.jobs.get(rid)
            return job is not None and not job.future.done()

    def _ready_keys(self, rid):
        job = self.jobs.get(rid)
        if job is None or not job.future.done() or job.future.cancelled():
            return ()
        future = job.future
        return future.result().keys if future.exception() is None else ()

    def prepare_load(self, rid, keys):
        if not keys:
            return False
        with self.lock:
            if rid in self.prepared_loads:
                raise RuntimeError(f"Mooncake load for rid={rid} is already prepared")
            with self.jobs_lock:
                private_keys = set(self._ready_keys(rid))
            acquired, _ = self.acquire(keys, private_keys=private_keys)
            self.prepared_loads[rid] = acquired
        return True

    def retain_prepared(self, keys):
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            prepared = {key for keys in self.prepared_loads.values() for key in keys}
            if not prepared.issuperset(keys):
                raise RuntimeError("Mooncake load admitted without prepared sessions")
            self.refs.update(keys)
        return keys

    def reselect_for_read_plan(self, keys):
        if dfs_read_allowed(self.storage):
            return
        with self.lock:
            results, sources = self.store.batch_get_session_start_with_sources(keys)
            results, sources = list(results), list(sources)
            observe_timeout(self.storage, results, "read")
            if results != [0] * len(keys) or [str(s).lower() for s in sources] != ["memory"] * len(keys):
                raise RuntimeError("Mooncake ReadPlan has no usable memory replica while DFS reads are disabled")
            self.lease_bases.update(dict.fromkeys(keys, time.monotonic()))
            if self.batch_read is not None:
                self.lease_sources.update(dict.fromkeys(keys, "memory"))

    def claim(self, rid, keys=()):
        with self.lock, self.jobs_lock:
            ready_keys = self._ready_keys(rid)
            if (
                not ready_keys
                or rid in self.claimed
                or (keys and not set(ready_keys).issuperset(keys))
                or any(not self.refs[key] for key in ready_keys)
            ):
                return False
            self.claimed.add(rid)
            ready_at = self.jobs[rid].future.result().ready_at
        self._metric("claim", time.monotonic() - ready_at)
        return True

    def release_request(self, rid):
        with self.lock:
            prepared = self.prepared_loads.pop(rid, ())
            if prepared:
                self.release(prepared)
        with self.jobs_lock:
            job = self.jobs.pop(rid, None)
            claimed = rid in self.claimed
            self.claimed.discard(rid)
            if job is None:
                return
            future = job.future
            was_ready = future.done()
            if not was_ready:
                job.cancelled.set()
        if future.cancel():
            return

        def end_session(done):
            try:
                keys = done.result().keys
                if keys and was_ready and not claimed:
                    self._metric("event", "discarded_ready")
                self.release(keys)
            except Exception:
                logger.exception("Mooncake prefetched session cleanup failed for %s", rid)

        future.add_done_callback(end_session)

    def reset(self):
        with self.lock:
            prepared_rids = set(self.prepared_loads)
        with self.jobs_lock:
            rids = prepared_rids.union(self.jobs)
        for rid in rids:
            self.release_request(rid)

    def close(self):
        self.reset()
        self.executor.shutdown(wait=True, cancel_futures=True)


def _reduce_groups(groups, tensor, op):
    import torch

    for group in groups:
        if group is not None and torch.distributed.get_world_size(group) > 1:
            torch.distributed.all_reduce(tensor, op=op, group=group)


def _attention_groups(cp, tp, fallback):
    import torch

    if not torch.distributed.is_initialized():
        return ()
    return tuple(dict.fromkeys(
        g for g in (cp, tp) if g is not None and torch.distributed.get_world_size(g) > 1
    )) or ((fallback,) if fallback is not None else ())


def prefetch_configured(server_args, pp_size):
    return (
        getattr(server_args, "_hcu_mooncake_enable_waiting_queue_dfs_prefetch", False)
        and server_args.enable_unified_cache_external_linker
        and server_args.unified_cache_external_linker_backend == "mooncake"
        and pp_size == 1
        and server_args.schedule_policy == "fcfs"
        and server_args.disaggregation_mode in ("null", "prefill")
    )


def initialize(linker, server_args, params):
    import torch

    store = linker.storage.store
    configured = prefetch_configured(server_args, params.pp_size)
    requested = getattr(server_args, "_hcu_mooncake_enable_waiting_queue_dfs_prefetch", False)
    try:
        capable = (
            configured
            and supports_feature(store, "dfs_prefetch")
            and bool(store.dfs_prefetch_arena_available())
        )
    except Exception:
        logger.warning("Mooncake prefetch arena inspection failed", exc_info=True)
        capable = False
    groups = _attention_groups(
        params.attn_cp_cache_group, params.attn_tp_cache_group, params.tp_cache_group
    )
    flag = torch.tensor(int(capable), dtype=torch.int)
    _reduce_groups(groups, flag, torch.distributed.ReduceOp.MIN)
    enabled = bool(flag.item())
    linker._hcu_waiting_queue_prefetch_enabled = enabled
    if enabled:
        linker._hcu_waiting_queue = WaitingQueuePrefetch(
            linker.storage,
            server_args._hcu_mooncake_waiting_queue_dfs_prefetch_max_requests,
            server_args._hcu_mooncake_waiting_queue_dfs_prefetch_workers,
            linker._hcu_l4_metrics,
        )
    else:
        if getattr(linker.storage, "_hcu_dfs_prefetch_requested", requested):
            disable_dfs_prefetch(store)
        if requested:
            logger.warning("Mooncake waiting-queue prefetch disabled by rank capability or topology")


def _matching_keys(wrapper, scheduler, req):
    from sglang.srt.mem_cache.unified_cache.components import LinkerTransferPhase

    req.init_next_round_input(scheduler.tree_cache, cow_mamba=False)
    hit = wrapper.hit_markers.get(req.rid)
    if hit is None:
        return ()
    transfers = [
        component.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hit.tail_hashes)
        for component in wrapper._components
    ]
    if any(item is None for item in transfers):
        return ()
    linker = wrapper.cache_linker
    return _storage_keys(linker, linker.pool_group.resolve_transfers(transfers))


def around_build_prefill(original, scheduler, prefill_delayer_single_pass, running_batch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    wrapper = getattr(scheduler.tree_cache, "linker", None)
    queue = getattr(getattr(wrapper, "cache_linker", None), "_hcu_waiting_queue", None)
    if queue is None or scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        return original(scheduler, prefill_delayer_single_pass, running_batch)

    import torch

    snapshot = tuple(scheduler.waiting_queue)
    groups = _attention_groups(
        scheduler.attn_cp_cpu_group, scheduler.attn_tp_cpu_group,
        getattr(scheduler, "tp_cpu_group", None),
    )
    rank_rids = {torch.distributed.get_rank(): tuple(req.rid for req in snapshot)} if groups else {}
    for group in groups:
        gathered = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(gathered, rank_rids, group=group)
        rank_rids = {rank: rids for rank_set in gathered for rank, rids in rank_set.items()}
    if rank_rids and len(set(rank_rids.values())) != 1:
        common = set.intersection(*(set(rids) for rids in rank_rids.values()))
        canonical = tuple(rid for rid in min(rank_rids.values()) if rid in common)
        snapshot_by_rid = {req.rid: req for req in snapshot}
        candidates = [snapshot_by_rid[rid] for rid in canonical]
    else:
        candidates = snapshot

    withheld = set()
    for req in candidates:
        rid = req.rid
        if rid not in queue.jobs and not getattr(req, "_hcu_l4_prefetch_attempted", False):
            req._hcu_l4_prefetch_attempted = True
            queue._metric("scheduler", "enqueued")
            eligible = len(queue.jobs) < queue.max_requests
            accepted = False
            if _all_ranks(wrapper.cache, eligible):
                try:
                    keys = _matching_keys(wrapper, scheduler, req)
                except Exception:
                    logger.exception("Mooncake prefetch lookup failed for request %s", rid)
                    keys = ()
                if _all_ranks(wrapper.cache, bool(keys)):
                    submitted = queue.submit(rid, keys)
                    accepted = _all_ranks(wrapper.cache, submitted)
                    if not accepted:
                        queue.release_request(rid)
            queue._metric("scheduler", "submitted" if accepted else "skipped")
        if not _all_ranks(wrapper.cache, not queue.pending(rid)):
            withheld.add(id(req))

    if not withheld:
        return original(scheduler, prefill_delayer_single_pass, running_batch)

    scheduler.waiting_queue = [req for req in snapshot if id(req) not in withheld]
    try:
        return original(scheduler, prefill_delayer_single_pass, running_batch)
    finally:
        remaining = {id(req) for req in scheduler.waiting_queue}
        original_ids = {id(req) for req in snapshot}
        scheduler.waiting_queue = [
            req for req in snapshot if id(req) in remaining or id(req) in withheld
        ] + [req for req in scheduler.waiting_queue if id(req) not in original_ids]


def before_release(wrapper, rid):
    queue = getattr(wrapper.cache_linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.release_request(rid)


def around_release(original, wrapper, rid):
    result = original(wrapper, rid)
    if rid not in wrapper.inflight_load_rids:
        before_release(wrapper, rid)
    return result


def around_finish(original, wrapper):
    rids = tuple(wrapper.inflight_load_rids)
    result = original(wrapper)
    for rid in rids:
        before_release(wrapper, rid)
    return result


def around_reset(original, linker):
    result = original(linker)
    records = getattr(linker, "_hcu_load_started", None)
    if records is not None:
        records.clear()
    queue = getattr(linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.reset()
    return result


def before_close(linker):
    queue = getattr(linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.executor.shutdown(wait=True, cancel_futures=True)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    wrapper = "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper"
    linker = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.MooncakeDirectLinker"
    for target, fn, kind in (
        ("sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
         around_build_prefill, HookType.AROUND),
        (wrapper + ".release_request", around_release, HookType.AROUND),
        (wrapper + ".finish_loads", around_finish, HookType.AROUND),
        (linker + ".reset", around_reset, HookType.AROUND),
        (linker + ".close", before_close, HookType.BEFORE),
    ):
        HookRegistry.register(target, fn, kind)
