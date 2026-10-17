import logging

logger = logging.getLogger(__name__)


def _all_ranks(cache, success):
    import torch

    flag = torch.tensor(int(success), dtype=torch.int)
    cache._all_reduce_attn_groups(flag, torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _still_restorable(linker, transfers):
    expanded = linker.pool_group.resolve_transfers(
        transfers, allow_partial=True, allow_missing_kv=True
    )
    keys = _storage_keys(linker, expanded)
    if not keys:
        return False
    states = list(linker.storage._batch_exist(list(keys)))
    return len(states) == len(keys) and all(state == 1 for state in states)


def _storage_keys(linker, expanded):
    keys = []
    for transfer in expanded:
        component_keys, _ = linker.storage._get_hybrid_page_component_keys(
            list(transfer.keys), transfer
        )
        keys.extend(linker.storage._tag_keys(component_keys))
    return tuple(dict.fromkeys(keys))


def around_load_back(original, self, req):
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
        MooncakeDirectLinker,
    )
    from sglang.srt.mem_cache.unified_cache.components import (
        ComponentType,
        ExternalLinkerLoadPhase,
        LinkerTransferPhase,
    )

    linker = self.cache_linker
    if not isinstance(linker, MooncakeDirectLinker):
        return original(self, req)
    # Waiting-queue DFS prefetch changes the load-back admission contract:
    # prefetched sessions are retained and must be claimed collectively. When
    # it is disabled, preserve the ordinary rank-local construction path.
    if not getattr(linker, "_hcu_waiting_queue_prefetch_enabled", True):
        return original(self, req)

    queue = getattr(linker, "_hcu_waiting_queue", None)
    hit = self.hit_markers.pop(req.rid, None)
    if hit is None:
        if queue is not None:
            queue.release_request(req.rid)
        return 0, req.last_node

    cache = self.cache
    prefix_len = hit.device_hit_len + len(hit.tail_hashes) * cache.page_size
    transfers = []
    for component in self._components:
        transfer = None
        error = None
        try:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, hit.tail_hashes
            )
        except Exception as exc:
            error = exc
        if transfer is not None:
            transfers.append((component, transfer))
        if not _all_ranks(cache, transfer is not None and error is None):
            try:
                if queue is not None:
                    queue.release_request(req.rid)
            finally:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, req, transfers, prefix_len
                )
            if error is not None:
                logger.error("Mooncake load-back construction failed for %s: %s", req.rid, error)
            return 0, req.last_node

    spans = [transfer for _, transfer in transfers]
    queued = False
    prepared_keys = ()
    try:
        if queue is None:
            prepared = _still_restorable(linker, spans)
        else:
            expanded = linker.pool_group.resolve_transfers(
                spans, allow_partial=True, allow_missing_kv=True
            )
            prepared_keys = _storage_keys(linker, expanded)
            prepared = queue.prepare_load(req.rid, prepared_keys)
        if prepared:
            queued = linker.load(req.rid, spans)
    except Exception:
        logger.exception("Mooncake load-back could not prepare request %s", req.rid)
    if not _all_ranks(cache, queued):
        try:
            if queued:
                linker.cancel_queued_load(req.rid)
        finally:
            try:
                if queue is not None:
                    queue.release_request(req.rid)
            finally:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, req, transfers, prefix_len
                )
        return 0, req.last_node
    try:
        self._update_load(ExternalLinkerLoadPhase.PREPARE, req, transfers, prefix_len)
    except BaseException:
        try:
            linker.cancel_queued_load(req.rid)
        finally:
            if queue is not None:
                queue.release_request(req.rid)
        raise

    if self._skip_swa:
        if req.kv is None:
            from sglang.srt.managers.schedule_batch import ReqKvInfo

            req.kv = ReqKvInfo(kv_allocated_len=prefix_len)
        req.kv.set_evicted_seqlen(
            ComponentType.SWA,
            max(req.kv.get_evicted_seqlen(ComponentType.SWA), prefix_len),
        )
    if req.swa_branching_seqlen is not None and req.swa_branching_seqlen <= prefix_len:
        req.swa_branching_seqlen = None

    indices = transfers[0][1].device_indices
    self.private_load_indices[req.rid] = indices
    self.inflight_load_rids.append(req.rid)
    if queue is not None:
        queue.claim(req.rid, prepared_keys)
    return len(indices), req.last_node


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper.load_back",
        around_load_back,
        HookType.AROUND,
    )
