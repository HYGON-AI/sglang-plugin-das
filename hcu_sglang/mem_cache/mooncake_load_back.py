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


def _abort_load(wrapper, req, transfers, prefix_len, phase, queue, queued=False):
    try:
        if queued:
            wrapper.cache_linker.cancel_queued_load(req.rid)
    finally:
        try:
            if queue is not None:
                queue.release_request(req.rid)
        finally:
            wrapper._update_load(phase, req, transfers, prefix_len)


def around_load_back(_original, self, req):
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
        MooncakeDirectLinker,
    )
    from sglang.srt.mem_cache.unified_cache.components import (
        ComponentType,
        ExternalLinkerLoadPhase,
        LinkerTransferPhase,
    )

    linker = self.cache_linker
    is_mooncake = isinstance(linker, MooncakeDirectLinker)
    queue = getattr(linker, "_hcu_waiting_queue", None) if is_mooncake else None
    hit = self.hit_markers.pop(req.rid, None)
    if hit is None:
        if queue is not None:
            queue.release_request(req.rid)
        return 0, req.last_node

    cache = self.cache
    prefix_len = hit.device_hit_len + len(hit.tail_hashes) * cache.page_size
    transfers = []
    constructed = False
    build_error = None
    try:
        for component in self._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, hit.tail_hashes
            )
            if transfer is None:
                break
            transfers.append((component, transfer))
        else:
            constructed = bool(transfers)
    except BaseException as error:
        build_error = error
    if not _all_ranks(cache, constructed):
        try:
            _abort_load(
                self, req, transfers, prefix_len, ExternalLinkerLoadPhase.ABORT, queue
            )
        except BaseException:
            if build_error is None:
                raise
            logger.exception("Load rollback also failed for request %s", req.rid)
        if build_error is not None:
            raise build_error
        return 0, req.last_node

    queued = False
    load_error = None
    prepared_keys = ()
    spans = [transfer for _, transfer in transfers]
    try:
        if not is_mooncake:
            prepared = True
        elif queue is None:
            prepared = _still_restorable(linker, spans)
        else:
            expanded = linker.pool_group.resolve_transfers(
                spans, allow_partial=True, allow_missing_kv=True
            )
            prepared_keys = _storage_keys(linker, expanded)
            prepared = queue.prepare_load(req.rid, prepared_keys)
        if prepared:
            queued = linker.load(req.rid, spans)
    except BaseException as error:
        if not is_mooncake or not isinstance(error, Exception):
            load_error = error
        else:
            logger.exception("Mooncake load-back could not prepare request %s", req.rid)
    if not _all_ranks(cache, queued):
        try:
            _abort_load(
                self, req, transfers, prefix_len, ExternalLinkerLoadPhase.ABORT, queue, queued
            )
        except BaseException:
            if load_error is None:
                raise
            logger.exception("Load rollback also failed for request %s", req.rid)
        if load_error is not None:
            raise load_error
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
            # SGLang 1.0 moved ReqKvInfo out of schedule_batch into managers.req
            from sglang.srt.managers.req import ReqKvInfo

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
    from hcu_sglang.mem_cache import mooncake_pp

    mooncake_pp.register_hooks()
    HookRegistry.register(
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper.load_back",
        around_load_back,
        HookType.AROUND,
    )
