# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import logging

logger = logging.getLogger(__name__)


def _mha_buffers(pool, page_size):
    from hcu_sglang.mem_cache.hcu_mha_pool import HCUMHATokenToKVPool
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    if type(pool) not in (HCUMHATokenToKVPool, MHATokenToKVPool):
        raise ValueError("Qwen direct linker requires a standard page-major MHA pool.")
    if pool.page_size != page_size or page_size <= 0:
        raise ValueError("Qwen direct linker requires matching tree and KV pages.")
    if any(
        getattr(pool, name, None) is not None
        for name in (
            "k_scale_buffer", "v_scale_buffer",
            "native_k_scale_buffer", "native_v_scale_buffer",
        )
    ) or (
        getattr(pool, "quant_method", None) is not None and pool.is_quantized_kv_cache
    ):
        raise ValueError("Qwen direct linker does not support scaled KV storage.")
    if not pool.k_buffer or len(pool.k_buffer) != len(pool.v_buffer):
        raise ValueError("Qwen direct linker requires paired K/V buffers.")
    value_shape = (
        (page_size, pool.v_head_dim)
        if type(pool) is HCUMHATokenToKVPool or getattr(pool, "use_hnd", False)
        else (pool.v_head_dim, page_size)
    )
    for key, value in zip(pool.k_buffer, pool.v_buffer, strict=True):
        if (
            key.shape[1:] != (pool.head_num, page_size, pool.head_dim)
            or value.shape != (key.shape[0], pool.head_num, *value_shape)
            or not key.is_contiguous() or not value.is_contiguous()
        ):
            raise ValueError("Qwen direct linker requires contiguous BHSD keys and page-major values.")
    return [*pool.k_buffer, *pool.v_buffer]


def _qsa_index_pages(pool, full, page_size):
    if hasattr(pool, "qsa_compressed_k_buffer_pool"):
        ratio = pool.qsa_compress_ratio
        if ratio <= 0 or page_size % ratio:
            raise ValueError("Mooncake QSA pages must align with compression groups.")
        rows = page_size // ratio
        buffers = pool.qsa_compressed_k_buffer_pool
    else:
        rows = page_size
        buffers = pool.dsa_index_k_buffer_pool
    if len(buffers) != len(full.k_buffer):
        raise ValueError("Mooncake QSA requires an index buffer for each KV layer.")
    pages = []
    for index, key in zip(buffers, full.k_buffer, strict=True):
        if not index.is_contiguous() or index.shape[0] != key.shape[0] * rows:
            raise ValueError("Mooncake QSA index buffers must match the target KV pages.")
        pages.append(index.view(key.shape[0], rows, *index.shape[1:]))
    return pages


def _qsa_checkpoint_components(components, mapping, req_pool, start, num_layers):
    short_conv, ngram = req_pool.short_conv_pool, req_pool.ngram_pool
    if not (short_conv.enabled or ngram.enabled):
        return components, mapping
    if not components:
        raise ValueError("Mooncake QSA requires a GDN checkpoint allocation.")
    buffers = [tensor for component in components for tensor in component]
    stride = req_pool.mamba_pool.num_mamba_layers
    packed_mapping = {
        layer: [lid + component * stride for component in range(len(components))]
        for layer, lid in mapping.items()
    }

    def add(layer, tensor):
        if (
            not 0 <= layer < num_layers or tensor.shape[0] != buffers[0].shape[0]
            or not tensor.is_contiguous()
        ):
            raise ValueError("Mooncake QSA requires contiguous PLE checkpoint slots.")
        packed_mapping.setdefault(layer, []).append(len(buffers))
        buffers.append(tensor)

    if short_conv.enabled:
        for layer, lid in sorted(short_conv.layer_map.items()):
            add(layer - start, short_conv.conv_state[lid])
    if ngram.enabled:
        add(0, ngram.context)
    return [buffers], packed_mapping


def build_qwen_pool_group(kvcache, params, page_size):
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
        DevicePoolEntry,
        DevicePoolGroup,
    )
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    if params.pp_size != 1 or params.attn_cp_size != 1:
        raise ValueError("Qwen direct linker currently supports TP without PP/CP.")
    if params.mtp_draft_mamba_pools:
        raise ValueError("Qwen direct linker does not support separate draft GDN state.")
    if getattr(params, "sidecar_draft_device_pools", ()):
        raise ValueError("Qwen GQA/GDN direct linker requires packed MTP draft KV.")
    qsa = hasattr(kvcache, "qsa_compressed_k_buffer_pool") or hasattr(kvcache, "dsa_index_k_buffer_pool")
    if qsa and params.mtp_draft_device_pools:
        raise ValueError("Mooncake QSA/GDN direct linking does not support MTP.")
    req_pool = params.req_to_token_pool
    if (
        req_pool.mamba_ckpt_pool is not None
        or (not qsa and (req_pool.short_conv_pool.enabled or req_pool.ngram_pool.enabled))
        or req_pool.mamba_v2p_table is not None
    ):
        raise ValueError(
            "Qwen direct linker requires physical, unquantized GDN slots "
            "without side states."
        )
    buffers = _mha_buffers(kvcache.full_kv_pool, page_size)
    n = len(kvcache.full_kv_pool.k_buffer)
    full_mapping = {
        gid - kvcache.start_layer: (lid, n + lid)
        for gid, lid in kvcache.full_attention_layer_id_mapping.items()
    }
    if sorted(kvcache.full_attention_layer_id_mapping.values()) != list(range(n)):
        raise ValueError("Qwen full-attention mapping does not cover its physical buffers.")
    mamba_pool = req_pool.mamba_pool
    if (
        getattr(mamba_pool, "enable_linear_replayssm", False)
        or getattr(mamba_pool, "enable_linear_replayssm_spec", False)
    ):
        raise ValueError("Qwen direct linker does not support ReplaySSM.")
    mamba_mapping = {
        gid - kvcache.start_layer: lid for gid, lid in req_pool.mamba_map.items()
    }
    if sorted(mamba_mapping.values()) != list(range(mamba_pool.num_mamba_layers)):
        raise ValueError("Qwen GDN mapping does not cover its physical buffers.")
    layers = set(full_mapping) | set(mamba_mapping)
    if (
        not layers
        or set(full_mapping) & set(mamba_mapping)
        or layers != set(range(max(layers) + 1))
    ):
        raise ValueError(
            "Qwen direct linker requires a complete disjoint GQA/GDN layer mapping."
        )
    final_layer = max(layers)
    if qsa:
        full = kvcache.full_kv_pool
        index_pages = _qsa_index_pages(kvcache, full, page_size)
        full_mapping = {
            layer: (key, value, 2 * n + key) for layer, (key, value) in full_mapping.items()
        }
        buffers.extend(index_pages)
    mha_pools = [kvcache.full_kv_pool]
    for draft in params.mtp_draft_device_pools:
        draft_kv = draft
        if isinstance(draft, HybridLinearKVPool):
            if draft.mamba_pool is not mamba_pool:
                raise ValueError("Qwen direct linker requires shared target/draft GDN state.")
            draft_kv = draft.full_kv_pool
        draft_buffers = _mha_buffers(draft_kv, page_size)
        mha_pools.append(draft_kv)
        indices = tuple(range(len(buffers), len(buffers) + len(draft_buffers)))
        full_mapping[final_layer] = (*full_mapping.get(final_layer, ()), *indices)
        buffers.extend(draft_buffers)
    kv_entry = DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=kvcache.full_kv_pool,
        components=[buffers],
        layer_mapping=full_mapping,
        page_size=page_size,
        rows_are_pages=True,
    )
    state = mamba_pool.mamba_cache
    components = [
        [tensor[layer] for layer in range(mamba_pool.num_mamba_layers)]
        for tensor in (state.temporal, *state.conv)
        if tensor.numel()
    ]
    if any(not tensor.is_contiguous() for group in components for tensor in group):
        raise ValueError("Qwen direct linker requires contiguous GDN state slots.")
    if qsa:
        components, mamba_mapping = _qsa_checkpoint_components(
            components, mamba_mapping, req_pool, kvcache.start_layer, len(layers)
        )
    mamba_entry = DevicePoolEntry(
        name=PoolName.MAMBA,
        indices_from_pool=PoolName.MAMBA,
        device_pool=mamba_pool,
        components=components,
        layer_mapping=mamba_mapping,
        page_size=1,
        rows_are_pages=True,
    )
    group = DevicePoolGroup([kv_entry, mamba_entry], final_layer + 1, page_size)
    schema = [
        [(str(getattr(pool, "dtype", None)), type(pool).__name__, getattr(pool, "use_hnd", False))
         for pool in mha_pools],
        [
            (
                str(entry.name), entry.page_size, sorted(entry.layer_mapping.items()),
                [
                    [(list(t.shape[1:]), str(t.dtype)) for t in component]
                    for component in entry.components
                ],
            )
            for entry in group.entries
        ],
    ]
    group.hcu_qwen_schema = hashlib.sha256(
        json.dumps(schema, sort_keys=True).encode()
    ).hexdigest()[:24]
    group.hcu_qwen_drafts = params.mtp_draft_device_pools
    if qsa:
        group.hcu_qwen_qsa = True
    return group


def build_mla_mamba_pool_group(kvcache, params, page_size):
    from hcu_sglang.mem_cache.hcu_mha_pool import HCUMHATokenToKVPool
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry, DevicePoolGroup
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    req_pool = params.req_to_token_pool
    if (
        params.mtp_draft_device_pools or getattr(params, "mtp_draft_mamba_pools", ())
        or req_pool.mamba_ckpt_pool is not None or req_pool.short_conv_pool.enabled
        or req_pool.ngram_pool.enabled or getattr(req_pool, "mamba_v2p_table", None) is not None
    ):
        raise ValueError("MLA/Mamba direct linker requires unquantized state without side states or packed drafts.")
    full = kvcache.full_kv_pool
    mamba = req_pool.mamba_pool
    start = kvcache.start_layer
    full_mapping = {gid - start: lid for gid, lid in kvcache.full_attention_layer_id_mapping.items()}
    mamba_mapping = {gid - start: lid for gid, lid in req_pool.mamba_map.items()}
    layers = set(full_mapping) | set(mamba_mapping)
    if (
        not layers or set(full_mapping) & set(mamba_mapping)
        or layers != set(range(len(layers)))
        or sorted(full_mapping.values()) != list(range(len(full.kv_buffer)))
        or sorted(mamba_mapping.values()) != list(range(mamba.num_mamba_layers))
        or full.page_size != page_size
    ):
        raise ValueError("MLA/Mamba direct linker requires compatible pages and a complete layer mapping.")
    state = mamba.mamba_cache
    entries = [
        DevicePoolEntry(
            name=PoolName.KV, indices_from_pool=PoolName.KV, device_pool=full,
            components=[full.kv_buffer], layer_mapping=full_mapping,
            page_size=page_size, rows_are_pages=False,
        ),
        DevicePoolEntry(
            name=PoolName.MAMBA, indices_from_pool=PoolName.MAMBA, device_pool=mamba,
            components=[
                [tensor[layer] for layer in range(mamba.num_mamba_layers)]
                for tensor in (state.temporal, *state.conv) if tensor.numel()
            ],
            layer_mapping=mamba_mapping, page_size=1, rows_are_pages=True,
        ),
    ]
    drafts = getattr(params, "sidecar_draft_device_pools", ())
    if len(drafts) > 1:
        raise ValueError("MLA/Mamba direct linker supports one MHA draft sidecar.")
    for draft in drafts:
        if (
            not isinstance(draft, MHATokenToKVPool) or draft.page_size != page_size
            or not 0 < draft.layer_num <= len(layers)
            or len(draft.k_buffer) != draft.layer_num or len(draft.v_buffer) != draft.layer_num
            or any(getattr(draft, name, None) is not None for name in (
                "k_scale_buffer", "v_scale_buffer", "native_k_scale_buffer", "native_v_scale_buffer"
            ))
        ):
            raise ValueError("MLA/Mamba direct linker requires an unscaled MHA draft with matching pages.")
        page_major = isinstance(draft, HCUMHATokenToKVPool)
        if page_major:
            _mha_buffers(draft, page_size)
        entries.append(DevicePoolEntry(
            name=PoolName.DRAFT, indices_from_pool=PoolName.KV, device_pool=draft,
            components=[draft.k_buffer, draft.v_buffer],
            layer_mapping={layer: layer for layer in range(draft.layer_num)},
            page_size=page_size, rows_are_pages=page_major, packed=False,
        ))
    group = DevicePoolGroup(entries, len(layers), page_size)
    layout = [
        (str(entry.name), entry.page_size, sorted(entry.layer_mapping.items()), [
            [(list(t.shape[1:]), list(t.stride()), str(t.dtype)) for t in component]
            for component in entry.components
        ])
        for entry in entries
    ]
    group.hcu_mla_mamba_schema = hashlib.sha256(json.dumps(layout).encode()).hexdigest()[:24]
    group.hcu_mla_mamba_drafts = drafts
    return group


def around_build_hicache_draft_plan(original, worker):
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MLATokenToKVPool, MHATokenToKVPool
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode, HiCacheDraftPlan

    try:
        return original(worker)
    except NotImplementedError as error:
        if str(error) != "The external linker only supports packed draft KV caches.":
            raise
        target = worker.target_worker.model_runner.token_to_kv_pool
        drafts = tuple(runner.token_to_kv_pool for runner in worker._draft_model_runners())
        if (
            type(target) is not HybridLinearKVPool
            or type(target.full_kv_pool) is not MLATokenToKVPool
            or len(drafts) != 1 or not isinstance(drafts[0], MHATokenToKVPool)
        ):
            raise
        return HiCacheDraftPlan(mode=HiCacheDraftMode.SIDECAR, device_pools=drafts)


def around_resolve_pool_group(original, *, kvcache, page_size, params, components):
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MLATokenToKVPool
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.runtime_context import get_memory, get_parallel

    if not isinstance(kvcache, HybridLinearKVPool) or components != {
        ComponentType.FULL, ComponentType.MAMBA,
    }:
        return original(
            kvcache=kvcache, page_size=page_size, params=params, components=components
        )
    if get_memory().unified_cache_external_linker_backend != "mooncake":
        raise ValueError("HCU Mamba direct linker currently requires the Mooncake backend.")
    if (
        get_memory().enable_unified_memory
        or getattr(get_parallel(), "attn_dcp_size", 1) != 1
    ):
        raise ValueError("HCU Mamba direct linker does not support unified memory or DCP.")
    if type(kvcache.full_kv_pool) is MLATokenToKVPool:
        return build_mla_mamba_pool_group(kvcache, params, page_size)
    return build_qwen_pool_group(kvcache, params, page_size)


class _DraftLoadCounter:
    def __init__(self, counter, target_layer):
        self.counter = counter
        self.target_layer = target_layer

    def wait_until(self, threshold):
        self.counter.wait_until(self.target_layer)


def around_linker_init(original, self, server_args, params, **kwargs):
    result = original(self, server_args, params, **kwargs)
    group = self.pool_group
    if hasattr(group, "hcu_mla_mamba_schema"):
        from sglang.srt.runtime_context import get_parallel

        suffix = f"_hcu_mla_mamba_v1_tp{get_parallel().tp_size}_{group.hcu_mla_mamba_schema}"
        self.storage.mla_suffix += suffix
        self.storage.mha_suffix += suffix
        counter = _DraftLoadCounter(self.layer_done_counter, group.num_layers - 1)
        for draft in group.hcu_mla_mamba_drafts:
            draft.register_layer_transfer_counter(counter)
    if hasattr(group, "hcu_qwen_schema"):
        from sglang.srt.runtime_context import get_parallel

        namespace = "qsa_gdn" if getattr(group, "hcu_qwen_qsa", False) else "qwen"
        suffix = f"_hcu_{namespace}_v1_tp{get_parallel().tp_size}_{group.hcu_qwen_schema}"
        self.storage.mla_suffix += suffix
        self.storage.mha_suffix += suffix
        counter = _DraftLoadCounter(self.layer_done_counter, group.num_layers - 1)
        for draft in group.hcu_qwen_drafts:
            draft.register_layer_transfer_counter(counter)
        logger.info(
            "HCU Qwen direct L3 enabled: layers=%d, page_size=%d, drafts=%d, suffix=%s",
            group.num_layers,
            group.page_size,
            len(group.hcu_qwen_drafts),
            self.storage.mla_suffix,
        )
    return result


def around_component_keys(original, self, page_keys, transfer):
    from sglang.srt.mem_cache.hicache_storage import PoolName

    group = getattr(self, "mem_pool_host", None)
    if hasattr(group, "hcu_qwen_schema"):
        name = "k" if transfer.name == PoolName.KV else transfer.name
        return [f"{key}_{self.mla_suffix}_{name}" for key in page_keys], 1
    if hasattr(group, "hcu_mla_mamba_schema"):
        if transfer.name == PoolName.DRAFT:
            return [
                f"{key}_{self.mha_suffix}_{PoolName.DRAFT}_{part}"
                for key in page_keys for part in ("k", "v")
            ], 2
        name = "k" if transfer.name == PoolName.KV else transfer.name
        return [f"{key}_{self.mha_suffix}_{name}" for key in page_keys], 1
    return original(self, page_keys, transfer)


def around_build_transfer(original, self, phase, node, keys):
    from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
    from sglang.srt.mem_cache.unified_cache.components.base import LinkerTransferPhase

    if phase == LinkerTransferPhase.OFFLOAD:
        if node is None or not node.hash_value:
            return None
        value = node.component_data[self.component_type].value
        if value is None:
            return None
        return PoolTransfer(
            name=PoolName.MAMBA,
            device_indices=value,
            keys=[node.hash_value[-1]],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
    if not keys:
        return None
    transfer = PoolTransfer(
        name=PoolName.MAMBA,
        keys=[keys[-1]],
        hit_policy=PoolHitPolicy.TRAILING_PAGES,
    )
    if phase == LinkerTransferPhase.LOAD:
        transfer.device_indices = self._alloc_mamba_slot()
    return transfer


def around_update_load(original, self, phase, req, full_transfer, transfer, prefix_len, **kwargs):
    from sglang.srt.mem_cache.unified_cache.components.base import ExternalLinkerLoadPhase

    pool = self.cache.req_to_token_pool
    if phase == ExternalLinkerLoadPhase.ABORT:
        pool.mamba_allocator.free(transfer.device_indices)
        return None
    if phase != ExternalLinkerLoadPhase.PREPARE:
        return original(self, phase, req, full_transfer, transfer, prefix_len, **kwargs)
    if req.kv.holds_mamba:
        pool.mamba_allocator.free(req.kv.mamba_pool_idx.unsqueeze(0))
    req.kv.mamba_pool_idx = transfer.device_indices[0]
    write_pos = pool.mamba_pool.replayssm_write_pos
    if write_pos is not None:
        write_pos[pool.translate_mamba_indices(req.kv.mamba_pool_idx.unsqueeze(0))] = 0
    req.kv.mamba_cow_src_index = None
    req.kv.mamba_needs_clear = False
    return transfer


def before_qsa_index_read(pool, layer_id):
    pool._wait_for_layer(layer_id)


def before_ngram_context(pool, *args, **kwargs):
    counter = getattr(pool, "layer_transfer_counter", None)
    if counter is not None:
        counter.wait_until(0)


def register_hooks(*, register_mamba=True):
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.mem_cache.unified_cache import unified_cache_linker
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    unified_cache_linker._EXTERNAL_LINKER_SUPPORTED_COMPONENTS = (
        unified_cache_linker._EXTERNAL_LINKER_SUPPORTED_COMPONENTS | {ComponentType.MAMBA}
    )
    targets = (
        (
            "hybrid_cache.linker_pool_assembler.resolve_hybrid_device_pool_group",
            around_resolve_pool_group,
        ),
        (
            "storage.mooncake_store.mooncake_direct_linker.MooncakeDirectLinker.__init__",
            around_linker_init,
        ),
        (
            "storage.mooncake_store.mooncake_store."
            "MooncakeStore._get_hybrid_page_component_keys",
            around_component_keys,
        ),
    )
    if register_mamba:
        targets += (
            (
                "unified_cache.components.mamba.MambaComponent.build_external_linker_transfer",
                around_build_transfer,
            ),
            (
                "unified_cache.components.mamba.MambaComponent.update_external_linker_load",
                around_update_load,
            ),
        )
    for target, hook in targets:
        HookRegistry.register(f"sglang.srt.mem_cache.{target}", hook, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.speculative.base_spec_worker.BaseSpecWorker._build_hicache_draft_plan",
        around_build_hicache_draft_plan, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool.get_qsa_compressed_k_buffer",
        before_qsa_index_read, HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.get_ngram_context",
        before_ngram_context, HookType.BEFORE,
    )
    from sglang.srt.mem_cache import qsa_kv_pool

    if hasattr(qsa_kv_pool, "QwenDSATokenToKVPool"):
        HookRegistry.register(
            "sglang.srt.mem_cache.qsa_kv_pool.QwenDSATokenToKVPool.get_dsa_index_k_buffer",
            before_qsa_index_read, HookType.BEFORE,
        )
