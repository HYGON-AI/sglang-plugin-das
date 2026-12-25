from __future__ import annotations

import logging
import os

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import HiCacheFile as _NativeHiCacheFile
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig, MetadataCache, PoolName
from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)


class HiCacheFile(_NativeHiCacheFile):
    def __init__(
        self, storage_config: HiCacheStorageConfig, file_path: str = "/tmp/hicache"
    ):
        self.file_path = (
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.get()
            or (storage_config.extra_config or {}).get("file_storage_path")
            or file_path
        )

        self._init_config_suffix(storage_config)
        tp_rank = storage_config.tp_rank
        attn_cp_rank = storage_config.attn_cp_rank

        if not os.path.exists(self.file_path) and tp_rank == 0 and attn_cp_rank == 0:
            os.makedirs(self.file_path, exist_ok=True)
            logger.info(f"Created HiCacheFile storage directory at {self.file_path}")

        # Metadata cache positive lookup toggle & TTL
        enable_cache_raw = None
        if storage_config.extra_config:
            enable_cache_raw = storage_config.extra_config.get("enable_metadata_cache")
        if enable_cache_raw is None:
            enable_cache_raw = (
                envs.SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE.get()
            )

        self.enable_metadata_cache = bool(enable_cache_raw)

        if self.enable_metadata_cache:
            ttl_raw = None
            if storage_config.extra_config:
                ttl_raw = storage_config.extra_config.get("metadata_ttl")
            if ttl_raw is None:
                ttl_raw = envs.SGLANG_HICACHE_FILE_BACKEND_METADATA_TTL.get()

            self.metadata_ttl = float(ttl_raw) if ttl_raw is not None else 5.0
            self.metadata_cache = MetadataCache(self.metadata_ttl)
            self._scan_existing_files_to_metadata_cache()
        else:
            self.metadata_cache = None

        # All LRU / size accounting and disk eviction lives in the evictor so
        # this backend stays a thin raw-bytes store. Imported lazily: the storage
        # package __init__ pulls in the backend factory, which imports this
        # module, so a top-level import here would be circular.
        from sglang.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

        if self._unified_suffixes is not None:
            owned_suffixes = (
                self._unified_suffixes if storage_config.is_storage_writer else ()
            )
        else:
            # Each rank owns its TP-sharded state; selected DCP writers
            # also own their shared MLA shard files.
            owned_suffixes = (self.tp_config_suffix,)
            if storage_config.is_rank_replicated and storage_config.is_storage_writer:
                owned_suffixes += (self.config_suffix,)
        self._evictor = LRUFileEvictor(
            self.file_path,
            owned_suffixes=owned_suffixes,
            tp_rank=tp_rank,
            allow_eviction=not storage_config.kv_sharded_store,
            extra_config=storage_config.extra_config,
            on_evict=(
                self.metadata_cache.remove if self.metadata_cache is not None else None
            ),
        )

    def _get_suffixed_key(self, key: str) -> str:
        # Mamba state is TP-sharded even when the model's MLA KV is replicated.
        if key.endswith(f".{PoolName.MAMBA.value}"):
            return key + self.tp_config_suffix
        return key + self.config_suffix

    def _scan_existing_files_to_metadata_cache(self) -> None:
        try:
            names = os.listdir(self.file_path)
        except FileNotFoundError:
            return
        for fn in names:
            if not fn.endswith(".bin"):
                continue
            stem = fn[:-4]
            # Only files belonging to this rank/model.
            if stem.endswith((self.config_suffix, self.tp_config_suffix)):
                self.metadata_cache.add(stem)



def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("sglang.srt.mem_cache.hicache_storage.HiCacheFile", HiCacheFile, HookType.REPLACE)
