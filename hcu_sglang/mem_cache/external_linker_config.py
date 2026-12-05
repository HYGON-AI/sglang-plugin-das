from contextvars import ContextVar


_linker_config = ContextVar("external_linker_config", default=None)


def with_linker_config(original, linker, server_args, *args, **kwargs):
    config = getattr(server_args, "unified_cache_external_linker_config", None)
    if config is None:
        return original(linker, server_args, *args, **kwargs)
    token = _linker_config.set(config)
    try:
        return original(linker, server_args, *args, **kwargs)
    finally:
        _linker_config.reset(token)


def parse_linker_config(original, storage_backend_extra_config):
    config = _linker_config.get()
    return original(storage_backend_extra_config if config is None else config)


def register_hooks(registry, around):
    registry.register(
        "sglang.srt.mem_cache.storage.umbp.umbp_direct_linker.UMBPDirectLinker.__init__",
        with_linker_config,
        around,
    )
    registry.register(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller."
        "HybridCacheController.parse_storage_backend_extra_config",
        parse_linker_config,
        around,
    )
