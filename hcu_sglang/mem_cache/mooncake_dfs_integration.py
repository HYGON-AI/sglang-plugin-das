import json
import logging
import os
import time
import uuid

from hcu_sglang.mem_cache.mooncake_compat import supports_feature
from hcu_sglang.mem_cache.mooncake_dfs_health import (
    DFS_HEALTH_CONFIG_KEY,
    MooncakeDfsHealthManager,
)

logger = logging.getLogger(__name__)


def distributed_dfs_enabled():
    return (
        os.environ.get("MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR")
        == "distributed_storage_backend"
    )


def resolve_ssd_offload_path(path, storage_config):
    if distributed_dfs_enabled():
        return path
    if storage_config is not None:
        path = os.path.join(
            path,
            f"rank_{storage_config.dp_rank}_{storage_config.tp_rank}"
            f"_{storage_config.pp_rank}_{storage_config.attn_cp_rank}",
        )
    os.makedirs(path, exist_ok=True)
    return path


def configure_write_replicas(store, extra_config):
    store.write_replica_config = {
        native: extra_config[option]
        for option, native in (
            ("memory_replica_num", "replica_num"),
            ("dfs_replica_num", "dfs_replica_num"),
        )
        if option in extra_config
    }
    if any(type(value) is not int or value < 0 for value in store.write_replica_config.values()):
        raise ValueError("Mooncake replica counts must be nonnegative integers.")
    config = _write_config(store)
    if config is not None and (
        config.replica_num + getattr(config, "dfs_replica_num", 0)
        + getattr(config, "nof_replica_num", 0) == 0
    ):
        raise ValueError("Mooncake writes require at least one replica.")


def _write_config(store):
    policy = getattr(store, "write_replica_config", None)
    if not policy:
        return None
    if store._replicate_config_cls is None:
        raise ValueError("Explicit replica counts require Mooncake ReplicateConfig.")
    config = store._replicate_config_cls()
    for name, value in policy.items():
        if not hasattr(config, name):
            raise ValueError(f"Installed Mooncake ReplicateConfig lacks {name}.")
        setattr(config, name, value)
    return config


def _configured_warmup(store, config):
    key = "sglang_mooncake_store_warmup_key" + uuid.uuid4().hex
    value = bytes(4096)
    for _ in range(10):
        result = store.put(key, value, config)
        if result == 0:
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"Mooncake warmup put failed after 10 attempts, error={result}.")
    for _ in range(10):
        if store.is_exist(key) == 1:
            if store.get(key) != value:
                raise RuntimeError("Mooncake warmup read returned incorrect data.")
            return
        time.sleep(1)
    raise RuntimeError("Mooncake warmup object did not become readable.")


def _warmup(original, store, manager=None):
    config = _write_config(store)
    if config is None:
        return original(store)
    if (
        manager is not None and config.replica_num == 0
        and getattr(config, "nof_replica_num", 0) == 0
        and getattr(config, "dfs_replica_num", 0) > 0
    ):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import SETUP_TIMEOUT

        with manager.dfs_only_warmup_policy(SETUP_TIMEOUT):
            return _configured_warmup(store.store, config)
    return _configured_warmup(store.store, config)


def around_warmup(original, store):
    if not distributed_dfs_enabled():
        return _warmup(original, store)
    if not supports_feature(store.store, "dfs_health"):
        logger.warning(
            "Mooncake package lacks DFS health/policy APIs; using its existing DFS behavior"
        )
        return _warmup(original, store)

    import torch
    from sglang.srt.runtime_context import get_server_args

    from hcu_sglang.mem_cache.mooncake_dfs_health import resolve_dfs_health_config

    config = getattr(store, "_hcu_storage_config", None)
    extra = getattr(config, "extra_config", None) or {}
    try:
        args = get_server_args()
    except ValueError:
        args = None
    distributed = torch.distributed.is_initialized() and any(
        getattr(config, field, 1) > 1 for field in ("tp_size", "attn_cp_size", "pp_size")
    )
    manager = MooncakeDfsHealthManager(
        store.store,
        resolve_dfs_health_config(extra.get(DFS_HEALTH_CONFIG_KEY), args),
        defer_policy_application=distributed,
    )
    store._hcu_dfs_health = manager
    try:
        result = _warmup(original, store, manager)
    except BaseException:
        manager.close()
        store._hcu_dfs_health = None
        raise
    manager.start()
    return result


def around_close(original, store):
    manager = getattr(store, "_hcu_dfs_health", None)
    if manager is not None:
        manager.close()
        store._hcu_dfs_health = None
    return original(store)


def observe_timeout(store, result, capability):
    manager = getattr(store, "_hcu_dfs_health", None)
    code = {"read": -1607, "write": -1606}[capability]
    if manager is not None and (
        result == code if isinstance(result, int) else result is not None and code in result
    ):
        try:
            manager.report_operation_timeout(capability, code)
        except Exception:
            logger.exception("Mooncake DFS timeout policy application failed")


def after_read(result, store, *args, **kwargs):
    observe_timeout(store, result, "read")
    return result


def around_write(original, store, key_strs, buffer_ptrs, buffer_sizes, group_ids=None):
    config = _write_config(store)
    if config is None:
        result = original(store, key_strs, buffer_ptrs, buffer_sizes, group_ids)
    else:
        if group_ids is not None and store._can_use_group_semantics():
            if len(group_ids) != len(key_strs):
                raise ValueError("Mooncake group_ids length must match key_strs length.")
            config.group_ids = group_ids
        put = (
            store.store.batch_put_from_multi_buffers
            if store._uses_multi_buffer(buffer_ptrs) else store.store.batch_put_from
        )
        result = put(key_strs, buffer_ptrs, buffer_sizes, config)
    observe_timeout(store, result, "write")
    return result


def dfs_read_allowed(store):
    manager = getattr(store, "_hcu_dfs_health", None)
    return manager is None or all(manager.local_policy())


def synchronize_policy(store, groups, reduce_attention=None, *, owner=None):
    manager = getattr(store, "_hcu_dfs_health", None)
    if store is None or (manager is None and not distributed_dfs_enabled()):
        return

    import torch

    def reduce(target):
        if reduce_attention is not None:
            reduce_attention(target, torch.distributed.ReduceOp.MIN)
        for group in groups:
            if group is not None and torch.distributed.get_world_size(group) > 1:
                torch.distributed.all_reduce(target, op=torch.distributed.ReduceOp.MIN, group=group)

    owner = store if owner is None else owner
    agreed_store, enabled = getattr(owner, "_hcu_dfs_policy_agreement", (None, None))
    if agreed_store is not store:
        available = int(manager is not None)
        agreement = torch.tensor([available, -available], dtype=torch.int, device="cpu")
        reduce(agreement)
        highest, negative = agreement.tolist()
        if highest != -negative:
            raise ValueError("Mooncake DFS health capability differs across attention/PP ranks")
        enabled = bool(highest)
        owner._hcu_dfs_policy_agreement = store, enabled
    if not enabled:
        return
    if manager is None:
        raise RuntimeError("Mooncake DFS health manager disappeared after startup agreement")

    target = torch.tensor(manager.local_policy(), dtype=torch.int, device="cpu")
    reduce(target)
    policy = tuple(bool(value) for value in target.tolist())
    previous, failures, retry_at = getattr(store, "_hcu_dfs_policy_retry", (None, 0, 0))
    now = time.monotonic()
    if previous == policy and now < retry_at:
        return
    try:
        manager.apply_effective_policy(*policy)
    except Exception:
        failures = failures + 1 if previous == policy else 1
        store._hcu_dfs_policy_retry = (
            policy,
            failures,
            now + min(2 ** min(failures - 1, 5), 30),
        )
        if not getattr(store, "_hcu_dfs_warning_at", None) or now >= store._hcu_dfs_warning_at:
            store._hcu_dfs_warning_at = now + 30
            logger.warning("Mooncake DFS policy update failed for %s", policy, exc_info=True)
    else:
        store._hcu_dfs_policy_retry = (None, 0, 0)


def before_cache_check(cache):
    if cache.linker is not None:
        store = getattr(cache.linker.cache_linker, "storage", None)
    else:
        store = getattr(getattr(cache, "cache_controller", None), "storage_backend", None)
    synchronize_policy(store, (cache.pp_group,), cache._all_reduce_attn_groups, owner=cache)


def before_decode_check(manager):
    controller = manager.cache_controller
    storage = controller.storage_backend
    if getattr(storage, "_hcu_dfs_health", None) is None and not distributed_dfs_enabled():
        return
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    cp_group = getattr(controller, "attn_cp_group", None)
    pp_group = getattr(controller, "pp_group", None)
    synchronize_policy(
        storage,
        (manager.tp_group, cp_group or parallel.attn_cp_group.cpu_group,
         pp_group or parallel.pp_group.cpu_group),
        owner=manager,
    )


def _parse_gpu_id(value):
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
    logger.warning(
        "Mooncake unified DFS buffer pre-allocation skipped: invalid gpu_id %r",
        value,
    )
    return None


def _standalone_env_enabled():
    try:
        from sglang.srt.environ import envs

        return bool(envs.MOONCAKE_STANDALONE_STORAGE.get())
    except Exception:
        value = os.environ.get("MOONCAKE_STANDALONE_STORAGE")
        return value is not None and value.lower() in ("true", "1", "yes", "y")


def _has_store_address(cfg):
    return (
        cfg.get("master_server_address") is not None
        or cfg.get("client_server_address") is not None
    )


def _load_extra_config(raw_config):
    if raw_config is None or raw_config == "":
        return "empty", None
    if isinstance(raw_config, dict):
        return "ok", raw_config
    if isinstance(raw_config, str):
        is_file = raw_config.startswith("@")
        source = raw_config[1:] if is_file else "inline config"
        try:
            if is_file:
                path = raw_config[1:]
                ext = os.path.splitext(path)[1].lower()
                if ext == ".json":
                    with open(path, "r", encoding="utf-8") as fin:
                        parsed = json.load(fin)
                elif ext == ".toml":
                    import tomllib

                    with open(path, "rb") as fin:
                        parsed = tomllib.load(fin)
                elif ext in (".yaml", ".yml"):
                    import yaml

                    with open(path, "r", encoding="utf-8") as fin:
                        parsed = yaml.safe_load(fin)
                else:
                    raise ValueError(f"unsupported config extension {ext!r}")
            else:
                parsed = json.loads(raw_config)
        except Exception as exc:
            logger.warning(
                "Mooncake unified DFS buffer pre-allocation skipped: unable to "
                "inspect extra config (%s): %s",
                source,
                exc,
            )
            return "unknown", None
        if isinstance(parsed, dict):
            return "ok", parsed
        logger.warning(
            "Mooncake unified DFS buffer pre-allocation skipped: unexpected "
            "extra config type %s",
            type(parsed).__name__,
        )
        return "unknown", None
    return "unknown", None


def _path_uses_embedded_mooncake(raw_config):
    status, extra = _load_extra_config(raw_config)
    if status == "unknown":
        return False
    if status == "ok" and _has_store_address(extra):
        return not bool(extra.get("standalone_storage", False))
    if "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH" in os.environ:
        config_path = os.environ["SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"]
        try:
            with open(config_path, "r", encoding="utf-8") as fin:
                file_cfg = json.load(fin)
        except Exception as exc:
            logger.warning(
                "Mooncake unified DFS buffer pre-allocation skipped: unable to "
                "read SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=%r: %s",
                config_path,
                exc,
            )
            return False
        if not isinstance(file_cfg, dict) or not _has_store_address(file_cfg):
            logger.warning(
                "Mooncake unified DFS buffer pre-allocation skipped: config "
                "file %r lacks store server address",
                config_path,
            )
            return False
        return not bool(file_cfg.get("standalone_storage", False))
    if (
        "MOONCAKE_MASTER" not in os.environ
        and "MOONCAKE_CLIENT" not in os.environ
    ):
        return False
    return not _standalone_env_enabled()


def _first_present(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _uses_embedded_mooncake(config, server_args, external_mooncake, hicache_mooncake):
    hicache_raw = _first_present(
        getattr(config, "hicache_storage_backend_extra_config", None),
        getattr(server_args, "hicache_storage_backend_extra_config", None)
        if server_args is not None
        else None,
    )
    if external_mooncake:
        external_raw = _first_present(
            getattr(config, "unified_cache_external_linker_config", None),
            getattr(server_args, "unified_cache_external_linker_config", None)
            if server_args is not None
            else None,
            hicache_raw,
        )
        if _path_uses_embedded_mooncake(external_raw):
            return True
    if hicache_mooncake and _path_uses_embedded_mooncake(hicache_raw):
        return True
    return False


def _is_multi_rank_or_multi_gpu(scheduler, parallel, server_args):
    ps = getattr(scheduler, "ps", None)
    for source in (parallel, ps, server_args, scheduler):
        if source is None:
            continue
        for size_field in ("tp_size", "pp_size", "dp_size", "attn_cp_size"):
            size = getattr(source, size_field, None)
            if isinstance(size, int) and not isinstance(size, bool) and size > 1:
                return True
        for rank_field in ("tp_rank", "pp_rank", "dp_rank", "attn_cp_rank"):
            rank = getattr(source, rank_field, None)
            if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0:
                return True
    try:
        import torch

        if torch.cuda.device_count() > 1:
            return True
    except Exception:
        pass
    return False


def _resolve_prepare_dfs_gpu_id(scheduler):
    memory = None
    device_ctx = None
    parallel = None
    disagg = None
    try:
        from sglang.srt.runtime_context import get_device, get_memory
    except Exception:
        get_device = get_memory = None
    try:
        from sglang.srt.runtime_context import get_disagg, get_parallel
    except Exception:
        get_disagg = get_parallel = None
    if callable(get_memory):
        try:
            memory = get_memory()
        except ValueError:
            memory = None
    if callable(get_device):
        try:
            device_ctx = get_device()
        except ValueError:
            device_ctx = None
    if callable(get_parallel):
        try:
            parallel = get_parallel()
        except ValueError:
            parallel = None
    if callable(get_disagg):
        try:
            disagg = get_disagg()
        except ValueError:
            disagg = None

    server_args = getattr(scheduler, "server_args", None)
    config = memory if memory is not None else (server_args if server_args is not None else scheduler)
    external_enabled = getattr(scheduler, "enable_unified_cache_external_linker", None)
    if external_enabled is None:
        external_enabled = getattr(config, "enable_unified_cache_external_linker", False)
    external_mooncake = (
        bool(external_enabled)
        and getattr(config, "unified_cache_external_linker_backend", None) == "mooncake"
    )
    hicache_enabled = getattr(scheduler, "enable_hierarchical_cache", None)
    if hicache_enabled is None:
        hicache_enabled = getattr(config, "enable_hierarchical_cache", False)
    decode_offload_source = disagg if disagg is not None else (
        server_args if server_args is not None else scheduler
    )
    decode_offload = bool(
        getattr(decode_offload_source, "disaggregation_decode_enable_offload_kvcache", False)
    )
    hicache_mooncake = (
        (bool(hicache_enabled) or decode_offload)
        and getattr(config, "hicache_storage_backend", None) == "mooncake"
    )
    if not (external_mooncake or hicache_mooncake):
        return None

    if not _uses_embedded_mooncake(config, server_args, external_mooncake, hicache_mooncake):
        return None
    buf_env = os.environ.get("MC_STORE_DFS_UNIFIED_BUFFER_SIZE_BYTES")
    if buf_env is not None and buf_env.strip() == "0":
        return None

    ps = getattr(scheduler, "ps", None)
    device = getattr(device_ctx, "device", None) if device_ctx is not None else None
    if device is None:
        device = getattr(ps, "device", None) if ps is not None else None
    if device is None:
        device = getattr(scheduler, "device", None)
    if device is None and server_args is not None:
        device = getattr(server_args, "device", None)
    if device != "cuda":
        return None

    raw_gpu_id = None
    for candidate in (
        getattr(device_ctx, "gpu_id", None) if device_ctx is not None else None,
        getattr(ps, "gpu_id", None) if ps is not None else None,
        getattr(scheduler, "gpu_id", None),
    ):
        if candidate is not None:
            raw_gpu_id = candidate
            break

    if raw_gpu_id is not None:
        return _parse_gpu_id(raw_gpu_id)

    if _is_multi_rank_or_multi_gpu(scheduler, parallel, server_args):
        logger.warning(
            "Mooncake unified DFS buffer pre-allocation skipped: rank gpu_id "
            "unavailable before model load in multi-GPU/multi-rank environment"
        )
        return None

    try:
        import torch

        return _parse_gpu_id(torch.cuda.current_device())
    except Exception:
        logger.warning(
            "Mooncake unified DFS buffer pre-allocation skipped: unable to resolve gpu_id",
            exc_info=True,
        )
        return None


def before_init_model_worker(scheduler):
    try:
        gpu_id = _resolve_prepare_dfs_gpu_id(scheduler)
    except Exception as exc:
        logger.warning(
            "Mooncake unified DFS buffer pre-allocation skipped due to target "
            "resolution error: %s",
            exc,
        )
        return
    if gpu_id is None:
        return
    try:
        from mooncake.store import prepare_dfs_unified_buffer
    except Exception as exc:
        logger.warning(
            "Mooncake unified DFS buffer pre-allocation unavailable: %s", exc
        )
        return
    try:
        tic = time.perf_counter()
        ret = prepare_dfs_unified_buffer(gpu_id)
        elapsed = time.perf_counter() - tic
        if ret == 0:
            logger.info(
                "Mooncake unified DFS buffer preparation returned 0 for gpu %s in %.2fs",
                gpu_id,
                elapsed,
            )
        else:
            logger.warning(
                "Mooncake unified DFS buffer pre-allocation returned %s for gpu %s "
                "in %.2fs, falling back to the late allocation",
                ret,
                gpu_id,
                elapsed,
            )
    except Exception as exc:
        logger.warning(
            "Mooncake unified DFS buffer pre-allocation failed, falling back "
            "to the late allocation: %s",
            exc,
        )


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.mem_cache.cpu_cache import _make_hook
    from hcu_sglang.mem_cache.cpu_cache_methods import MooncakeStore

    store_module = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
    store = store_module + ".MooncakeStore"
    store_init = _make_hook(store_module, "MooncakeStore", MooncakeStore, "__init__", ())
    for target, fn, kind in (
        (
            "sglang.srt.managers.scheduler.Scheduler.init_model_worker",
            before_init_model_worker,
            HookType.BEFORE,
        ),
        (store + ".__init__", store_init, HookType.AROUND),
        (store + ".warmup", around_warmup, HookType.AROUND),
        (store + ".close", around_close, HookType.AROUND),
        (store + "._get_batch_zero_copy_impl", after_read, HookType.AFTER),
        (store + "._put_batch_zero_copy_impl", around_write, HookType.AROUND),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.check_hicache_events",
            before_cache_check,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.disaggregation.decode_kvcache_offload_manager.DecodeKVCacheOffloadManager.check_offload_progress",
            before_decode_check,
            HookType.BEFORE,
        ),
    ):
        HookRegistry.register(target, fn, kind)
