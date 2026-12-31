# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import functools
import json
import os
from pathlib import Path
from queue import Queue
import sys
import tempfile
import threading
import time
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import (
    dsa_layer_split_linker,
    mooncake_compat,
    mooncake_dfs_integration,
    mooncake_reads,
)

ROOT = Path(__file__).resolve().parents[1]


def _fake_torch(
    hip_version: str | None = "6.2.0",
    current_device: int = 3,
    device_count: int = 1,
):
    return SimpleNamespace(
        version=SimpleNamespace(hip=hip_version),
        cuda=SimpleNamespace(
            current_device=lambda: current_device,
            device_count=lambda: device_count,
        ),
    )


def _runtime_context_module(
    memory=None,
    device=None,
    parallel=None,
    disagg=None,
    *,
    raise_value_error: bool = False,
):
    def _wrap(val):
        def getter():
            if raise_value_error:
                raise ValueError("runtime context not initialized")
            return val

        return getter

    return SimpleNamespace(
        get_memory=_wrap(memory),
        get_device=_wrap(device),
        get_parallel=_wrap(parallel),
        get_disagg=_wrap(disagg),
    )


class _RealLikeHookRegistry:
    """Minimal replica of SGLang HookRegistry._wrap_fn with __wrapped__ preservation."""

    class HookType:
        BEFORE = "BEFORE"
        AFTER = "AFTER"
        AROUND = "AROUND"
        REPLACE = "REPLACE"

    def __init__(self):
        self._hooks: dict[str, list[tuple[str, object]]] = {}

    def register(self, target: str, fn, kind: str) -> None:
        self._hooks.setdefault(target, []).append((kind, fn))

    def apply_to(self, target_map: dict[str, tuple[type, str]]) -> None:
        for target, (owner, attr) in target_map.items():
            entries = self._hooks.get(target, [])
            fn = getattr(owner, attr)
            for kind, hook in entries:
                fn = self._wrap(fn, hook, kind)
            setattr(owner, attr, fn)

    @classmethod
    def _wrap(cls, original_fn, hook, kind: str):
        if kind == cls.HookType.BEFORE:
            @functools.wraps(original_fn)
            def wrapper(*args, **kwargs):
                hook(*args, **kwargs)
                return original_fn(*args, **kwargs)

            wrapper.__wrapped__ = original_fn
            return wrapper
        if kind == cls.HookType.AROUND:
            @functools.wraps(original_fn)
            def wrapper(*args, **kwargs):
                return hook(original_fn, *args, **kwargs)

            wrapper.__wrapped__ = original_fn
            return wrapper
        if kind == cls.HookType.AFTER:
            @functools.wraps(original_fn)
            def wrapper(*args, **kwargs):
                result = original_fn(*args, **kwargs)
                return hook(result, *args, **kwargs)

            wrapper.__wrapped__ = original_fn
            return wrapper
        raise ValueError(kind)


class TestPrepareDfsUnifiedBufferHook(unittest.TestCase):
    def setUp(self):
        env = dict(os.environ)
        for key in (
            "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH",
            "MOONCAKE_STANDALONE_STORAGE",
            "MOONCAKE_CLIENT",
            "MC_STORE_DFS_UNIFIED_BUFFER_SIZE_BYTES",
        ):
            env.pop(key, None)
        env["MOONCAKE_MASTER"] = "127.0.0.1:50051"
        patcher = patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_prepares_buffer_before_model_load_for_direct_mooncake(self):
        prepare = Mock(return_value=0)
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=5)
        scheduler = SimpleNamespace(enable_unified_cache_external_linker=True)
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": _runtime_context_module(memory, device),
                "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
            },
        ):
            with self.assertLogs(mooncake_dfs_integration.logger, level="INFO") as logs:
                mooncake_dfs_integration.before_init_model_worker(scheduler)
        prepare.assert_called_once_with(5)
        self.assertTrue(
            any("preparation returned 0 for gpu 5" in line for line in logs.output)
        )

    def test_legacy_das_uses_ps_gpu_id_instead_of_default_current_device_zero(self):
        prepare = Mock(return_value=0)
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda")
        scheduler = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            ps=SimpleNamespace(gpu_id=3, tp_size=8, tp_rank=3),
        )
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": _runtime_context_module(memory, device),
                "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
                "torch": _fake_torch("6.2.0", current_device=0, device_count=8),
            },
        ):
            mooncake_dfs_integration.before_init_model_worker(scheduler)
        prepare.assert_called_once_with(3)

    def test_skips_in_multi_gpu_when_rank_gpu_id_unavailable(self):
        prepare = Mock(return_value=0)
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda")
        parallel = SimpleNamespace(tp_size=8, tp_rank=2)
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": _runtime_context_module(
                    memory, device, parallel=parallel
                ),
                "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
                "torch": _fake_torch("6.2.0", current_device=0, device_count=8),
            },
        ):
            with self.assertLogs(mooncake_dfs_integration.logger, level="WARNING") as logs:
                mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
        prepare.assert_not_called()
        self.assertTrue(any("multi-GPU/multi-rank" in line for line in logs.output))

    def test_prepares_buffer_for_hicache_decode_offload_and_server_args_fallback(self):
        for flags in (
            {"enable_hierarchical_cache": True, "disaggregation_decode_enable_offload_kvcache": False},
            {"enable_hierarchical_cache": False, "disaggregation_decode_enable_offload_kvcache": True},
        ):
            with self.subTest(flags=flags):
                prepare = Mock(return_value=0)
                scheduler = SimpleNamespace(
                    server_args=SimpleNamespace(
                        enable_unified_cache_external_linker=False,
                        unified_cache_external_linker_backend=None,
                        hicache_storage_backend="mooncake",
                        device="cuda",
                        **flags,
                    ),
                    gpu_id=2,
                )
                with patch.dict(
                    sys.modules,
                    {
                        "sglang.srt.runtime_context": _runtime_context_module(
                            raise_value_error=True
                        ),
                        "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
                    },
                ):
                    mooncake_dfs_integration.before_init_model_worker(scheduler)
                prepare.assert_called_once_with(2)

    def test_skips_standalone_zero_buffer_non_mooncake_or_non_cuda(self):
        base_memory = dict(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        cases = [
            ({**base_memory, "enable_unified_cache_external_linker": False}, SimpleNamespace(device="cuda", gpu_id=0), {}),
            ({**base_memory, "unified_cache_external_linker_backend": "umbp"}, SimpleNamespace(device="cuda", gpu_id=0), {}),
            (base_memory, SimpleNamespace(device="cpu", gpu_id=0), {}),
            (base_memory, SimpleNamespace(device="cuda", gpu_id=0), {"MOONCAKE_STANDALONE_STORAGE": "1"}),
            (base_memory, SimpleNamespace(device="cuda", gpu_id=0), {"MOONCAKE_STANDALONE_STORAGE": "y"}),
            (base_memory, SimpleNamespace(device="cuda", gpu_id=0), {"MOONCAKE_STANDALONE_STORAGE": "Y"}),
            (
                {
                    **base_memory,
                    "unified_cache_external_linker_config": (
                        '{"standalone_storage": true, "client_server_address": "127.0.0.1:50052"}'
                    ),
                },
                SimpleNamespace(device="cuda", gpu_id=0),
                {},
            ),
            (
                {**base_memory, "unified_cache_external_linker_config": "   "},
                SimpleNamespace(device="cuda", gpu_id=0),
                {},
            ),
            (base_memory, SimpleNamespace(device="cuda", gpu_id=0), {"MC_STORE_DFS_UNIFIED_BUFFER_SIZE_BYTES": "0"}),
        ]
        for mem_fields, device, env in cases:
            with self.subTest(mem=mem_fields, device=device, env=env):
                prepare = Mock(return_value=0)
                with (
                    patch.dict(os.environ, env, clear=False),
                    patch.dict(
                        sys.modules,
                        {
                            "sglang.srt.runtime_context": _runtime_context_module(
                                SimpleNamespace(**mem_fields), device
                            ),
                            "mooncake.store": SimpleNamespace(
                                prepare_dfs_unified_buffer=prepare
                            ),
                        },
                    ),
                ):
                    mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
                prepare.assert_not_called()

    def test_malformed_gpu_id_or_resolution_error_never_blocks_startup(self):
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        prepare = Mock(return_value=0)
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": _runtime_context_module(
                    memory, SimpleNamespace(device="cuda", gpu_id="cuda:3")
                ),
                "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
            },
        ):
            mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
        prepare.assert_called_once_with(3)

        prepare.reset_mock()
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": _runtime_context_module(
                    memory, SimpleNamespace(device="cuda", gpu_id="bad-gpu")
                ),
                "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
            },
        ):
            with self.assertLogs(mooncake_dfs_integration.logger, level="WARNING"):
                mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
        prepare.assert_not_called()

        def boom():
            raise RuntimeError("broken context")

        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": SimpleNamespace(
                    get_memory=boom, get_device=boom
                ),
                "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
            },
        ):
            with self.assertLogs(mooncake_dfs_integration.logger, level="WARNING"):
                mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
        prepare.assert_not_called()

    def test_legacy_mooncake_missing_prepare_api_warns_without_failing(self):
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=1)
        legacy_store_mod = types.ModuleType("mooncake.store")
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.runtime_context": _runtime_context_module(memory, device),
                "mooncake.store": legacy_store_mod,
            },
        ):
            with self.assertLogs(mooncake_dfs_integration.logger, level="WARNING") as logs:
                mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
        self.assertTrue(any("pre-allocation unavailable" in line for line in logs.output))

    def test_prepare_nonzero_or_exception_warns_without_blocking_startup(self):
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=4)
        for outcome in (-1, RuntimeError("thp unavailable")):
            with self.subTest(outcome=outcome):
                prepare = Mock(
                    side_effect=outcome if isinstance(outcome, Exception) else None,
                    return_value=outcome if not isinstance(outcome, Exception) else 0,
                )
                with patch.dict(
                    sys.modules,
                    {
                        "sglang.srt.runtime_context": _runtime_context_module(
                            memory, device
                        ),
                        "mooncake.store": SimpleNamespace(
                            prepare_dfs_unified_buffer=prepare
                        ),
                    },
                ):
                    with self.assertLogs(
                        mooncake_dfs_integration.logger, level="WARNING"
                    ) as logs:
                        mooncake_dfs_integration.before_init_model_worker(
                            SimpleNamespace()
                        )
                prepare.assert_called_once_with(4)
                self.assertTrue(any("late allocation" in line for line in logs.output))

    def test_file_based_standalone_configs_and_config_path_skip_prepare(self):
        base_memory = dict(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            json_standalone = tmp / "standalone.json"
            json_standalone.write_text(
                json.dumps({"standalone_storage": True, "client_server_address": "127.0.0.1:50052"}),
                encoding="utf-8",
            )
            json_embedded = tmp / "embedded.json"
            json_embedded.write_text(
                json.dumps({"standalone_storage": False, "master_server_address": "127.0.0.1:50051"}),
                encoding="utf-8",
            )
            json_no_addr = tmp / "empty.json"
            json_no_addr.write_text("{}", encoding="utf-8")
            toml_standalone = tmp / "standalone.toml"
            toml_standalone.write_text(
                'standalone_storage = true\nclient_server_address = "127.0.0.1:50052"\n',
                encoding="utf-8",
            )
            yaml_standalone = tmp / "standalone.yaml"
            yaml_standalone.write_text(
                "standalone_storage: true\nclient_server_address: 127.0.0.1:50052\n",
                encoding="utf-8",
            )

            skip_cases = [
                ("at_json", {**base_memory, "unified_cache_external_linker_config": f"@{json_standalone}"}, {}),
                ("at_toml", {**base_memory, "unified_cache_external_linker_config": f"@{toml_standalone}"}, {}),
                ("at_yaml", {**base_memory, "unified_cache_external_linker_config": f"@{yaml_standalone}"}, {}),
                ("at_missing", {**base_memory, "unified_cache_external_linker_config": f"@{tmp / 'missing.json'}"}, {}),
                ("fallback_hicache_cfg", {**base_memory, "hicache_storage_backend_extra_config": f"@{json_standalone}"}, {}),
                ("env_config_path_standalone", base_memory, {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": str(json_standalone)}),
                ("env_config_path_empty_str", base_memory, {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": ""}),
                ("env_config_path_no_addr", base_memory, {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": str(json_no_addr)}),
                ("env_config_path_missing", base_memory, {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": str(tmp / "nope.json")}),
                ("env_missing_addresses", base_memory, {}),
                (
                    "addressless_extra_and_missing_env_addresses",
                    {**base_memory, "unified_cache_external_linker_config": '{"standalone_storage": true}'},
                    {},
                ),
                (
                    "env_client_only_standalone",
                    base_memory,
                    {"MOONCAKE_CLIENT": "127.0.0.1:50052", "MOONCAKE_STANDALONE_STORAGE": "y"},
                ),
            ]
            for label, mem_fields, env in skip_cases:
                with self.subTest(case=label):
                    prepare = Mock(return_value=0)
                    clean_env = dict(os.environ)
                    for key in (
                        "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH",
                        "MOONCAKE_STANDALONE_STORAGE",
                        "MOONCAKE_MASTER",
                        "MOONCAKE_CLIENT",
                    ):
                        clean_env.pop(key, None)
                    clean_env.update(env)
                    with (
                        patch.dict(os.environ, clean_env, clear=True),
                        patch.dict(
                            sys.modules,
                            {
                                "sglang.srt.runtime_context": _runtime_context_module(
                                    SimpleNamespace(**mem_fields), device
                                ),
                                "mooncake.store": SimpleNamespace(
                                    prepare_dfs_unified_buffer=prepare
                                ),
                            },
                        ),
                    ):
                        mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
                    prepare.assert_not_called()

            run_cases = [
                ("env_config_path_embedded", base_memory, {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": str(json_embedded)}),
                (
                    "extra_config_master_overrides_env",
                    {**base_memory, "unified_cache_external_linker_config": f"@{json_embedded}"},
                    {"MOONCAKE_STANDALONE_STORAGE": "1"},
                ),
                (
                    "addressless_extra_does_not_override_file",
                    {**base_memory, "unified_cache_external_linker_config": '{"standalone_storage": true}'},
                    {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": str(json_embedded)},
                ),
                (
                    "addressless_extra_does_not_override_env_master",
                    {**base_memory, "unified_cache_external_linker_config": '{"standalone_storage": true}'},
                    {"MOONCAKE_MASTER": "127.0.0.1:50051"},
                ),
                (
                    "addressless_extra_env_client_embedded",
                    {**base_memory, "unified_cache_external_linker_config": '{"standalone_storage": true}'},
                    {"MOONCAKE_CLIENT": "127.0.0.1:50052"},
                ),
                (
                    "env_bool_non_official_enable",
                    base_memory,
                    {"MOONCAKE_MASTER": "127.0.0.1:50051", "MOONCAKE_STANDALONE_STORAGE": "enable"},
                ),
                (
                    "env_bool_whitespace_y_matches_official_invalid",
                    base_memory,
                    {"MOONCAKE_MASTER": "127.0.0.1:50051", "MOONCAKE_STANDALONE_STORAGE": " Y "},
                ),
            ]
            # SGLang 1.0's official EnvBool accepts "on"; 0.5.22's does not. The hook
            # follows the official parser, so "on" skips the early prepare only on 1.0.
            on_case = (
                "env_bool_non_official_on",
                base_memory,
                {"MOONCAKE_MASTER": "127.0.0.1:50051", "MOONCAKE_STANDALONE_STORAGE": "on"},
            )
            try:
                from sglang.srt.environ import envs as _envs

                with patch.dict(os.environ, {"MOONCAKE_STANDALONE_STORAGE": "on"}):
                    _on_is_true = bool(_envs.MOONCAKE_STANDALONE_STORAGE.get())
            except Exception:
                _on_is_true = False
            (skip_cases if _on_is_true else run_cases).append(on_case)
            for label, mem_fields, env in run_cases:
                with self.subTest(case=label):
                    prepare = Mock(return_value=0)
                    clean_env = dict(os.environ)
                    for key in (
                        "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH",
                        "MOONCAKE_STANDALONE_STORAGE",
                        "MOONCAKE_MASTER",
                        "MOONCAKE_CLIENT",
                    ):
                        clean_env.pop(key, None)
                    clean_env.update(env)
                    with (
                        patch.dict(os.environ, clean_env, clear=True),
                        patch.dict(
                            sys.modules,
                            {
                                "sglang.srt.runtime_context": _runtime_context_module(
                                    SimpleNamespace(**mem_fields), device
                                ),
                                "mooncake.store": SimpleNamespace(
                                    prepare_dfs_unified_buffer=prepare
                                ),
                            },
                        ),
                    ):
                        mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
                    prepare.assert_called_once_with(2)

            prepare = Mock(return_value=0)
            bad_inline = '{"tenant_id": "secret-tenant-token", broken'
            with (
                patch.dict(
                    sys.modules,
                    {
                        "sglang.srt.runtime_context": _runtime_context_module(
                            SimpleNamespace(
                                **{**base_memory, "unified_cache_external_linker_config": bad_inline}
                            ),
                            device,
                        ),
                        "mooncake.store": SimpleNamespace(
                            prepare_dfs_unified_buffer=prepare
                        ),
                    },
                ),
                self.assertLogs(mooncake_dfs_integration.logger, level="WARNING") as logs,
            ):
                mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
            prepare.assert_not_called()
            self.assertFalse(any("secret-tenant-token" in line for line in logs.output))


class TestDfsH2dWarmupCapabilityAndThreads(unittest.TestCase):
    def test_compat_negotiates_dfs_h2d_warmup(self):
        legacy = SimpleNamespace()
        supported = SimpleNamespace(warmup_dfs_h2d=lambda dev: 0)
        standalone = SimpleNamespace(
            warmup_dfs_h2d=lambda dev: 0,
            get_capabilities=lambda: {"features": {"dfs_h2d_warmup": False}},
        )
        legacy_standalone = SimpleNamespace(
            warmup_dfs_h2d=lambda dev: 0,
            get_capabilities=lambda: {
                "client_mode": "standalone",
                "features": {"dfs_prefetch": False},
            },
        )
        self.assertFalse(mooncake_compat.supports_feature(legacy, "dfs_h2d_warmup"))
        self.assertTrue(mooncake_compat.supports_feature(supported, "dfs_h2d_warmup"))
        self.assertFalse(mooncake_compat.supports_feature(standalone, "dfs_h2d_warmup"))
        self.assertFalse(mooncake_compat.supports_feature(legacy_standalone, "dfs_h2d_warmup"))

    def test_load_thread_warms_before_consuming_first_task_and_constructor_waits(self):
        for outcome in (0, -1, RuntimeError("warm-up failed")):
            with self.subTest(outcome=outcome):
                entered = threading.Event()
                release = threading.Event()
                consumed = threading.Event()
                devices, threads = [], []

                class _ObservedQueue(Queue):
                    def get(self, *args, **kwargs):
                        consumed.set()
                        return super().get(*args, **kwargs)

                def warmup(device):
                    devices.append(device)
                    threads.append(threading.get_ident())
                    entered.set()
                    self.assertTrue(release.wait(timeout=10))
                    if isinstance(outcome, Exception):
                        raise outcome
                    return outcome

                class _FakeLinker:
                    def __init__(self, server_args, params):
                        self.storage = SimpleNamespace(
                            store=SimpleNamespace(warmup_dfs_h2d=warmup)
                        )
                        self.load_queue = _ObservedQueue()
                        self.load_queue.put(None)
                        self.load_thread = threading.Thread(
                            target=self.load_thread_func,
                            daemon=True,
                        )
                        self.load_thread.start()

                    def load_thread_func(self):
                        task = self.load_queue.get()
                        if task is None:
                            return

                registry = _RealLikeHookRegistry()
                registry.register("L.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
                registry.register(
                    "L.load_thread_func",
                    mooncake_reads.before_load_thread_func,
                    registry.HookType.BEFORE,
                )
                registry.apply_to(
                    {
                        "L.__init__": (_FakeLinker, "__init__"),
                        "L.load_thread_func": (_FakeLinker, "load_thread_func"),
                    }
                )

                init_done = threading.Event()
                init_errors = []
                holder = []

                def run_init():
                    try:
                        with (
                            patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 3)}),
                            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
                        ):
                            holder.append(_FakeLinker(SimpleNamespace(), SimpleNamespace()))
                    except BaseException as exc:
                        init_errors.append(exc)
                    finally:
                        init_done.set()

                caller = threading.Thread(target=run_init, daemon=True)
                caller.start()

                self.assertTrue(entered.wait(timeout=10))
                self.assertFalse(init_done.is_set())
                self.assertFalse(consumed.is_set())
                release.set()
                self.assertTrue(init_done.wait(timeout=10))
                linker = holder[0]
                linker.load_thread.join(timeout=10)

                self.assertEqual(init_errors, [])
                self.assertFalse(linker.load_thread.is_alive())
                self.assertEqual(devices, [3])
                self.assertNotEqual(threads, [caller.ident])
                self.assertEqual(threads, [linker.load_thread.ident])
                self.assertTrue(consumed.is_set())

    def test_capabilities_error_skips_warmup_without_breaking_init(self):
        def broken_caps():
            raise RuntimeError("get_capabilities failed")

        store = SimpleNamespace(
            warmup_dfs_h2d=Mock(return_value=0),
            batch_get_into_layouts=Mock(return_value=[]),
            get_capabilities=broken_caps,
        )
        linker = SimpleNamespace(storage=SimpleNamespace(store=store))
        with (
            patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 2)}),
            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
            self.assertLogs(mooncake_reads.logger, level="WARNING") as logs,
        ):
            mooncake_reads.around_init(Mock(), linker, SimpleNamespace(), SimpleNamespace())
        store.warmup_dfs_h2d.assert_not_called()
        self.assertEqual(linker._hcu_mooncake_read_options, (False, False))
        self.assertTrue(any("dfs_h2d_warmup capability check failed" in line for line in logs.output))
        self.assertTrue(any("read_layout capability check failed" in line for line in logs.output))

    def test_load_thread_warmup_timeout_fails_fast(self):
        entered = threading.Event()
        release = threading.Event()

        def stalled_warmup(_device):
            entered.set()
            release.wait(timeout=5)
            return 0

        class _BlockedLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(
                    store=SimpleNamespace(warmup_dfs_h2d=stalled_warmup)
                )
                self.load_thread = threading.Thread(
                    target=self.load_thread_func, daemon=True
                )
                self.load_thread.start()

            def load_thread_func(self):
                return

        registry = _RealLikeHookRegistry()
        registry.register("L.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
        registry.register(
            "L.load_thread_func",
            mooncake_reads.before_load_thread_func,
            registry.HookType.BEFORE,
        )
        registry.apply_to(
            {
                "L.__init__": (_BlockedLinker, "__init__"),
                "L.load_thread_func": (_BlockedLinker, "load_thread_func"),
            }
        )

        linker = _BlockedLinker.__new__(_BlockedLinker)
        try:
            with (
                patch.object(mooncake_reads, "LOAD_IO_WARMUP_TIMEOUT_S", 0.05),
                patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 1)}),
                patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
            ):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    linker.__init__(SimpleNamespace(), SimpleNamespace())
            self.assertTrue(entered.is_set())
        finally:
            release.set()
            if hasattr(linker, "load_thread"):
                linker.load_thread.join(timeout=5)

    def test_constructor_capability_error_abandons_entered_hook_and_serves_reads(self):
        consumed = threading.Event()
        warmup = Mock(return_value=0)

        def broken_caps():
            raise RuntimeError("transient capability failure on constructor thread")

        class _FlakyCapsLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(
                    store=SimpleNamespace(
                        warmup_dfs_h2d=warmup,
                        get_capabilities=broken_caps,
                    )
                )
                self.load_queue = Queue()
                self.load_thread = threading.Thread(
                    target=self.load_thread_func, daemon=True
                )
                self.load_thread.start()
                if not self._hcu_load_thread_warmup_state.entered.wait(timeout=5):
                    raise AssertionError("load thread did not enter hook")

            def load_thread_func(self):
                task = self.load_queue.get(timeout=5)
                if task == "work":
                    consumed.set()

        registry = _RealLikeHookRegistry()
        registry.register("L.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
        registry.register(
            "L.load_thread_func",
            mooncake_reads.before_load_thread_func,
            registry.HookType.BEFORE,
        )
        registry.apply_to(
            {
                "L.__init__": (_FlakyCapsLinker, "__init__"),
                "L.load_thread_func": (_FlakyCapsLinker, "load_thread_func"),
            }
        )

        with (
            patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 1)}),
            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
            self.assertLogs(mooncake_reads.logger, level="WARNING"),
        ):
            linker = _FlakyCapsLinker(SimpleNamespace(), SimpleNamespace())
        try:
            self.assertTrue(linker._hcu_load_thread_warmup_state.abandoned)
            linker.load_queue.put("work")
            self.assertTrue(consumed.wait(timeout=5))
            warmup.assert_not_called()
        finally:
            linker.load_thread.join(timeout=5)

    def test_late_constructor_failure_after_load_thread_start_never_runs_warmup(self):
        warmup = Mock(return_value=0)
        exited = threading.Event()

        class _LateFailingLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=warmup))
                self.load_thread = threading.Thread(
                    target=self.load_thread_func, daemon=True
                )
                self.load_thread.start()
                if not self._hcu_load_thread_warmup_state.entered.wait(timeout=5):
                    raise AssertionError("load thread did not enter hook")
                raise RuntimeError("offload thread start failed")

            def load_thread_func(self):
                exited.set()

        registry = _RealLikeHookRegistry()
        registry.register("L.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
        registry.register(
            "L.load_thread_func",
            mooncake_reads.before_load_thread_func,
            registry.HookType.BEFORE,
        )
        registry.apply_to(
            {
                "L.__init__": (_LateFailingLinker, "__init__"),
                "L.load_thread_func": (_LateFailingLinker, "load_thread_func"),
            }
        )

        linker = _LateFailingLinker.__new__(_LateFailingLinker)
        try:
            with (
                patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 2)}),
                patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
            ):
                with self.assertRaisesRegex(RuntimeError, "offload thread start failed"):
                    linker.__init__(SimpleNamespace(), SimpleNamespace())
            self.assertTrue(linker._hcu_load_thread_warmup_state.abandoned)
            self.assertTrue(exited.wait(timeout=5))
            warmup.assert_not_called()
        finally:
            if hasattr(linker, "load_thread"):
                linker.load_thread.join(timeout=5)

    def test_failure_before_warmup_permission_releases_load_thread(self):
        for target, failure in (
            ("apply_storage_layout", RuntimeError("storage layout failed")),
            ("supports_feature", KeyboardInterrupt("capability probe interrupted")),
        ):
            with self.subTest(target=target):
                warmup = Mock(return_value=0)
                store = SimpleNamespace(warmup_dfs_h2d=warmup)
                linker = SimpleNamespace()

                def constructor(linker, server_args, params):
                    linker.storage = SimpleNamespace(store=store)
                    linker.load_thread = threading.Thread(
                        target=mooncake_reads.before_load_thread_func,
                        args=(linker,),
                        daemon=True,
                    )
                    linker.load_thread.start()
                    self.assertTrue(linker._hcu_load_thread_warmup_state.entered.wait(5))

                try:
                    with (
                        patch.object(mooncake_reads, "_resolve_hip_device_id", return_value=2),
                        patch.object(mooncake_reads, "apply_storage_layout"),
                        patch.object(mooncake_reads, target, side_effect=failure),
                        self.assertRaises(type(failure)) as caught,
                    ):
                        mooncake_reads.around_init(
                            constructor, linker, SimpleNamespace(), SimpleNamespace()
                        )
                    self.assertIs(caught.exception, failure)
                    state = linker._hcu_load_thread_warmup_state
                    self.assertTrue(state.abandoned)
                    self.assertTrue(state.proceed.is_set())
                    self.assertTrue(state.ready.wait(5))
                    warmup.assert_not_called()
                finally:
                    if hasattr(linker, "load_thread"):
                        state = linker._hcu_load_thread_warmup_state
                        with state.lock:
                            state.abandoned = True
                            state.proceed.set()
                        linker.load_thread.join(timeout=5)

    def test_late_load_thread_hook_is_abandoned_and_does_not_run_unsupervised(self):
        allow_enter = threading.Event()
        consumed = threading.Event()
        warmup = Mock(return_value=0)

        class _DelayedStartLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=warmup))
                self.load_queue = Queue()
                self.load_thread = threading.Thread(target=self._trampoline, daemon=True)
                self.load_thread.start()

            def _trampoline(self):
                allow_enter.wait(timeout=5)
                self.load_thread_func()

            def load_thread_func(self):
                task = self.load_queue.get(timeout=5)
                if task == "work":
                    consumed.set()

        registry = _RealLikeHookRegistry()
        registry.register("L.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
        registry.register(
            "L.load_thread_func",
            mooncake_reads.before_load_thread_func,
            registry.HookType.BEFORE,
        )
        registry.apply_to(
            {
                "L.__init__": (_DelayedStartLinker, "__init__"),
                "L.load_thread_func": (_DelayedStartLinker, "load_thread_func"),
            }
        )

        with (
            patch.object(mooncake_reads, "POOL_SPINUP_TIMEOUT_S", 0.05),
            patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 2)}),
            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
            self.assertLogs(mooncake_reads.logger, level="WARNING") as logs,
        ):
            linker = _DelayedStartLinker(SimpleNamespace(), SimpleNamespace())
        try:
            self.assertTrue(any("did not run within" in line for line in logs.output))
            linker.load_queue.put("work")
            allow_enter.set()
            self.assertTrue(consumed.wait(timeout=5))
            warmup.assert_not_called()
        finally:
            allow_enter.set()
            linker.load_thread.join(timeout=5)

    def test_resolve_hip_device_prefers_runtime_context_gpu_id_and_warns_on_mismatch(self):
        with patch.dict(
            sys.modules,
            {
                "torch": _fake_torch("6.2.0", current_device=0),
                "sglang.srt.runtime_context": _runtime_context_module(
                    device=SimpleNamespace(device="cuda", gpu_id=5)
                ),
            },
        ):
            with self.assertLogs(mooncake_reads.logger, level="WARNING") as logs:
                resolved = mooncake_reads._resolve_hip_device_id()
        self.assertEqual(resolved, 5)
        self.assertTrue(any("device mismatch" in line for line in logs.output))

    def test_worker_timeout_error_does_not_cancel_remaining_workers(self):
        second_started = threading.Event()
        second_finished = threading.Event()
        calls = []
        lock = threading.Lock()

        def warmup(device):
            with lock:
                idx = len(calls)
                calls.append(device)
            if idx == 0:
                raise TimeoutError("worker transient timeout")
            second_started.set()
            time.sleep(0.05)
            second_finished.set()
            return 0

        with ThreadPoolExecutor(max_workers=2) as executor:
            linker = SimpleNamespace(
                storage=SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=warmup)),
                load_io_executor=executor,
                load_threads=2,
            )
            with self.assertLogs(mooncake_reads.logger, level="WARNING") as logs:
                mooncake_reads._warm_load_io_pool(linker, 4)

        self.assertTrue(second_started.is_set())
        self.assertTrue(second_finished.is_set())
        self.assertEqual(calls, [4, 4])
        self.assertFalse(any("total deadline" in line for line in logs.output))

    def test_legacy_store_without_warmup_does_not_wait_on_missing_hook(self):
        stop = threading.Event()

        class _UnhookedLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(store=SimpleNamespace())
                self.load_thread = threading.Thread(target=stop.wait, daemon=True)
                self.load_thread.start()

        linker = _UnhookedLinker.__new__(_UnhookedLinker)
        started = time.monotonic()
        try:
            with (
                patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 1)}),
                patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
            ):
                mooncake_reads.around_init(
                    _UnhookedLinker.__init__, linker, SimpleNamespace(), SimpleNamespace()
                )
        finally:
            stop.set()
            linker.load_thread.join(timeout=5)
        self.assertLess(time.monotonic() - started, 1.0)

    def test_every_load_io_worker_is_warmed_without_stalling_on_failure(self):
        for outcome in (0, -1, RuntimeError("warm-up failed")):
            with self.subTest(outcome=outcome):
                seen, calls = set(), []
                lock = threading.Lock()

                def warmup(device):
                    with lock:
                        seen.add(threading.get_ident())
                        calls.append(device)
                        first = len(calls) == 1
                    if first and isinstance(outcome, Exception):
                        raise outcome
                    return outcome if first else 0

                workers = 4
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    linker = SimpleNamespace(
                        storage=SimpleNamespace(
                            store=SimpleNamespace(warmup_dfs_h2d=warmup)
                        ),
                        load_io_executor=executor,
                        load_threads=workers,
                    )
                    started = time.monotonic()
                    mooncake_reads._warm_load_io_pool(linker, 2)
                    elapsed = time.monotonic() - started

                self.assertEqual(calls, [2] * workers)
                self.assertEqual(len(seen), workers)
                self.assertNotIn(threading.get_ident(), seen)
                self.assertLess(elapsed, 5.0)

    def test_load_io_pool_prefers_real_max_workers_to_avoid_cold_workers(self):
        seen, calls = set(), []
        lock = threading.Lock()

        def warmup(device):
            with lock:
                seen.add(threading.get_ident())
                calls.append(device)
            return 0

        with ThreadPoolExecutor(max_workers=4) as executor:
            linker = SimpleNamespace(
                storage=SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=warmup)),
                load_io_executor=executor,
                load_threads=2,
            )
            with self.assertLogs(mooncake_reads.logger, level="WARNING"):
                mooncake_reads._warm_load_io_pool(linker, 1)

        self.assertEqual(calls, [1] * 4)
        self.assertEqual(len(seen), 4)

    def test_load_io_pool_submit_failure_aborts_barrier_and_never_raises(self):
        with ThreadPoolExecutor(max_workers=2) as shutdown_exec:
            pass
        linker = SimpleNamespace(
            storage=SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=lambda d: 0)),
            load_io_executor=shutdown_exec,
            load_threads=2,
        )
        with self.assertLogs(mooncake_reads.logger, level="WARNING"):
            mooncake_reads._warm_load_io_pool(linker, 0)

        warmed = []

        class _FailingSecondSubmitExecutor:
            def __init__(self, inner):
                self._inner = inner
                self._count = 0

            def submit(self, fn):
                self._count += 1
                if self._count == 2:
                    raise RuntimeError("pool exhausted")
                return self._inner.submit(fn)

        with ThreadPoolExecutor(max_workers=2) as inner:
            wrapped = _FailingSecondSubmitExecutor(inner)
            linker = SimpleNamespace(
                storage=SimpleNamespace(
                    store=SimpleNamespace(warmup_dfs_h2d=lambda d: warmed.append(d) or 0)
                ),
                load_io_executor=wrapped,
                load_threads=2,
            )
            started = time.monotonic()
            with self.assertLogs(mooncake_reads.logger, level="WARNING"):
                mooncake_reads._warm_load_io_pool(linker, 3)
            elapsed = time.monotonic() - started
        self.assertEqual(warmed, [3])
        self.assertLess(elapsed, 2.0)

    def test_load_io_pool_uses_shared_deadline_not_per_future_timeout(self):
        release = threading.Event()

        def stalled_warmup(_device):
            release.wait(timeout=5)
            return 0

        try:
            with (
                patch.object(mooncake_reads, "LOAD_IO_WARMUP_TIMEOUT_S", 0.08),
                ThreadPoolExecutor(max_workers=4) as executor,
            ):
                linker = SimpleNamespace(
                    storage=SimpleNamespace(
                        store=SimpleNamespace(warmup_dfs_h2d=stalled_warmup)
                    ),
                    load_io_executor=executor,
                    load_threads=4,
                )
                started = time.monotonic()
                with self.assertLogs(mooncake_reads.logger, level="WARNING"):
                    mooncake_reads._warm_load_io_pool(linker, 0)
                elapsed = time.monotonic() - started
                release.set()
        finally:
            release.set()
        self.assertLess(elapsed, 0.25)

    def test_load_io_pool_broken_barrier_without_max_workers_attr_warns_and_warms(self):
        seen, calls = set(), []
        lock = threading.Lock()

        def warmup(device):
            with lock:
                seen.add(threading.get_ident())
                calls.append(device)
            return 0

        class _OpaqueExecutor:
            def __init__(self, inner):
                self._inner = inner

            def submit(self, fn):
                return self._inner.submit(fn)

        with (
            patch.object(mooncake_reads, "POOL_SPINUP_TIMEOUT_S", 0.05),
            ThreadPoolExecutor(max_workers=2) as inner,
        ):
            linker = SimpleNamespace(
                storage=SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=warmup)),
                load_io_executor=_OpaqueExecutor(inner),
                load_threads=4,
            )
            with self.assertLogs(mooncake_reads.logger, level="WARNING") as logs:
                mooncake_reads._warm_load_io_pool(linker, 1)

        self.assertEqual(len(seen), 2)
        self.assertEqual(len(calls), 4)
        self.assertTrue(any("barrier broke" in line for line in logs.output))

    def test_load_io_pool_noop_for_missing_executor_or_legacy_store(self):
        store = SimpleNamespace(warmup_dfs_h2d=Mock(return_value=0))
        mooncake_reads._warm_load_io_pool(
            SimpleNamespace(
                storage=SimpleNamespace(store=store),
                load_io_executor=None,
                load_threads=4,
            ),
            0,
        )
        store.warmup_dfs_h2d.assert_not_called()

        with ThreadPoolExecutor(max_workers=2) as executor:
            mooncake_reads._warm_load_io_pool(
                SimpleNamespace(
                    storage=SimpleNamespace(store=SimpleNamespace()),
                    load_io_executor=executor,
                    load_threads=2,
                ),
                0,
            )

    def test_around_init_warms_load_io_executor_on_hip_and_skips_on_non_hip(self):
        for hip_version, expect_warm in (("6.2.0", True), (None, False)):
            with self.subTest(hip_version=hip_version):
                seen = set()
                lock = threading.Lock()

                def warmup(device):
                    with lock:
                        seen.add((threading.get_ident(), device))
                    return 0

                with ThreadPoolExecutor(max_workers=3) as executor:
                    linker = SimpleNamespace(
                        storage=SimpleNamespace(
                            store=SimpleNamespace(warmup_dfs_h2d=warmup)
                        ),
                        load_io_executor=executor,
                        load_threads=3,
                    )
                    with (
                        patch.dict(sys.modules, {"torch": _fake_torch(hip_version, 6)}),
                        patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                        patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
                    ):
                        mooncake_reads.around_init(
                            Mock(), linker, SimpleNamespace(), SimpleNamespace()
                        )

                if expect_warm:
                    self.assertEqual(len(seen), 3)
                    self.assertEqual({device for _, device in seen}, {6})
                else:
                    self.assertEqual(seen, set())


class TestOfficialV0522HookAssembly(unittest.TestCase):
    def test_simulated_hook_assembly_official_v0522_prepare_then_warm_all_threads(self):
        events = []
        warmed_threads = set()
        lock = threading.Lock()

        def prepare(gpu_id):
            events.append(("prepare", gpu_id))
            return 0

        def warmup(gpu_id):
            with lock:
                warmed_threads.add(threading.get_ident())
            events.append(("warmup", gpu_id))
            return 0

        class _OfficialScheduler:
            enable_unified_cache_external_linker = True

            def init_model_worker(self):
                events.append(("load_weights",))

        class _OfficialLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(
                    store=SimpleNamespace(warmup_dfs_h2d=warmup)
                )
                self.load_queue = Queue()
                self.load_thread = threading.Thread(
                    target=self.load_thread_func, daemon=True
                )
                self.load_thread.start()

            def load_thread_func(self):
                while True:
                    task = self.load_queue.get()
                    if task is None:
                        return

            def load_layer_wise(self, counter_index, request_transfers):
                events.append(("native_read", counter_index))

        registry = _RealLikeHookRegistry()
        registry.register(
            "Scheduler.init_model_worker",
            mooncake_dfs_integration.before_init_model_worker,
            registry.HookType.BEFORE,
        )
        registry.register("Linker.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
        registry.register(
            "Linker.load_thread_func",
            mooncake_reads.before_load_thread_func,
            registry.HookType.BEFORE,
        )
        registry.register(
            "Linker.load_layer_wise",
            mooncake_reads.around_load_layer_wise,
            registry.HookType.AROUND,
        )
        registry.apply_to(
            {
                "Scheduler.init_model_worker": (_OfficialScheduler, "init_model_worker"),
                "Linker.__init__": (_OfficialLinker, "__init__"),
                "Linker.load_thread_func": (_OfficialLinker, "load_thread_func"),
                "Linker.load_layer_wise": (_OfficialLinker, "load_layer_wise"),
            }
        )

        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=7)

        with (
            patch.dict(
                os.environ,
                {"MOONCAKE_MASTER": "127.0.0.1:50051"},
                clear=False,
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.runtime_context": _runtime_context_module(memory, device),
                    "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
                    "torch": _fake_torch("6.2.0", 7),
                },
            ),
            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
        ):
            scheduler = _OfficialScheduler()
            scheduler.init_model_worker()
            linker = _OfficialLinker(SimpleNamespace(), SimpleNamespace())
            try:
                self.assertEqual(events, [("prepare", 7), ("load_weights",), ("warmup", 7)])
                self.assertEqual(warmed_threads, {linker.load_thread.ident})
                self.assertIsNotNone(linker._hcu_mooncake_read_options)
            finally:
                linker.load_queue.put(None)
                linker.load_thread.join(timeout=10)

    def test_apply_storage_layout_ignores_empty_tag(self):
        storage = SimpleNamespace(mla_suffix="cp0_pp0", mha_suffix="cp0_pp0")
        dsa_layer_split_linker.apply_storage_layout(
            SimpleNamespace(pool_group=SimpleNamespace(storage_layout_tag=""), storage=storage)
        )
        self.assertEqual(storage.mla_suffix, "cp0_pp0")
        self.assertEqual(storage.mha_suffix, "cp0_pp0")

        dsa_layer_split_linker.apply_storage_layout(
            SimpleNamespace(
                pool_group=SimpleNamespace(storage_layout_tag="dsals_v1_tag"),
                storage=storage,
            )
        )
        self.assertEqual(storage.mla_suffix, "cp0_pp0_dsals_v1_tag")
        self.assertEqual(storage.mha_suffix, "cp0_pp0_dsals_v1_tag")

    def test_hooks_are_registered_and_listed_in_alignment_contract(self):
        registered = []
        kinds = SimpleNamespace(AROUND="around", AFTER="after", BEFORE="before")
        registry = SimpleNamespace(
            register=lambda target, fn, kind: registered.append((target, fn, kind))
        )
        fake_native = SimpleNamespace(os=mooncake_reads.os)
        pkg_names = (
            "sglang",
            "sglang.srt",
            "sglang.srt.plugins",
            "sglang.srt.mem_cache",
            "sglang.srt.mem_cache.storage",
            "sglang.srt.mem_cache.storage.mooncake_store",
        )
        fake_pkgs = {name: types.ModuleType(name) for name in pkg_names}
        fake_pkgs["sglang.srt.mem_cache.storage.mooncake_store"].mooncake_direct_linker = (
            fake_native
        )
        with (
            patch.dict(
                sys.modules,
                {
                    **fake_pkgs,
                    "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
                    "hcu_sglang.mem_cache.cpu_cache": SimpleNamespace(
                        _make_hook=Mock(return_value=object())
                    ),
                    "sglang.srt.plugins.hook_registry": SimpleNamespace(
                        HookRegistry=registry, HookType=kinds
                    ),
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker": fake_native,
                },
            ),
            patch("hcu_sglang.mem_cache.external_linker_config.register_hooks"),
        ):
            mooncake_dfs_integration.register_hooks()
            mooncake_reads.register_hooks()

        scheduler_target = "sglang.srt.managers.scheduler.Scheduler.init_model_worker"
        load_thread_target = (
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker."
            "MooncakeDirectLinker.load_thread_func"
        )
        self.assertIn(
            (scheduler_target, mooncake_dfs_integration.before_init_model_worker, kinds.BEFORE),
            registered,
        )
        self.assertIn(
            (load_thread_target, mooncake_reads.before_load_thread_func, kinds.BEFORE),
            registered,
        )
        contract = json.loads(
            (ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text(
                encoding="utf-8"
            )
        )["expected_hook_targets"]
        self.assertIn(scheduler_target, contract)
        self.assertIn(load_thread_target, contract)

    def test_provider_fail_closed_setup_error_propagates_without_retry_or_warmup(self):
        prepare = Mock(return_value=-1)
        warmup = Mock(return_value=0)
        setup_calls = []

        class _RejectingNativeStore:
            def setup(self, *args, **kwargs):
                setup_calls.append((args, kwargs))
                return -1601

            warmup_dfs_h2d = warmup

        native_store = _RejectingNativeStore()
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=3)

        with (
            patch.dict(os.environ, {"MOONCAKE_MASTER": "127.0.0.1:50051"}, clear=False),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.runtime_context": _runtime_context_module(memory, device),
                    "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
                },
            ),
            self.assertLogs(mooncake_dfs_integration.logger, level="WARNING"),
        ):
            mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
        prepare.assert_called_once_with(3)

        rc = mooncake_compat.setup_store(native_store, ("localhost",), {})
        self.assertEqual(rc, -1601)
        self.assertEqual(len(setup_calls), 1)

        class _FailingLinker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(store=native_store)
                raise RuntimeError("Mapped unified DFS buffer allocation rejected")

        linker = _FailingLinker.__new__(_FailingLinker)
        with (
            patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 3)}),
            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize") as init_prefetch,
        ):
            with self.assertRaisesRegex(RuntimeError, "allocation rejected"):
                mooncake_reads.around_init(
                    _FailingLinker.__init__, linker, SimpleNamespace(), SimpleNamespace()
                )
        warmup.assert_not_called()
        init_prefetch.assert_not_called()
        self.assertTrue(linker._hcu_load_thread_warmup_state.abandoned)

    def test_prewarm_hook_preserves_provider_pin_mode_env(self):
        memory = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        device = SimpleNamespace(device="cuda", gpu_id=1)
        for mode in (None, "auto", "mlock", "required"):
            with self.subTest(mode=mode):
                observed = []

                def prepare(gpu_id):
                    observed.append((gpu_id, os.environ.get("MC_STORE_DFS_PIN_MODE")))
                    return 0

                env = dict(os.environ)
                env["MOONCAKE_MASTER"] = "127.0.0.1:50051"
                env.pop("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", None)
                env.pop("MOONCAKE_STANDALONE_STORAGE", None)
                if mode is None:
                    env.pop("MC_STORE_DFS_PIN_MODE", None)
                else:
                    env["MC_STORE_DFS_PIN_MODE"] = mode
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch.dict(
                        sys.modules,
                        {
                            "sglang.srt.runtime_context": _runtime_context_module(memory, device),
                            "mooncake.store": SimpleNamespace(prepare_dfs_unified_buffer=prepare),
                        },
                    ),
                ):
                    mooncake_dfs_integration.before_init_model_worker(SimpleNamespace())
                self.assertEqual(observed, [(1, mode)])


if __name__ == "__main__":
    unittest.main()
