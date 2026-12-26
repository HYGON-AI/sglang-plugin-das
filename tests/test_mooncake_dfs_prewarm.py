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
import threading
import time
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import (
    cpu_cache_methods,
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
        self.assertTrue(any("prepared for gpu 5" in line for line in logs.output))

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
            (
                {**base_memory, "unified_cache_external_linker_config": '{"standalone_storage": true}'},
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


class TestDfsH2dWarmupCapabilityAndThreads(unittest.TestCase):
    def test_compat_negotiates_dfs_h2d_warmup(self):
        legacy = SimpleNamespace()
        supported = SimpleNamespace(warmup_dfs_h2d=lambda dev: 0)
        standalone = SimpleNamespace(
            warmup_dfs_h2d=lambda dev: 0,
            get_capabilities=lambda: {"features": {"dfs_h2d_warmup": False}},
        )
        self.assertFalse(mooncake_compat.supports_feature(legacy, "dfs_h2d_warmup"))
        self.assertTrue(mooncake_compat.supports_feature(supported, "dfs_h2d_warmup"))
        self.assertFalse(mooncake_compat.supports_feature(standalone, "dfs_h2d_warmup"))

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

    def test_load_thread_skips_only_when_warmup_device_supplied_not_arbitrary_args(self):
        called = []

        class _NativeWarmupLinker:
            def load_thread_func(self, warmup_device=None, startup_ready=None):
                pass

        linker = _NativeWarmupLinker()
        linker.storage = SimpleNamespace(
            store=SimpleNamespace(warmup_dfs_h2d=lambda d: called.append(d) or 0)
        )
        state = mooncake_reads._LoadThreadWarmupState(
            device=2, entered=threading.Event(), ready=threading.Event()
        )
        linker._hcu_load_thread_warmup_state = state
        mooncake_reads.before_load_thread_func(linker, warmup_device=2)
        self.assertTrue(state.host_handled)
        self.assertTrue(state.ready.is_set())
        self.assertEqual(called, [])

        class _ArbitraryArgLinker:
            def load_thread_func(self, label):
                pass

        other = _ArbitraryArgLinker()
        other.storage = SimpleNamespace(
            store=SimpleNamespace(warmup_dfs_h2d=lambda d: called.append(d) or 0)
        )
        other_state = mooncake_reads._LoadThreadWarmupState(
            device=5, entered=threading.Event(), ready=threading.Event()
        )
        other._hcu_load_thread_warmup_state = other_state
        mooncake_reads.before_load_thread_func(other, "worker-a")
        self.assertFalse(other_state.host_handled)
        self.assertEqual(called, [5])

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


class TestHostForkCompatibilityAndRealHookAssembly(unittest.TestCase):
    def test_mooncake_store_init_delegates_to_native_fork_signature(self):
        native_calls = []

        class _ForkMooncakeStore:
            def __init__(
                self,
                storage_config=None,
                mem_pool=None,
                enable_client_http_server=None,
                enable_dfs_prefetch=None,
                dfs_health_config=None,
            ):
                native_calls.append((storage_config, enable_dfs_prefetch, dfs_health_config))

        fake_mod = types.ModuleType("fake_mooncake_store")
        fake_mod.MooncakeStore = _ForkMooncakeStore
        cfg = SimpleNamespace(extra_config={})
        with patch.dict(
            sys.modules,
            {
                "fake_mooncake_store": fake_mod,
                "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
            },
        ):
            from hcu_sglang.mem_cache import cpu_cache

            hook = cpu_cache._make_hook(
                "fake_mooncake_store",
                "MooncakeStore",
                cpu_cache_methods.MooncakeStore,
                "__init__",
                (),
            )
            registry = _RealLikeHookRegistry()
            registry.register("MS.__init__", hook, registry.HookType.AROUND)
            registry.apply_to({"MS.__init__": (_ForkMooncakeStore, "__init__")})
            inst = _ForkMooncakeStore(
                cfg,
                mem_pool=None,
                enable_client_http_server=True,
                enable_dfs_prefetch=True,
                dfs_health_config={"probe_timeout_s": 25},
            )
        self.assertEqual(native_calls, [(cfg, True, {"probe_timeout_s": 25})])
        self.assertIs(inst._hcu_storage_config, cfg)

        # Native fork store exposing DFS health APIs keeps its own warmup manager.
        native_store = SimpleNamespace(
            store=SimpleNamespace(probe_dfs_read=lambda: 0, probe_dfs_write=lambda: 0, set_dfs_access_policy=lambda *a: 0),
            get_local_dfs_health_policy=lambda: (True, True),
        )
        orig_warmup = Mock(return_value="native-ok")
        with patch.object(mooncake_dfs_integration, "distributed_dfs_enabled", return_value=True):
            self.assertEqual(
                mooncake_dfs_integration.around_warmup(orig_warmup, native_store),
                "native-ok",
            )
        orig_warmup.assert_called_once_with(native_store)
        self.assertFalse(hasattr(native_store, "_hcu_dfs_health"))

        # Official v0.5.22 signature still fails loud on unknown keywords.
        class _OfficialMooncakeStore:
            def __init__(self, storage_config=None, mem_pool=None, enable_client_http_server=None):
                pass

        fake_mod.MooncakeStore = _OfficialMooncakeStore
        with patch.dict(
            sys.modules,
            {
                "fake_mooncake_store": fake_mod,
                "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
            },
        ):
            from hcu_sglang.mem_cache import cpu_cache

            hook = cpu_cache._make_hook(
                "fake_mooncake_store",
                "MooncakeStore",
                cpu_cache_methods.MooncakeStore,
                "__init__",
                (),
            )
            registry = _RealLikeHookRegistry()
            registry.register("MS.__init__", hook, registry.HookType.AROUND)
            registry.apply_to({"MS.__init__": (_OfficialMooncakeStore, "__init__")})
            with self.assertRaises(TypeError):
                _OfficialMooncakeStore(unknown_kwarg=123)

    def test_real_hook_assembly_official_v0522_prepare_then_warm_all_threads(self):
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

    def test_real_hook_assembly_spark_fork_without_plan_a_and_with_plan_a(self):
        for host_has_plan_a in (False, True):
            with self.subTest(host_has_plan_a=host_has_plan_a):
                warmed_by_thread: dict[int, int] = {}
                lock = threading.Lock()
                synced = threading.Event()
                read_done = threading.Event()
                read_outcomes = []

                def warmup(device):
                    with lock:
                        tid = threading.get_ident()
                        warmed_by_thread[tid] = warmed_by_thread.get(tid, 0) + 1
                    return 0

                class _FakeEvent:
                    def synchronize(self):
                        synced.set()

                if not host_has_plan_a:
                    class _SparkLinker:
                        def __init__(self, server_args, params):
                            self.storage = SimpleNamespace(
                                store=SimpleNamespace(warmup_dfs_h2d=warmup)
                            )
                            self.host_prefetch_enabled = False
                            self.load_queue = Queue()
                            self.load_threads = 3
                            self.load_io_executor = ThreadPoolExecutor(max_workers=3)
                            self.load_thread = threading.Thread(
                                target=self.load_thread_func, daemon=True
                            )
                            self.load_thread.start()

                        def load_thread_func(self):
                            while True:
                                task = self.load_queue.get()
                                if task is None:
                                    return
                                idx, pending, ready_event = task
                                ok = self.load_layer_wise(
                                    idx, pending, ready_event=ready_event
                                )
                                read_outcomes.append(ok)
                                read_done.set()

                        def load_layer_wise(
                            self, counter_index, request_transfers, *, request_ids=None, ready_event=None
                        ):
                            if ready_event is not None:
                                ready_event.synchronize()
                            return True
                else:
                    class _SparkLinker:
                        def __init__(self, server_args, params):
                            self.storage = SimpleNamespace(
                                store=SimpleNamespace(warmup_dfs_h2d=warmup)
                            )
                            self.host_prefetch_enabled = False
                            self.load_queue = Queue()
                            self.load_threads = 3
                            self.load_io_executor = ThreadPoolExecutor(max_workers=3)
                            ready = threading.Event()
                            self.load_thread = threading.Thread(
                                target=self.load_thread_func,
                                kwargs={"warmup_device": 4, "startup_ready": ready},
                                daemon=True,
                            )
                            self.load_thread.start()
                            ready.wait(timeout=10)
                            self._warm_load_io_pool(4)

                        def _warm_load_io_pool(self, device):
                            barrier = threading.Barrier(self.load_threads)

                            def run():
                                barrier.wait(timeout=5)
                                return self.storage.store.warmup_dfs_h2d(device)

                            futs = [
                                self.load_io_executor.submit(run)
                                for _ in range(self.load_threads)
                            ]
                            for fut in futs:
                                fut.result(timeout=10)

                        def load_thread_func(self, warmup_device=None, startup_ready=None):
                            try:
                                if warmup_device is not None:
                                    self.storage.store.warmup_dfs_h2d(warmup_device)
                            finally:
                                if startup_ready is not None:
                                    startup_ready.set()
                            while True:
                                task = self.load_queue.get()
                                if task is None:
                                    return
                                idx, pending, ready_event = task
                                ok = self.load_layer_wise(
                                    idx, pending, ready_event=ready_event
                                )
                                read_outcomes.append(ok)
                                read_done.set()

                        def load_layer_wise(
                            self, counter_index, request_transfers, *, request_ids=None, ready_event=None
                        ):
                            if ready_event is not None:
                                ready_event.synchronize()
                            return True

                registry = _RealLikeHookRegistry()
                registry.register("L.__init__", mooncake_reads.around_init, registry.HookType.AROUND)
                registry.register(
                    "L.load_thread_func",
                    mooncake_reads.before_load_thread_func,
                    registry.HookType.BEFORE,
                )
                registry.register(
                    "L.load_layer_wise",
                    mooncake_reads.around_load_layer_wise,
                    registry.HookType.AROUND,
                )
                registry.apply_to(
                    {
                        "L.__init__": (_SparkLinker, "__init__"),
                        "L.load_thread_func": (_SparkLinker, "load_thread_func"),
                        "L.load_layer_wise": (_SparkLinker, "load_layer_wise"),
                    }
                )

                with (
                    patch.dict(sys.modules, {"torch": _fake_torch("6.2.0", 4)}),
                    patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                    patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize") as init_prefetch,
                ):
                    linker = _SparkLinker(SimpleNamespace(), SimpleNamespace())
                    try:
                        # Exactly 1 warm-up per thread (1 load_thread + 3 IO workers = 4 total).
                        self.assertEqual(len(warmed_by_thread), 4)
                        self.assertEqual(list(warmed_by_thread.values()), [1, 1, 1, 1])
                        self.assertIn(linker.load_thread.ident, warmed_by_thread)
                        self.assertIsNone(linker._hcu_mooncake_read_options)
                        init_prefetch.assert_not_called()

                        # First formal read with ready_event succeeds and preserves GPU fence sync.
                        linker.load_queue.put((0, [("r1", [])], _FakeEvent()))
                        self.assertTrue(read_done.wait(timeout=10))
                        self.assertTrue(synced.is_set())
                        self.assertEqual(read_outcomes, [True])
                    finally:
                        linker.load_queue.put(None)
                        linker.load_thread.join(timeout=10)
                        linker.load_io_executor.shutdown(wait=True)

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


if __name__ == "__main__":
    unittest.main()
