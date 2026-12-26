# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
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
    mooncake_compat,
    mooncake_dfs_integration,
    mooncake_reads,
)

ROOT = Path(__file__).resolve().parents[1]


def _fake_torch(hip_version: str | None = "6.2.0", current_device: int = 3):
    return SimpleNamespace(
        version=SimpleNamespace(hip=hip_version),
        cuda=SimpleNamespace(current_device=lambda: current_device),
    )


def _runtime_context_module(memory=None, device=None, *, raise_value_error: bool = False):
    def get_memory():
        if raise_value_error:
            raise ValueError("runtime context not initialized")
        return memory

    def get_device():
        if raise_value_error:
            raise ValueError("runtime context not initialized")
        return device

    return SimpleNamespace(get_memory=get_memory, get_device=get_device)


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

    def test_prepares_buffer_for_hicache_mooncake_and_server_args_fallback(self):
        prepare = Mock(return_value=0)
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(
                enable_unified_cache_external_linker=False,
                unified_cache_external_linker_backend=None,
                enable_hierarchical_cache=True,
                hicache_storage_backend="mooncake",
                device="cuda",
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

    def test_skips_non_mooncake_or_non_cuda_devices(self):
        cases = [
            (
                SimpleNamespace(
                    enable_unified_cache_external_linker=False,
                    unified_cache_external_linker_backend="mooncake",
                    enable_hierarchical_cache=False,
                    hicache_storage_backend=None,
                ),
                SimpleNamespace(device="cuda", gpu_id=0),
            ),
            (
                SimpleNamespace(
                    enable_unified_cache_external_linker=True,
                    unified_cache_external_linker_backend="umbp",
                    enable_hierarchical_cache=False,
                    hicache_storage_backend=None,
                ),
                SimpleNamespace(device="cuda", gpu_id=0),
            ),
            (
                SimpleNamespace(
                    enable_unified_cache_external_linker=True,
                    unified_cache_external_linker_backend="mooncake",
                    enable_hierarchical_cache=False,
                    hicache_storage_backend=None,
                ),
                SimpleNamespace(device="cpu", gpu_id=0),
            ),
        ]
        for memory, device in cases:
            with self.subTest(memory=memory, device=device):
                prepare = Mock(return_value=0)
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
                    def __init__(self):
                        self.storage = SimpleNamespace(
                            store=SimpleNamespace(warmup_dfs_h2d=warmup)
                        )
                        self.load_queue = _ObservedQueue()
                        self.load_queue.put(None)
                        self.load_thread = threading.Thread(
                            target=self._wrapped_load_thread_func,
                            daemon=True,
                        )
                        self.load_thread.start()

                    def _wrapped_load_thread_func(self):
                        mooncake_reads.before_load_thread_func(self)
                        task = self.load_queue.get()
                        if task is None:
                            return

                linker = _FakeLinker.__new__(_FakeLinker)
                init_done = threading.Event()
                init_errors = []

                def run_init():
                    try:
                        with (
                            patch.dict(
                                sys.modules, {"torch": _fake_torch("6.2.0", 3)}
                            ),
                            patch("hcu_sglang.mem_cache.mooncake_reads.apply_storage_layout"),
                            patch("hcu_sglang.mem_cache.mooncake_prefetch.initialize"),
                        ):
                            mooncake_reads.around_init(
                                lambda self_arg, _args, _params: _FakeLinker.__init__(self_arg),
                                linker,
                                SimpleNamespace(),
                                SimpleNamespace(),
                            )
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
                linker.load_thread.join(timeout=10)

                self.assertEqual(init_errors, [])
                self.assertFalse(linker.load_thread.is_alive())
                self.assertEqual(devices, [3])
                self.assertNotEqual(threads, [caller.ident])
                self.assertEqual(threads, [linker.load_thread.ident])
                self.assertTrue(consumed.is_set())

    def test_load_thread_skips_when_host_supplies_warmup_device_or_legacy_store(self):
        called = []
        state = mooncake_reads._LoadThreadWarmupState(
            device=2, entered=threading.Event(), ready=threading.Event()
        )
        linker = SimpleNamespace(
            storage=SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=called.append)),
            _hcu_load_thread_warmup_state=state,
        )
        mooncake_reads.before_load_thread_func(linker, warmup_device=2)
        self.assertTrue(state.entered.is_set())
        self.assertTrue(state.ready.is_set())
        self.assertEqual(called, [])

        legacy_state = mooncake_reads._LoadThreadWarmupState(
            device=2, entered=threading.Event(), ready=threading.Event()
        )
        legacy_linker = SimpleNamespace(
            storage=SimpleNamespace(store=SimpleNamespace()),
            _hcu_load_thread_warmup_state=legacy_state,
        )
        mooncake_reads.before_load_thread_func(legacy_linker)
        self.assertTrue(legacy_state.entered.is_set())
        self.assertTrue(legacy_state.ready.is_set())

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

    def test_load_io_pool_broken_barrier_still_warms_available_workers(self):
        seen, calls = set(), []
        lock = threading.Lock()

        def warmup(device):
            with lock:
                seen.add(threading.get_ident())
                calls.append(device)
            return 0

        with (
            patch.object(mooncake_reads, "POOL_SPINUP_TIMEOUT_S", 0.05),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            linker = SimpleNamespace(
                storage=SimpleNamespace(store=SimpleNamespace(warmup_dfs_h2d=warmup)),
                load_io_executor=executor,
                load_threads=4,
            )
            mooncake_reads._warm_load_io_pool(linker, 1)

        self.assertEqual(calls, [1] * 4)
        self.assertEqual(len(seen), 2)

    def test_load_io_pool_noop_for_missing_executor_or_legacy_store(self):
        store = SimpleNamespace(warmup_dfs_h2d=Mock(return_value=0))
        mooncake_reads._warm_load_io_pool(
            SimpleNamespace(storage=SimpleNamespace(store=store), load_io_executor=None, load_threads=4),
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
                        patch.dict(
                            sys.modules, {"torch": _fake_torch(hip_version, 6)}
                        ),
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


class TestPrewarmHookRegistrationAndContract(unittest.TestCase):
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

    def test_end_to_end_startup_order_prepare_before_weights_then_warm_all_threads(self):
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

        class _Scheduler:
            enable_unified_cache_external_linker = True

            def init_model_worker(self):
                events.append(("load_weights",))

        class _Linker:
            def __init__(self, server_args, params):
                self.storage = SimpleNamespace(
                    store=SimpleNamespace(warmup_dfs_h2d=warmup)
                )
                self.load_queue = Queue()
                self.load_threads = 3
                self.load_io_executor = ThreadPoolExecutor(max_workers=3)
                self.load_thread = threading.Thread(
                    target=self.load_thread_func, daemon=True
                )
                self.load_thread.start()

            def load_thread_func(self):
                mooncake_reads.before_load_thread_func(self)
                while True:
                    task = self.load_queue.get()
                    if task is None:
                        return

        scheduler = _Scheduler()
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
            mooncake_dfs_integration.before_init_model_worker(scheduler)
            scheduler.init_model_worker()
            linker = _Linker.__new__(_Linker)
            try:
                mooncake_reads.around_init(
                    _Linker.__init__, linker, SimpleNamespace(), SimpleNamespace()
                )
                self.assertEqual(events[:2], [("prepare", 7), ("load_weights",)])
                self.assertEqual(events[2:], [("warmup", 7)] * 4)
                self.assertEqual(len(warmed_threads), 4)
                self.assertIn(linker.load_thread.ident, warmed_threads)
                self.assertNotIn(threading.get_ident(), warmed_threads)
            finally:
                linker.load_queue.put(None)
                linker.load_thread.join(timeout=10)
                linker.load_io_executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
