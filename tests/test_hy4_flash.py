from __future__ import annotations
import ast
import copy
from pathlib import Path
import unittest
from types import SimpleNamespace
import torch


def _parts(name, selected, env):
    path = Path(__file__).resolve().parents[1] / "hcu_sglang" / name
    tree = ast.parse(path.read_text())

    def include(n):
        if isinstance(n, ast.Assign):
            return any(getattr(t, "id", None) in selected for t in n.targets)
        return getattr(n, "name", None) in selected

    tree.body = [n for n in tree.body if include(n)]
    exec(compile(tree, str(path), "exec"), env)
    return SimpleNamespace(**env)


from enum import Enum
from unittest.mock import patch, Mock
import sys
from hcu_sglang.models.hy4_flash import weights
from hcu_sglang.models.hy4_flash.weights import (
    hy4_flash_expert_range,
    _local_expert_key,
)
from hcu_sglang.models.hy4_flash.hooks import after_size


class IndexKCacheMode(str, Enum):
    BF16 = "bf16"
    FP8_SCALED = "fp8_scaled"
    INT8_SCALED = "int8_scaled"


cache = _parts(
    "mem_cache/dsa_index_cache_mode.py",
    {
        "_is_hcu_arch",
        "is_hcu_gfx936",
        "resolve_index_k_cache_mode",
        "INDEX_K_PAGE_SIZE",
        "INDEX_K_HEAD_DIM",
    },
    dict(torch=torch, is_hcu=lambda: True, IndexKCacheMode=IndexKCacheMode),
)
mla = _parts(
    "models/hy4_flash/split_mla.py",
    {"can_use_hy4_split_mla", "_is_packed_fp8_kv"},
    dict(torch=torch, _USE_SPLIT_K=True, _SPLIT_K_MAX_ROWS=192),
)
_normalize_quantization_config = _parts(
    "models/hy4_flash/config.py",
    {"_normalize_quantization_config", "_normalize_ignored_module"},
    {},
)._normalize_quantization_config
_needs_lightop_topk_fallback = _parts(
    "layers/moe/topk_source.py", {"_needs_lightop_topk_fallback"}, {}
)._needs_lightop_topk_fallback


class TestDFlyTargetLayers(unittest.TestCase):
    def setUp(self):
        self.target_layers = _parts(
            "models/hy4_flash/draft_config.py",
            {"_target_layers", "_dfly_key", "_is_int"},
            dict(copy=copy),
        )._target_layers
        self.layout = SimpleNamespace(allow_layer0_sparse=True)
        self.config = SimpleNamespace(
            num_hidden_layers=4, layer_types=["deepseek_sparse_attention"] * 4
        )

    def test_sparse_kv_requires_one_layer_per_draft_layer(self):
        for layers in (3, 0, True, None, [1], [0, 4], [False, 1]):
            with self.subTest(layers=layers):
                self.config.dfly_target_kv_layers = layers
                with self.assertRaisesRegex(
                    ValueError, "dfly_target_kv_layers"
                ) as error:
                    self.target_layers(
                        self.config, "target_kv_layers", 2, layout=self.layout
                    )
                self.assertIn(repr(layers), str(error.exception))

    def test_sparse_kv_accepts_layer_zero_and_index_still_broadcasts(self):
        for layers in ([0, 3], (0, 3)):
            self.config.dfly_target_kv_layers = layers
            self.assertEqual(
                self.target_layers(
                    self.config, "target_kv_layers", 2, layout=self.layout
                ),
                (0, 3),
            )
        self.config.dfly_target_index_layer = 1
        self.assertEqual(
            self.target_layers(
                self.config, "target_index_layer", 2, layout=self.layout
            ),
            (1, 1),
        )


class IntegrationTests(unittest.TestCase):
    def test_native_flash_vision_config_does_not_require_a_plugin_subclass(self):
        has_vision = _parts(
            "models/hy4_flash/model.py", {"_has_vision_config"}, {}
        )._has_vision_config
        config = SimpleNamespace(
            model_type="hy_v4_flash", vision_config=object(), language_model_only=False
        )
        self.assertTrue(has_vision(config))
        config.language_model_only = True
        self.assertFalse(has_vision(config))
        self.assertFalse(has_vision(SimpleNamespace(model_type="hy_v4_flash_text")))

    def test_reserve_raw_index_keys_for_sparse_layers_only(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="hy_v4_flash"),
            hf_text_config=SimpleNamespace(
                index_head_dim=128,
                layer_types=["deepseek_sparse_attention", "sliding_attention"] * 12,
            ),
        )
        self.assertEqual(
            after_size(100, None, SimpleNamespace(model_config=model)),
            100 + 12 * 128 * 2 + 12,
        )

    def test_both_mmap_paths_filter_before_materialization_and_capture_ep_range(self):
        from contextlib import nullcontext
        from types import ModuleType

        names = ["x.mlp.experts.1.w", "x.mlp.experts.2.w", "x.shared.w"]
        shard = Mock()
        shard.keys.return_value = names
        shard.get_tensor.side_effect = lambda key: key
        safetensors = SimpleNamespace(safe_open=lambda *a, **kw: nullcontext(shard))
        loader = ModuleType("sglang.srt.model_loader")
        loader.weight_utils = SimpleNamespace()
        with patch.dict(
            sys.modules, {"safetensors": safetensors, loader.__name__: loader}
        ):
            token = weights._allowed_experts.set(range(2, 4))
            try:
                paths = [
                    weights.around_safetensors(None, ["a"]),
                    weights.around_buffered(None, ["a"], 1),
                ]
            finally:
                weights._allowed_experts.reset(token)
            for path in paths:
                self.assertEqual([k for k, _ in path], names[1:])
                self.assertEqual(
                    [c.args[0] for c in shard.get_tensor.call_args_list], names[1:]
                )
                shard.get_tensor.reset_mock()

    def test_buffered_hook_forwards_upstream_bounds_instead_of_dropping_them(self):
        calls = []

        def original(*args, **kwargs):
            calls.append((args, kwargs))
            return "upstream"

        # No expert filter: pure passthrough, and the v1.0.1 keyword must reach
        # upstream instead of raising TypeError.
        self.assertEqual(
            weights.around_buffered(original, ["a"], 4, max_inflight_bytes=123),
            "upstream",
        )
        self.assertEqual(calls[-1][0], (["a"], 4))
        self.assertEqual(calls[-1][1]["max_inflight_bytes"], 123)

        # Unset stays unset so older trees keep working.
        weights.around_buffered(original, ["a"], 4)
        self.assertNotIn("max_inflight_bytes", calls[-1][1])

        # With an active expert filter the custom window cannot honour a byte
        # bound, and an unknown later keyword is equally unsupported: both fall
        # back to upstream rather than silently ignoring the argument.
        token = weights._allowed_experts.set(range(2, 4))
        try:
            self.assertEqual(
                weights.around_buffered(original, ["a"], 4, max_inflight_bytes=123),
                "upstream",
            )
            self.assertEqual(calls[-1][1]["max_inflight_bytes"], 123)
            self.assertEqual(
                weights.around_buffered(original, ["a"], 4, future_option=True),
                "upstream",
            )
            self.assertTrue(calls[-1][1]["future_option"])
        finally:
            weights._allowed_experts.reset(token)


class TestFlashQuantization(unittest.TestCase):
    def test_fused_projection_exclusions_follow_the_model_layout(self):
        ignored = [
            "language_model.model.layers.1.mlp.gate_proj",
            "language_model.model.layers.1.mlp.up_proj",
            "vit.layers.0.proj",
        ]
        config = {"modules_to_not_convert": ignored.copy()}
        result = _normalize_quantization_config(config)
        self.assertEqual(
            result["modules_to_not_convert"],
            [
                "layers.1.mlp.gate_proj",
                "layers.1.mlp.gate_up_proj",
                "layers.1.mlp.up_proj",
            ],
        )
        self.assertEqual(config["modules_to_not_convert"], ignored)

    def test_quantized_indexer_keys_and_absent_quantization(self):
        self.assertIsNone(_normalize_quantization_config(None))
        result = _normalize_quantization_config(
            {"modules_to_not_convert": ["layers.7.compressed_indexer.k_proj"]}
        )
        self.assertEqual(result["modules_to_not_convert"], ["layers.7.indexer.k_proj"])


class TestLightOpGate(unittest.TestCase):
    def test_hy41_uses_the_generic_router(self):
        self.assertTrue(_needs_lightop_topk_fallback(512, 1, 16))

    def test_supported_single_group_routes_keep_lightop(self):
        for experts, top_k in ((512, 7), (512, 8), (512, 14), (512, 22), (896, 16)):
            with self.subTest(experts=experts, top_k=top_k):
                self.assertFalse(_needs_lightop_topk_fallback(experts, 1, top_k))


class TestHy41IndexK(unittest.TestCase):
    def _resolve(self, arch, hy4_flash, page_size=cache.INDEX_K_PAGE_SIZE):
        with (
            patch.object(cache, "is_hcu", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=arch),
            ),
        ):
            return cache.resolve_index_k_cache_mode(
                torch.bfloat16,
                page_size,
                cache.INDEX_K_HEAD_DIM,
                int8_enabled=True,
                hy4_flash=hy4_flash,
            )

    def test_gfx928_requires_the_flash_pool(self):
        self.assertEqual(
            self._resolve("gfx928:sramecc+", True), cache.IndexKCacheMode.INT8_SCALED
        )
        with self.assertRaises(ValueError):
            self._resolve("gfx928", False)
        with self.assertRaises(ValueError):
            self._resolve("gfx928", True, 1)

    def test_existing_architecture_restrictions(self):
        self.assertEqual(
            self._resolve("gfx936", False), cache.IndexKCacheMode.INT8_SCALED
        )
        with self.assertRaises(ValueError):
            self._resolve("gfx938", True)


class TestHy4FlashEPFilter(unittest.TestCase):
    def setUp(self):
        self.moe = SimpleNamespace(
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
        )

    def test_rank_boundaries_and_shared_tensors(self):
        ids = hy4_flash_expert_range(512, 8, 3, self.moe)
        for expert in range(512):
            name = f"model.layers.1.mlp.experts.{expert}.up_proj.weight_scale"
            self.assertEqual(_local_expert_key(name, ids), 192 <= expert < 256)
        for name in (
            "mlp.shared_experts.down_proj.weight",
            "x.mlp.experts.w13_weight",
            "x.self_attn.weight",
        ):
            self.assertTrue(_local_expert_key(name, ids))

    def test_unknown_placement_cannot_discard_weights(self):
        for size in (1, 3):
            self.assertIsNone(hy4_flash_expert_range(512, size, 0, self.moe))
        for key, value in (
            ("enable_eplb", True),
            ("ep_num_redundant_experts", 4),
            ("init_expert_location", "custom"),
        ):
            with self.subTest(key=key):
                moe = SimpleNamespace(**(vars(self.moe) | {key: value}))
                self.assertIsNone(hy4_flash_expert_range(512, 8, 0, moe))
        self.assertTrue(
            _local_expert_key("model.mlp.experts.64.down_proj.weight", None)
        )


class TestHy4SplitMLA(unittest.TestCase):
    def _eligible(
        self, width=656, dtype=torch.uint8, rows=2, topk=2560, heads=8, rope_rows=None
    ):
        with (
            patch.object(mla, "_USE_SPLIT_K", True),
            patch.object(mla, "_SPLIT_K_MAX_ROWS", 192),
            torch.device("meta"),
        ):
            return mla.can_use_hy4_split_mla(
                torch.empty(rows, heads, 512, dtype=torch.bfloat16),
                torch.empty(
                    rows if rope_rows is None else rope_rows,
                    heads,
                    64,
                    dtype=torch.bfloat16,
                ),
                torch.empty(32, 1, width, dtype=dtype),
                torch.empty(rows, topk, dtype=torch.int32),
            )

    def test_supported_cache_formats(self):
        self.assertTrue(self._eligible())
        self.assertTrue(self._eligible(width=576, dtype=torch.bfloat16))

    def test_reject_mismatched_or_oversized_views(self):
        for opts in (
            dict(width=640),
            dict(width=128, dtype=torch.bfloat16),
            dict(rows=0),
            dict(rows=193),
            dict(topk=2561),
            dict(heads=17),
            dict(rope_rows=1),
        ):
            self.assertFalse(self._eligible(**opts))
