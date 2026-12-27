import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional, Tuple
from unittest.mock import Mock, patch

import torch

BACKEND_PATH = (
    Path(__file__).resolve().parents[1]
    / "hcu_sglang/models/deepseek/current_v4/hcu_backend/backend.py"
)


class CudaLikeTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def workspace_methods():
    tree = ast.parse(BACKEND_PATH.read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AttnBackend"
    )
    names = {
        "_allocate_dsv4_bf16_flashmla_workspace",
        "_get_dsv4_bf16_flashmla_workspace",
        "_get_dsv4_bf16_gather_dedup_state",
        "_try_prepare_dsv4_w4a8_bf16_inputs",
    }
    scope = {
        "torch": torch,
        "Optional": Optional,
        "Tuple": Tuple,
        "ForwardMode": object,
        "logger": SimpleNamespace(warning=Mock(), info=Mock()),
        "get_bf16_gather_workspace": lambda obj, slot, num_queries, topk: (
            torch.empty((num_queries, topk, 1, 512), dtype=torch.bfloat16),
            torch.empty((num_queries, 1, topk), dtype=torch.int32),
        ),
    }
    obj = SimpleNamespace(
        device="cpu",
        _dsv4_bf16_flashmla_decode=True,
        _dsv4_compact_gather_enabled=True,
        _dsv4_verify_compact_dedup=False,
        _dsv4_bf16_gather_dedup_max_queries=8192,
        _dsv4_bf16_gather_dedup_state={},
        _dsv4_bf16_gather_dedup_warned=False,
        _dsv4_bf16_flashmla_workspaces={},
        _get_combined_topk_lengths=lambda swa_t, extra_t, swa_l, extra_l: swa_l + extra_l,
    )
    for name in names:
        node = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        mod = ast.Module(body=[node], type_ignores=[])
        exec(compile(mod, str(BACKEND_PATH), "exec"), scope)
        setattr(obj, name, scope[name].__get__(obj))
    return obj


class TestDSV4VerifyCompactDedup(unittest.TestCase):
    def test_verify_dedup_requires_opt_in_and_warmed_owner_maps(self):
        obj = workspace_methods()
        obj._dsv4_lightop_bf16_gather = True
        obj.is_dspark_draft = False
        obj._dsv4_lightop_kvcache_op = Mock()
        package, api = ModuleType("lightop"), ModuleType("lightop.kvcache")
        package.kvcache = api
        compact = api.dsv4_gather_upconvert_compact_k_cache_paged = Mock()
        mod_name = "hcu_sglang.models.deepseek.current_v4.hcu_backend.dsv4_verify_gather"
        module = ModuleType(mod_name)
        dedup = module.gather_verify_dedup = Mock()
        cache = torch.zeros((1, 256, 1, 584), dtype=torch.uint8).as_subclass(
            CudaLikeTensor
        )
        mode = SimpleNamespace(
            is_target_verify=lambda: True, is_draft_extend_v2=lambda: False
        )
        inputs = dict(
            logical_forward_mode=mode,
            swa_k_cache=cache,
            swa_indices=torch.zeros((72, 1, 128), dtype=torch.int32),
            swa_topk_lengths=torch.full((72,), 128, dtype=torch.int32),
            extra_k_cache=cache,
            extra_indices=torch.zeros((72, 1, 512), dtype=torch.int32),
            extra_topk_lengths=torch.full((72,), 512, dtype=torch.int32),
        )
        with (
            patch.dict(
                sys.modules,
                {"lightop": package, "lightop.kvcache": api, mod_name: module},
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
            as capturing,
        ):
            prepare = obj._try_prepare_dsv4_w4a8_bf16_inputs
            prepare(**inputs)
            self.assertEqual(compact.call_args.kwargs["reuse_group"], 1)
            self.assertFalse(obj._dsv4_bf16_gather_dedup_state)
            obj._dsv4_verify_compact_dedup = True
            obj._dsv4_bf16_gather_dedup_warned = True
            capturing.return_value = True
            prepare(**inputs)
            dedup.assert_not_called()
            self.assertEqual(compact.call_count, 2)
            capturing.return_value = False
            self.assertIs(prepare(**inputs), dedup.return_value)
            self.assertEqual(len(obj._dsv4_bf16_gather_dedup_state), 2)
            capturing.return_value = True
            self.assertIs(prepare(**inputs), dedup.return_value)
            mode.is_target_verify = lambda: False
            prepare(**inputs)
            self.assertEqual(compact.call_count, 3)
            self.assertEqual(dedup.call_count, 2)
            mode.is_target_verify = lambda: True
            inputs.update(
                swa_indices=torch.zeros((96, 1, 128), dtype=torch.int32),
                swa_topk_lengths=torch.full((96,), 128, dtype=torch.int32),
                extra_indices=torch.zeros((96, 1, 512), dtype=torch.int32),
                extra_topk_lengths=torch.full((96,), 512, dtype=torch.int32),
            )
            obj._get_dsv4_bf16_flashmla_workspace = Mock(
                return_value=(None, None)
            )
            obj._dsv4_bf16_gather_dedup_max_queries = 95
            prepare(**inputs)
            self.assertEqual(compact.call_count, 4)
            self.assertEqual(dedup.call_count, 2)
            obj._dsv4_bf16_gather_dedup_max_queries = 96
            self.assertIs(prepare(**inputs), dedup.return_value)
            self.assertEqual(dedup.call_count, 3)
            obj._dsv4_bf16_gather_dedup_max_queries = 8192
            for num_queries, expect_dedup in (
                (12, False),
                (18, True),
                (19, False),
                (192, True),
                (198, False),
            ):
                with self.subTest(num_queries=num_queries):
                    inputs.update(
                        swa_indices=torch.zeros((num_queries, 1, 128), dtype=torch.int32),
                        swa_topk_lengths=torch.full((num_queries,), 128, dtype=torch.int32),
                        extra_indices=torch.zeros((num_queries, 1, 512), dtype=torch.int32),
                        extra_topk_lengths=torch.full((num_queries,), 512, dtype=torch.int32),
                    )
                    previous_calls = dedup.call_count
                    previous_compact_calls = compact.call_count
                    prepare(**inputs)
                    self.assertEqual(dedup.call_count - previous_calls, int(expect_dedup))
                    self.assertEqual(
                        compact.call_count - previous_compact_calls, int(not expect_dedup)
                    )


if __name__ == "__main__":
    unittest.main()
