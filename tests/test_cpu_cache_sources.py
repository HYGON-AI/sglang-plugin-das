from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import cpu_cache_methods, mooncake_dfs_integration

ROOT = Path(__file__).resolve().parents[1]


class CpuCacheSourcesTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "tests/contracts/cpu_cache_sources.json").read_text(encoding="utf-8")
        )
        self.source = (ROOT / "hcu_sglang/mem_cache/cpu_cache_methods.py").read_text(
            encoding="utf-8"
        )
        self.tree = ast.parse(self.source)

    def test_extracted_definitions_retain_source_bytes(self):
        self.assertEqual(len(self.manifest["definitions"]), 28)
        for row in self.manifest["definitions"]:
            with self.subTest(symbol=row["owned_symbol"]):
                cls, name = row["owned_symbol"].split(".")
                owner = next(n for n in self.tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
                node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                body = textwrap.dedent("".join(self.source.splitlines(True)[start - 1:node.end_lineno]))
                self.assertEqual(hashlib.sha256(body.encode()).hexdigest(),
                                 row.get("adapted_definition_sha256", row["source_definition_sha256"]))
                self.assertFalse(any(isinstance(n, ast.Name) and n.id == "super" for n in ast.walk(node)))

    def test_dfs_registration_binds_only_the_mooncake_store_constructor(self):
        store_module = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        store_init = store_module + ".MooncakeStore.__init__"
        make_hook = Mock(return_value=object())
        register = Mock()
        kinds = SimpleNamespace(AROUND="around", AFTER="after", BEFORE="before")
        with patch.dict(sys.modules, {
            "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
            "hcu_sglang.mem_cache.cpu_cache": SimpleNamespace(_make_hook=make_hook),
            "sglang.srt.plugins.hook_registry": SimpleNamespace(
                HookRegistry=SimpleNamespace(register=register), HookType=kinds,
            ),
        }):
            mooncake_dfs_integration.register_hooks()
        make_hook.assert_called_once_with(
            store_module, "MooncakeStore", cpu_cache_methods.MooncakeStore, "__init__", ()
        )
        register.assert_any_call(store_init, make_hook.return_value, kinds.AROUND)
        declared = json.loads(
            (ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text(encoding="utf-8")
        )
        self.assertIn(store_init, declared["expected_hook_targets"])

    def test_dfs_registration_is_reachable_from_the_plugin_entry(self):
        path = ROOT / "hcu_sglang/__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        register = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register")
        self.assertTrue(any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "mooncake_dfs_integration"
            and n.func.attr == "register_hooks"
            for n in ast.walk(register)
        ))


if __name__ == "__main__":
    unittest.main()
