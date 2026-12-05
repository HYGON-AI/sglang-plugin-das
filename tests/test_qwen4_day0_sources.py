# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "tests/contracts/qwen4_day0_sources.json"


class Qwen4Day0SourceTests(unittest.TestCase):
    def test_pinned_licensing_and_source_preservation(self):
        data = json.loads(CONTRACT.read_bytes())
        self.assertRegex(data["source_head"], r"^[0-9a-f]{40}$")
        self.assertEqual(data["license_spdx"], "Apache-2.0")
        self.assertEqual(
            hashlib.sha256((ROOT / data["license_copy"]).read_bytes()).hexdigest(),
            data["source_license_sha256"],
        )
        targets = set()
        for row in data["files"]:
            with self.subTest(target=row["target"]):
                self.assertNotIn(row["target"], targets)
                targets.add(row["target"])
                source_paths = set()
                owned = (ROOT / row["target"]).read_bytes()
                self.assertEqual(hashlib.sha256(owned).hexdigest(), row["target_sha256"])
                text = owned.decode()
                for source in row["sources"]:
                    self.assertNotIn(source["source"], source_paths)
                    source_paths.add(source["source"])
                    self.assertRegex(source["source_sha256"], r"^[0-9a-f]{64}$")
                    self.assertTrue(source["definitions"])
                    for line in source["source_header_lines"]:
                        self.assertIn(line, text.splitlines()[:100])
                changes = row.get("reverse_replacements", [])
                if changes:
                    self.assertEqual(len(row["sources"]), 1)
                    for after, before in changes:
                        self.assertEqual(text.count(after), 1)
                        text = text.replace(after, before, 1)
                    self.assertEqual(
                        hashlib.sha256(text.encode()).hexdigest(),
                        row["sources"][0]["source_sha256"],
                    )
