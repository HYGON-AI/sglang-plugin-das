# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from hcu_sglang.eplb.hip_waterfill_remap import fused_hip_waterfill_remap_and_pad


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
class WaterfillOverflowTest(unittest.TestCase):
    def test_replica_table_boundary(self):
        for n in (127, 128, 129, 256):
            with self.subTest(active_experts=n):
                lids = torch.arange(n, device="cuda", dtype=torch.int32)
                # One replica per rank. All overflow traffic starts on rank 0.
                mapping = torch.stack((lids, lids + n), dim=1)
                ids = lids.repeat(2).view(-1, 1)
                self.assertTrue(
                    fused_hip_waterfill_remap_and_pad(
                        ids,
                        None,
                        mapping,
                        torch.full_like(lids, 2),
                        None,
                        zero_weights=False,
                        ep_size=2,
                        num_physical_experts=2 * n,
                    )
                )
                routed = ids.view(2, n).cpu()
                logical = torch.arange(n)
                self.assertTrue(((routed == logical) | (routed == logical + n)).all())
                # Counting fallback traffic lets waterfill equalize both ranks
                # regardless of which experts acquired the available slots.
                self.assertEqual((routed < n).sum().item(), n)
