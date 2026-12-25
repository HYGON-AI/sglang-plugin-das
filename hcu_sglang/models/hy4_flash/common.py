# SPDX-FileCopyrightText: 2026 The GPUWorks Authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes
import os
from torch import nn
from sglang.srt.models.hunyuan_v4 import (
    HYV4Attention as HYV4Attention,
    HYV4ForCausalLM as HYV4ForCausalLM,
    HYV4HCHeadLayer as HYV4HCHeadLayer,
    HYV4HCLayer as HYV4HCLayer,
)

HYV4_PACKED_MODULES_MAPPING = {"gate_up_proj": ["gate_proj", "up_proj"]}


def get_loaded_hip_runtime():
    for name in ("libgalaxyhip.so", "libamdhip64.so"):
        try:
            return ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
        except OSError:
            continue
    raise RuntimeError("No HIP runtime loaded for HY4 Flash host embeddings")


class HYV4RotaryAdapter(nn.Module):
    def __init__(self, rope, mrope):
        super().__init__()
        self.rope = rope
        self.mrope = mrope

    @property
    def cos_sin_cache(self):
        return self.rope.cos_sin_cache

    @property
    def is_neox_style(self):
        return self.rope.is_neox_style

    def forward(self, positions, query, key):
        if positions.ndim == 1:
            return self.rope(positions, query, key)
        rotated_query, rotated_key = self.mrope(
            positions, query.flatten(1), key.flatten(1)
        )
        return rotated_query.view_as(query), rotated_key.view_as(key)


def hyv4_mrope_rows_are_equal(forward_mode):
    return (
        forward_mode.is_decode()
        or forward_mode.is_target_verify()
        or forward_mode.is_draft_extend_v2()
    )
