# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_sglang.models.qwen import gdn_alignment


@pytest.mark.parametrize("case", ["missing", "scaled", "dtype", "shape", "split", "tp", "model", "cpu", "arch"])
def test_keep_original(monkeypatch, case):
    weight = NS(
        shape=(12352, 2048), dtype=torch.bfloat16, is_cuda=True, device=NS(index=0)
    )
    layer = NS(
        _fused_in_proj_weight=weight,
        _fused_in_proj_scale=None,
        _fused_in_proj_qkvz_width=12288,
        attn_tp_size=1,
        config=NS(model_type="qwen4_exp_text"),
    )
    if case == "missing":
        layer._fused_in_proj_weight = None
    elif case == "scaled":
        layer._fused_in_proj_scale = object()
    elif case == "dtype":
        weight.dtype = torch.float16
    elif case == "shape":
        weight.shape = (12352, 4096)
    elif case == "split":
        layer._fused_in_proj_qkvz_width = 12224
    elif case == "tp":
        layer.attn_tp_size = 2
    elif case == "model":
        layer.config.model_type = "qwen3_5_text"
    elif case == "cpu":
        weight.is_cuda = False
    monkeypatch.setattr(gdn_alignment, "get_gcn_arch", lambda _: "gfx936" if case == "arch" else "gfx938")
    original = Mock()
    before = layer._fused_in_proj_weight
    assert gdn_alignment.finalize(original, layer) is original.return_value
    original.assert_called_once_with(layer)
    assert layer._fused_in_proj_weight is before
    assert not hasattr(layer, "_hcu_gdn_aligned")


def test_only_trim_padded_output():
    layer = NS()
    qkvz = object()
    ba = torch.arange(1024).view(2, 512)
    project = Mock(return_value=(qkvz, ba))
    assert gdn_alignment.project(project, layer, None)[1] is ba
    layer._hcu_gdn_aligned = True
    q, b = gdn_alignment.project(project, layer, None)
    assert q is qkvz
    assert torch.equal(b, ba[:, :64])
    project.return_value = (qkvz, b)
    assert gdn_alignment.project(project, layer, None)[1] is b
