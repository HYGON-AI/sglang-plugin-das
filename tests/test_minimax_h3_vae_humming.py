# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_sglang.multimodal_gen import minimax_h3_vae_humming as hooks


@pytest.mark.parametrize("component,enabled", [("video_vae", "0"), ("audio_vae", "1"), ("vae", "1")])
def test_off_or_unrelated_component(monkeypatch, component, enabled):
    monkeypatch.setenv("SGLANG_MINIMAX_H3_VAE_HUMMING", enabled)
    model = object()
    assert hooks.after_vae_load(model, None, None, None, component) is model


def test_unsupported_weights_leave_all_modules_unchanged():
    block = SimpleNamespace(attn=SimpleNamespace(to_qkv=torch.nn.Linear(8, 4)), ff=SimpleNamespace(w1=None))
    original = block.attn.to_qkv
    lib = Mock()
    assert hooks._install(SimpleNamespace(transformer_blocks=[block]), lib) == 0
    assert block.attn.to_qkv is original
    lib.pack_w16a16_n32.assert_not_called()


@pytest.mark.skipif(
    os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") != "1" or not torch.cuda.is_available()
    or hooks.get_gcn_arch().partition(":")[0] != "gfx936",
    reason="requires gfx936 and Humming",
)
def test_decode_projections():
    pytest.importorskip("humming")
    from humming.ops import hip_w16a16 as lib

    torch.manual_seed(72)
    def linear(n):
        return torch.nn.Linear(2048, n, dtype=torch.float16).eval()

    block = SimpleNamespace(attn=SimpleNamespace(to_qkv=linear(6144), to_out=linear(32)),
                            ff=SimpleNamespace(w1=linear(16384), w2=linear(32)))
    decoder = SimpleNamespace(transformer_blocks=[block])
    native = block.attn.to_qkv, block.ff.w1
    untouched = block.attn.to_out, block.ff.w2
    assert hooks._install(decoder, lib) == 2
    assert hooks._install(decoder, lib) == 0
    assert untouched == (block.attn.to_out, block.ff.w2)
    for old, new, group in zip(native, (block.attn.to_qkv, block.ff.w1), (8, 15)):
        assert new.group_m == group
        assert torch.equal(old.weight, new.weight)
        old.cuda()
        new.cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for rows in (1797, 17):
                x = torch.randn((1, rows, 2048), device="cuda")
                assert torch.equal(new(x), old(x))
        assert not new.report
