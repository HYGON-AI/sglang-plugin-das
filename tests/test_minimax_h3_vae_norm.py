# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import Mock

import pytest
import torch

from hcu_sglang.multimodal_gen import minimax_h3_vae_norm as fusion


def test_norm_fusion_switch(monkeypatch):
    key = "SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_VAE_NORM_FUSION"
    monkeypatch.delenv(key, raising=False)
    assert not fusion.minimax_h3_vae_norm_fusion_enabled()
    for value in ("1", "true", "YES", "on"):
        monkeypatch.setenv(key, value)
        assert fusion.minimax_h3_vae_norm_fusion_enabled()
    for value in ("0", "false", "off"):
        monkeypatch.setenv(key, value)
        assert not fusion.minimax_h3_vae_norm_fusion_enabled()


def test_other_vae(monkeypatch):
    monkeypatch.setenv('SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_VAE_NORM_FUSION', '1')
    vae = object()
    assert fusion.after_vae_load(vae, None, None, None, 'audio_vae') is vae


@pytest.mark.parametrize('fused', [True, False])
def test_preserve_forward(fused):
    original = Mock()
    x = torch.ones(1)
    result = fusion._forward(None, original, None, x, fused_norm=fused, pending=x)
    assert result is original.return_value
    original.assert_called_once_with(x, None, fused_norm=fused, pending=x, pending_scale=None)


@pytest.mark.skipif(
    os.getenv('HCU_PLUGIN_RUN_GPU_TESTS') != '1' or not torch.cuda.is_available()
    or fusion.get_gcn_arch().partition(':')[0] != 'gfx936', reason='requires gfx936',
)
@torch.no_grad()
def test_decoder_norms():
    from sgl_kernel import rotary_embedding

    torch.manual_seed(1229)
    lib = fusion._library()
    stream = torch.cuda.current_stream().cuda_stream
    x = torch.randn(1, 1797, 2048, device='cuda')
    w = torch.randn(2048, device='cuda')
    ref = torch.nn.functional.rms_norm(x, (2048,), w, 1e-5).half()
    out = fusion._cast(lib, stream, x, w)
    assert torch.equal(ref.view(torch.short), out.view(torch.short))
    qkv = torch.randn(1, 1797, 6144, device='cuda', dtype=torch.half)
    before = qkv.clone()
    angles = torch.randn(1797, 24, device='cuda')
    cache = torch.cat((angles.cos(), angles.sin()), 1).half()
    pos = torch.randperm(1797, device='cuda')
    q, k, v = qkv.view(1, 1797, 32, 192).chunk(3, -1)
    q, k = [torch.nn.functional.rms_norm(t, (64,), eps=1e-5) for t in (q, k)]
    rotary_embedding(pos, q.view(1797, -1), k.view(1797, -1), 64, cache, True)
    outputs = fusion._qk(lib, stream, qkv, cache, pos)
    for ref, out in zip((q, k, v), outputs):
        assert torch.equal(ref.view(torch.short), out.view(torch.short))
    assert torch.equal(qkv, before)
