import os

import pytest
import torch
import torch.nn.functional as F

from hcu_sglang.environ import register_envs
from hcu_sglang.models.qwen import hc_mix, qwen4_exp
from sglang.srt.layers import hyperconnection as H
from sglang.srt.plugins.hook_registry import HookRegistry


INIT = "sglang.srt.layers.hyperconnection.GatedResidual.__init__"
FUSED = "sglang.srt.layers.hyperconnection.fused_hc_mix"


def register(monkeypatch, enabled):
    register_envs()
    monkeypatch.setenv("SGLANG_QWEN4_BLAS_HC_MIX", str(int(enabled)))
    monkeypatch.setenv("SGLANG_QWEN4_SPLIT_HC_MIX", "0")
    monkeypatch.setattr(qwen4_exp, "is_hcu", lambda: True)
    hooks = {}
    monkeypatch.setattr(HookRegistry, "register", lambda name, fn, kind: hooks.update({name: (kind, fn, None)}))
    qwen4_exp.register_hooks()
    return hooks


def test_disabled(monkeypatch):
    hooks = register(monkeypatch, False)
    assert INIT not in hooks
    args = (object(), object(), object(), 4, 2048)
    assert hooks[FUSED][1](lambda *a: a, *args) == args


@pytest.fixture
def mixer(monkeypatch):
    if os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("HCU GPU lane required")
    if hc_mix.get_gcn_arch().split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    hooks = register(monkeypatch, True)
    monkeypatch.setattr(H.GatedResidual, "__init__", H.GatedResidual.__init__)
    monkeypatch.setattr(H, "fused_hc_mix", H.fused_hc_mix)
    for target in (INIT, FUSED):
        HookRegistry._apply_target(target, [hooks[target]])
    config = H.HyperConnectionConfig(hc_count=4, hidden_size=2048, hc_lowrank=256,
                                     params_dtype=torch.bfloat16, hc_per_branch_norm=True)
    return H.GatedResidual(config).cuda().bfloat16()


@pytest.mark.parametrize("rows", [1, 3, 8, 16, 17, 48, 128])
@torch.no_grad()
def test_mix_replay(mixer, rows, monkeypatch):
    torch.manual_seed(123 + rows)
    x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
    down = mixer.input_mix_weight_down.weight
    up = mixer.input_mix_weight_up.weight
    down.normal_(std=0.01)
    up.normal_(std=0.03)
    calls = []
    impl = hc_mix.blas_mix

    def tracked(*args):
        calls.append(args[0].shape)
        return impl(*args)

    monkeypatch.setattr(hc_mix, "blas_mix", tracked)
    for _ in range(3):
        mixer.mix(x, normalized_input=x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, state = mixer.mix(x, normalized_input=x)
    assert calls == [x.shape] * 4
    assert state[0] is x and state[1] is x
    for _ in range(3):
        x.normal_()
        down.normal_(std=0.01)
        up.normal_(std=0.03)
        graph.replay()
        hidden = F.silu(F.linear(x, down).float() / 4).bfloat16()
        gate = torch.sigmoid(F.linear(hidden, up).float())
        ref = (gate * x.float()).view(rows, 4, 2048).mean(1).bfloat16()
        torch.testing.assert_close(out, ref, rtol=0.015, atol=0.004)


@torch.no_grad()
def test_fallbacks(mixer, monkeypatch):
    from sglang.kernels.ops.gemm import hc_mix as upstream

    x = torch.ones(4, 8192, device="cuda", dtype=torch.bfloat16)
    d = mixer.input_mix_weight_down.weight
    u = mixer.input_mix_weight_up.weight
    supports = hc_mix._supports_blas_mix
    assert not supports(x[:0], d, u, 4, 2048)
    assert not supports(x.expand(33, -1, -1).reshape(132, -1), d, u, 4, 2048)
    assert not supports(x, d[:128], u[:, :128], 4, 2048)
    assert not supports(x.half(), d.half(), u.half(), 4, 2048)
    assert not supports(x.T.contiguous().T, d, u, 4, 2048)
    assert not supports(x, d, u, 8, 1024)
    monkeypatch.setattr(hc_mix, "get_gcn_arch", lambda device: "gfx936")
    assert not supports(x, d, u, 4, 2048)
    monkeypatch.setattr(hc_mix, "get_gcn_arch", lambda device: "gfx938")
    monkeypatch.setattr(upstream, "_deterministic_inference", lambda: True)
    assert not supports(x, d, u, 4, 2048)
