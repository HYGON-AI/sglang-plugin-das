from types import SimpleNamespace

import pytest
import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.models.qwen import lm_head, qwen4_exp
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.plugins.hook_registry import HookRegistry, HookType


TARGET = "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head"


@pytest.mark.parametrize("enabled", [False, True])
def test_registration(monkeypatch, enabled):
    register_envs()
    monkeypatch.setenv("SGLANG_QWEN4_PAD_LM_HEAD", str(int(enabled)))
    monkeypatch.setattr(qwen4_exp, "is_hcu", lambda: True)
    hooks = []
    monkeypatch.setattr(HookRegistry, "register", lambda *args: hooks.append(args))
    qwen4_exp.register_hooks()
    assert ((TARGET, lm_head.around_compute_lm_head, HookType.AROUND) in hooks) == enabled


def test_cpu_fallback():
    args = (object(), torch.ones(1, 2048), object(), object())
    assert lm_head.around_compute_lm_head(lambda *a: a, *args) == args


class _Gfx938Input(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def test_upstream_out_kwarg(monkeypatch):
    """SGLang 1.0.0 hosts always call _compute_lm_head(..., out=...)."""
    proc = SimpleNamespace(use_fp32_lm_head=False, rl_on_policy_target=None)
    head = SimpleNamespace(weight=torch.randn(8, 2048).bfloat16(), quant_method=None)
    x = torch.randn(2, 2048).bfloat16()
    buffer = torch.empty(2, 8, dtype=torch.bfloat16)
    original = LogitsProcessor._compute_lm_head
    seen = []

    def spy(self, hidden, layer, bias=None, **kwargs):
        seen.append((hidden.shape[0], kwargs))
        return original(self, hidden, layer, bias, **kwargs)

    monkeypatch.setattr(LogitsProcessor, "_compute_lm_head", spy)
    HookRegistry._apply_target(TARGET, [(HookType.AROUND, lm_head.around_compute_lm_head, None)])
    call = LogitsProcessor._compute_lm_head
    expected = original(proc, x, head, None, out=buffer)
    actual = call(proc, x, head, None, out=buffer)
    assert seen == [(2, {"out": buffer})]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_out_kwarg_skips_padding(monkeypatch):
    """A padded GEMM cannot write into a buffer sized to the real rows."""
    monkeypatch.setattr(lm_head, "get_gcn_arch", lambda device: "gfx938")
    monkeypatch.setattr(lm_head, "_supported_weight", lambda head, shape: True)
    proc = SimpleNamespace(use_fp32_lm_head=False, rl_on_policy_target=None)
    head = SimpleNamespace(weight=torch.randn(8, 2048).bfloat16(), quant_method=None)
    x = _Gfx938Input(torch.randn(2, 2048).bfloat16())
    buffer = torch.empty(2, 8, dtype=torch.bfloat16)
    seen = []

    def spy(self, hidden, layer, bias=None, **kwargs):
        seen.append((hidden.shape[0], kwargs.get("out")))
        if kwargs.get("out") is not None:
            return kwargs["out"]
        return torch.zeros(hidden.shape[0], 8, dtype=hidden.dtype)

    assert lm_head.around_compute_lm_head(spy, proc, x, head, None, out=buffer) is buffer
    plain = lm_head.around_compute_lm_head(spy, proc, x, head, None)
    assert seen == [(2, buffer), (4, None)]
    assert plain.shape == (2, 8)


@pytest.fixture(scope="module", params=[1, 4])
def tp_size(request):
    return request.param


@pytest.fixture(scope="module", params=[torch.bfloat16, torch.float16])
def head(request, tp_size):
    if not torch.cuda.is_available() or lm_head.get_gcn_arch(0).split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    generator = torch.Generator(device="cuda").manual_seed(17)
    rows = 248320 // tp_size
    weight = torch.randn(rows, 2048, device="cuda", dtype=request.param, generator=generator)
    return SimpleNamespace(
        weight=weight, quant_method=None, tp_size=tp_size, org_vocab_size=248320,
        num_embeddings_padded=248320, num_embeddings_per_partition=rows,
    )


def test_logits_and_replay(head, monkeypatch):
    proc = SimpleNamespace(use_fp32_lm_head=False, rl_on_policy_target=None)
    original = LogitsProcessor._compute_lm_head
    seen = []

    def effective(self, x, layer, bias=None, **kwargs):
        seen.append(x.shape[0])
        return original(self, x, layer, bias, **kwargs)

    monkeypatch.setattr(LogitsProcessor, "_compute_lm_head", effective)
    HookRegistry._apply_target(TARGET, [(HookType.AROUND, lm_head.around_compute_lm_head, None)])
    call = LogitsProcessor._compute_lm_head
    generator = torch.Generator(device="cuda").manual_seed(29)
    for rows in (1, 2, 3, 4):
        x = torch.randn(rows, 2048, device="cuda", dtype=head.weight.dtype, generator=generator)
        expected = original(proc, x, head)
        actual = call(proc, x, head)
        padded = rows <= 2 and x.dtype == torch.bfloat16
        assert seen[-1] == (4 if padded else rows)
        buffer = torch.empty(rows, head.weight.shape[0], device="cuda", dtype=head.weight.dtype)
        expected = original(proc, x, head, None, out=buffer)
        seen.clear()
        actual = call(proc, x, head, None, out=buffer)
        assert seen == [rows]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if not padded:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            continue
        reference = x.float() @ head.weight.float().T
        for logits in (expected, actual):
            torch.testing.assert_close(
                logits.float(), reference, rtol=torch.finfo(x.dtype).eps, atol=5e-4
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = call(proc, x, head)
        x.normal_(generator=generator)
        graph.replay()
        torch.testing.assert_close(output, call(proc, x, head), rtol=0, atol=0)


def test_fallbacks(head, monkeypatch):
    proc = SimpleNamespace(use_fp32_lm_head=False, rl_on_policy_target=None)
    x = torch.ones(1, 2048, device="cuda", dtype=head.weight.dtype)

    def check(layer, bias=None):
        args = (proc, x, layer, bias)
        result = lm_head.around_compute_lm_head(lambda *a: a, *args)
        assert result == args

    check(SimpleNamespace(weight=head.weight[:128]))
    check(SimpleNamespace(**vars(head), apply_lora=True))
    if head.tp_size == 4:
        check(SimpleNamespace(weight=head.weight))
        check(SimpleNamespace(**{**vars(head), "num_embeddings_padded": 248576}))
    check(head, object())
    proc.use_fp32_lm_head = True
    check(head)
    proc.use_fp32_lm_head = False
    monkeypatch.setattr(lm_head, "get_gcn_arch", lambda device: "gfx936")
    check(head)
