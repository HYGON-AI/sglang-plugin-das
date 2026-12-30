import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.models.deepseek.current_v4.hcu_backend import decode_select, lightop_indexer


SWITCH = "SGLANG_HCU_DSV41_BF16_DEEPSELECT"
MODE = "DEEP_SELECT_SPLIT_MODE"


def setup_backend(monkeypatch):
    register_envs()
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(MODE, raising=False)
    monkeypatch.delenv("DG_FP4_PAGED_MQA_KERNEL", raising=False)
    monkeypatch.setattr(lightop_indexer, "_is_hcu", True)
    monkeypatch.setattr(lightop_indexer, "_fp4_paged_logits_backend", lambda: "deepgemm")
    dg = SimpleNamespace(paged_mqa_logits_fp4=lambda *args, out_dtype=None: out_dtype)
    monkeypatch.setattr(lightop_indexer, "_deepgemm_module", lambda: dg)
    ds = SimpleNamespace(get_stride_requirement=lambda: (16, 16), topk=Mock())
    monkeypatch.setitem(sys.modules, "deep_select", ds)
    return dg


@pytest.fixture(autouse=True)
def clear_dispatch():
    with patch.dict(os.environ):
        decode_select._backend.cache_clear()
        yield
        decode_select._backend.cache_clear()


def slots():
    return torch.empty((6, 512), dtype=torch.int32)


@pytest.mark.parametrize("value", [None, "off", "global_both"])
def test_default_select_and_user_policy(monkeypatch, value):
    setup_backend(monkeypatch)
    if value is not None:
        monkeypatch.setenv(MODE, value)
    assert decode_select.eligible(slots(), None)
    assert os.environ[MODE] == (value or "global_histogram")


@pytest.mark.parametrize("case", ["disabled", "missing", "old_dg", "old_ds", "lightop", "bf8", "non_hcu"])
def test_fp32_fallback(monkeypatch, case):
    dg = setup_backend(monkeypatch)
    if case == "disabled":
        monkeypatch.setenv(SWITCH, "0")
    elif case == "missing":
        monkeypatch.setitem(sys.modules, "deep_select", None)
    elif case == "old_dg":
        dg.paged_mqa_logits_fp4 = lambda *args: None
    elif case == "old_ds":
        monkeypatch.setitem(sys.modules, "deep_select", SimpleNamespace(topk=Mock()))
    elif case == "lightop":
        monkeypatch.setattr(lightop_indexer, "_fp4_paged_logits_backend", lambda: "lightop")
    elif case == "bf8":
        monkeypatch.setenv("DG_FP4_PAGED_MQA_KERNEL", "bf8")
    else:
        monkeypatch.setattr(lightop_indexer, "_is_hcu", False)
    assert not decode_select.eligible(slots(), None)
    assert MODE not in os.environ


def test_raw_indices_and_unsupported_layout(monkeypatch):
    setup_backend(monkeypatch)
    out = slots()
    assert not decode_select.eligible(out, out)
    assert not decode_select.eligible(out[:, :256], None)
    assert not decode_select.eligible(out.long(), None)
    assert not decode_select.eligible(torch.empty(512, 6, dtype=torch.int32).t(), None)
    assert MODE not in os.environ


def test_deepgemm_output_kwarg(monkeypatch):
    dg = setup_backend(monkeypatch)
    op = dg.paged_mqa_logits_fp4 = Mock()
    args = ((None, None), None, None, torch.tensor([10]), None, None, 512, 64)
    lightop_indexer.paged_mqa_logits_fp4(*args)
    assert op.call_args.kwargs == {}
    lightop_indexer.paged_mqa_logits_fp4(*args, bf16=True)
    assert op.call_args.kwargs == {"out_dtype": torch.bfloat16}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("page_size", [8, 64])
def test_deepselect_slots(monkeypatch, page_size):
    register_envs()
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(lightop_indexer, "_fp4_paged_logits_backend", lambda: "deepgemm")
    if decode_select._backend() is None:
        pytest.skip("requires compatible DeepGEMM and DeepSelect packages")
    lens = torch.tensor([0, 1, 511, 512, 513, 997], dtype=torch.int32, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(42)
    scores = torch.randn(6, 1003, device="cuda", dtype=torch.bfloat16, generator=rng)
    pages = torch.arange(1024 // page_size, dtype=torch.int32, device="cuda").flip(0)
    pages = pages.repeat(6, 1)
    pages[2, 1] = -1
    out = slots().cuda()
    decode_select.transform(scores, lens, pages, out, page_size)
    logical = torch.arange(512, device="cuda")
    ids = pages[:4, logical // page_size]
    valid = (logical < lens[:4, None]) & (ids >= 0)
    expected = torch.where(valid, ids * page_size + logical % page_size, -1)
    assert torch.equal(out[:4], expected)
    for row, length in [(4, 513), (5, 997)]:
        idx = (pages.size(1) - 1 - out[row] // page_size) * page_size + out[row] % page_size
        assert torch.all((idx >= 0) & (idx < length))
        assert idx.unique().numel() == 512
        assert torch.equal(scores[row, idx.long()].sort(descending=True).values,
                           scores[row, :length].topk(512).values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
def test_bf16_candidate_table():
    from hcu_sglang.models.deepseek.current_v4.hcu_backend.candidate_indexer_lightop import (
        _fast_candidate_block_table,
    )

    lengths = [0, 1, 7, 8, 9, 16383, 16384, 16385, 17003]
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    pages = torch.arange(272, dtype=torch.int32, device="cuda").flip(0).repeat(len(lens), 1)
    logits = torch.arange(17024, device="cuda").neg().bfloat16().repeat(len(lens), 1)
    blocks, valid = _fast_candidate_block_table(logits, lens, pages, 64, 2048, 8)
    for r, length in enumerate(lengths):
        count = (length + 7) // 8
        kept = min(count, 2048)
        expected = (kept - 1) * 8 + (length - 1) % 8 + 1 if length else 0
        assert valid[r].item() == expected
        if not kept:
            continue
        selected = blocks[r, :kept]
        ids = (271 - selected // 8) * 8 + selected % 8
        assert ids[-1].item() == count - 1
        assert (ids[1:] > ids[:-1]).all()
        assert ids.min() >= 0
        values = logits[r, :count * 8:8].float()
        values[-1] = float("inf")
        assert torch.equal(values[ids.long()].sort(descending=True).values, values.topk(kept).values)
