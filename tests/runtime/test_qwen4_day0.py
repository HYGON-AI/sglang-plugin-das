# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_sglang.models.qwen import qsa_mtp_ring, qwen4_parser
from hcu_sglang.models.qwen.qwen4_parser_compat import ToolCallParseError


@pytest.fixture(scope="module")
def qwen4_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry

    qwen4_parser.register_hooks()
    qsa_mtp_ring.register_hooks()
    HookRegistry.apply_hooks()


def test_qwen4_auto_detection_leaves_other_templates_unchanged(qwen4_hooks):
    from sglang.srt.parser import template_detection as td
    from sglang.srt.server_args import _reasoning_parser_choices, _tool_call_parser_choices

    template = "Reasoning effort is set to preserve_thinking <function= <parameter="
    assert td.detect_reasoning_parser(template, None) == "qwen4"
    assert td.detect_tool_call_parser(template, None) == "qwen4"
    force, mode = td.detect_reasoning_pattern(template)
    assert not force and mode.default_enabled and mode.toggle_param == "enable_thinking"
    assert td.detect_tool_call_parser("<function= <parameter=", None) == "qwen3_coder"
    assert "qwen4" in _reasoning_parser_choices() and "qwen4" in _tool_call_parser_choices()


@pytest.mark.parametrize("thinking", [False, True])
def test_reasoning_before_tool_and_split_marker(qwen4_hooks, thinking):
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    text = "plan<tool_call> in reasoning</think>answer"
    expected = ("plan<tool_call> in reasoning", "answer") if thinking else ("", text)
    for cut in range(len(text) + 1):
        parser = ReasoningParser("qwen4", force_reasoning=thinking)
        parts = [
            parser.parse_stream_chunk(text[:cut]),
            parser.parse_stream_chunk(text[cut:]),
            parser.parse_stream_end(),
        ]
        assert tuple("".join(p[i] or "" for p in parts) for i in range(2)) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_native_typed_tool_parse(qwen4_hooks, stream):
    from sglang.srt.entrypoints.openai.protocol import Function, Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    p = FunctionCallParser(
        [Tool(type="function", function=Function(
            name="record_value", parameters={"type":"object","properties":{"value":{"type":"integer"}}},
        ))],
        "qwen4",
    )
    payload = "<tool_call>\n<function=record_value>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>"
    assert p.owns_tool_format()
    if stream:
        parsed = [p.parse_stream_chunk(ch) for ch in payload] + [p.parse_stream_end()]
    else:
        parsed = [p.parse_non_stream(payload)]
    assert not "".join(text for text, _ in parsed)
    calls = [item for _, items in parsed for item in items]
    assert [c.name for c in calls if c.name] == ["record_value"]
    assert json.loads("".join(c.parameters for c in calls)) == {"value":42}


@pytest.mark.parametrize("matched,raises", [(None, True), ("literal", False)])
def test_chat_parse_error_follows_natural_stop_rule(qwen4_hooks, matched, raises):
    from sglang.srt.entrypoints.openai.protocol import Function, Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    tool = Tool(type="function", function=Function(name="record_value"))
    def consume(serving, text, tools, reason):
        return FunctionCallParser(tools, serving.tool_call_parser).parse_non_stream(text)

    args = (consume, NS(tool_call_parser="qwen4"), "<tool_call>\n<function=record_value>\n", [tool], {"type":"stop","matched":matched})
    if raises:
        with pytest.raises(ToolCallParseError, match="call"):
            qwen4_parser.around_tool_calls(*args)
    else:
        assert not qwen4_parser.around_tool_calls(*args)[1]


def test_qsa_ring_preserves_pending_tail_and_bounds_on_same_request():
    old, new = 4, qsa_mtp_ring.pending_ring_size(4,5)
    assert new == 8
    req = torch.tensor([1])
    positions = torch.arange(15,20)
    amounts = torch.tensor([20])
    def slots(_instance, meta):
        return qsa_mtp_ring.pending_slots_provider(
            lambda **_: req * old + positions % old,
            token_to_batch_idx=torch.zeros(5,dtype=torch.int32), req_pool_indices=req,
            sequence_lengths=amounts, logical_positions=positions,
            compress_ratio=old,is_extend=False,
        )
    legacy = slots(None,None)
    assert legacy.unique().numel() == 4
    ring = qsa_mtp_ring._scoped(slots, None, None, NS(qsa_ring_size=new))
    torch.testing.assert_close(ring, new + positions % new)
    assert torch.arange(12,20).remainder(new).unique().numel() == 8
    assert qsa_mtp_ring._ring_scope.get() == 0

    def unexpected(*args):
        pytest.fail("widened verify fell through to the old ratio guard")
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    backend = NS(token_to_kv_pool=NS(qsa_ring_size=new),compress_ratio=old)
    qsa_mtp_ring.around_require_chain(unexpected,backend,ForwardMode.TARGET_VERIFY,NS(topk=1,draft_token_num=5))
    with pytest.raises(NotImplementedError, match="exceeds"):
        qsa_mtp_ring.around_require_chain(unexpected,backend,ForwardMode.TARGET_VERIFY,NS(topk=1,draft_token_num=6))
    with pytest.raises(NotImplementedError, match="topk=1"):
        qsa_mtp_ring.around_require_chain(unexpected,backend,ForwardMode.TARGET_VERIFY,NS(topk=2,draft_token_num=5))
