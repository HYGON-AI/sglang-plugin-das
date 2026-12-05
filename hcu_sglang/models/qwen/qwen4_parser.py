from contextvars import ContextVar
from typing import Optional

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    StreamingParseResult,
)

from hcu_sglang.models.qwen.qwen4_parser_compat import ToolCallParseError

_errors = ContextVar("qwen4_tool_errors", default=None)
_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe"})

class Qwen4ReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning of Qwen4: the prompt opens the think block and ``</think>`` closes it.

    The generation prompt ends with ``<think>``, or with ``<think></think>`` when
    thinking is off, so the output never opens a block itself: with thinking off
    all of it is the answer, and with thinking on only ``</think>`` ends the
    reasoning. A ``<think>`` or ``<tool_call>`` written inside either part is text.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=[
                "<tool_call>",
                "</tool_call>",
                "<|im_end|>",
                "<|endoftext|>",
            ],
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )
        # A continued assistant message never reopens the block either.
        self._in_reasoning = force_reasoning and (
            self.think_end_token not in self.previous_content
        )
        # An echoed opening token is dropped only at the very start of the output.
        self._at_output_start = not self.previous_content

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=text)
        if self._at_output_start:
            text = text.removeprefix(self.think_start_token)
        reasoning_text, _, normal_text = text.partition(self.think_end_token)
        return StreamingParseResult(
            reasoning_text=reasoning_text, normal_text=normal_text
        )

    def _strip_leading_think_start(self, text: str) -> str:
        return text

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=new_text)
        current_text = self._buffer + new_text
        if self._at_output_start:
            if (
                self.think_start_token.startswith(current_text)
                and current_text != self.think_start_token
            ):
                self._buffer = current_text
                return StreamingParseResult()
            current_text = current_text.removeprefix(self.think_start_token)
            self._at_output_start = False

        reasoning_text, end_token, normal_text = current_text.partition(
            self.think_end_token
        )
        if end_token:
            self._buffer = ""
            self._in_reasoning = False
            return StreamingParseResult(
                reasoning_text=reasoning_text, normal_text=normal_text
            )
        if not self.stream_reasoning:
            self._buffer = current_text
            return StreamingParseResult()
        holdback = self._ends_with_partial_token(current_text, self.think_end_token)
        self._buffer = current_text[len(current_text) - holdback :]
        return StreamingParseResult(
            reasoning_text=current_text[: len(current_text) - holdback]
        )



_QWEN4_REASONING_EFFORTS = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}


def _qwen4_reasoning_effort(effort) -> str:
    if isinstance(effort, str) and effort.lower() in _QWEN4_REASONING_EFFORTS:
        return _QWEN4_REASONING_EFFORTS[effort.lower()]
    # Numbers share the range of the top-level reasoning_effort field.
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        if 0 <= effort <= 0.99:
            if effort == 0:
                return "off"
            return "low" if effort < 1 / 3 else "high" if effort < 2 / 3 else "xhigh"
    raise ValueError(
        f"Unsupported reasoning_effort {effort!r} for Qwen4; expected one of "
        f"{sorted(_QWEN4_REASONING_EFFORTS)} or a number in [0, 0.99]"
    )


def _qwen4_thinking_kwargs(template_kwargs: dict) -> tuple[bool | None, str | None]:
    """The thinking toggle and Qwen4 effort in a set of template kwargs, rejecting
    the pairs the Qwen4 encoder rejects."""
    enable = template_kwargs.get("enable_thinking")
    if enable is not None and not isinstance(enable, bool):
        raise ValueError(
            f"Unsupported enable_thinking {enable!r} for Qwen4; expected true or false"
        )
    effort = template_kwargs.get("reasoning_effort")
    if effort is None:
        return enable, None
    effort = _qwen4_reasoning_effort(effort)
    if enable is not None and enable != (effort != "off"):
        raise ValueError(
            "Conflicting thinking settings for Qwen4: "
            f"enable_thinking={enable!r} with reasoning_effort={effort!r}"
        )
    return enable, effort


def _normalize_qwen4_request(
    request: ChatCompletionRequest, default_template_kwargs: dict
) -> None:
    """Resolve the request's thinking inputs into Qwen4's two template kwargs.

    An effort given as a template kwarg is final. Otherwise a thinking toggle
    outranks the request's effort tier, and the server's default template kwargs
    only fill what the request left unset.
    """
    kwargs = dict(request.chat_template_kwargs or {})
    enable, effort = _qwen4_thinking_kwargs(kwargs)
    if effort is None:
        if request.reasoning_effort is not None:
            effort = _qwen4_reasoning_effort(request.reasoning_effort)
        thinking_type = (
            thinking.get("type") if isinstance(thinking := getattr(request, "thinking", None), dict) else None
        )
        if enable is False:
            effort = "off"
        elif effort == "off" and thinking_type is not None:
            effort = None
    if effort is None:
        default_enable, default_effort = _qwen4_thinking_kwargs(default_template_kwargs)
        if default_effort is None and default_enable is False:
            default_effort = "off"
        if enable is None:
            effort = default_effort
        else:
            # Thinking is on with no tier named; "high" is the encoder's default.
            effort = default_effort if default_effort not in (None, "off") else "high"
    if effort is not None:
        kwargs["reasoning_effort"] = effort
        kwargs["enable_thinking"] = effort != "off"
        if "thinking" in kwargs:
            kwargs["thinking"] = kwargs["enable_thinking"]
    request.chat_template_kwargs = kwargs
    request.reasoning_effort = None


def _is_qwen4_template(ctx):
    return all(
        ctx.has_text(marker)
        for marker in (
            "Reasoning effort is set to ",
            "preserve_thinking",
            "<function=",
            "<parameter=",
        )
    )


def _checkpoint(config):
    text = getattr(config, "text_config", config)
    return any(
        value in _MODEL_TYPES
        for value in (
            getattr(config, "model_type", None),
            getattr(text, "model_type", None),
            getattr(text, "source_model_type", None),
        )
    )


def around_architecture(original, server_args, needs):
    result = original(server_args, needs)
    if result:
        return result
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.utils.hf_transformers_utils import get_config

    cfg = resolving_view(server_args)
    config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=getattr(cfg, "revision", None),
        model_config_parser=getattr(cfg, "model_config_parser", "auto"),
    )
    return dict.fromkeys(needs, "qwen4") if _checkpoint(config) else result


def _qwen4_reasoning(serving):
    return serving.reasoning_parser == "qwen4"


def around_convert(original, serving, request, *args, **kwargs):
    if _qwen4_reasoning(serving):
        _normalize_qwen4_request(request, serving.default_chat_template_kwargs)
    return original(serving, request, *args, **kwargs)


def around_process_messages(original, serving, request, is_multimodal):
    if _qwen4_reasoning(serving):
        _normalize_qwen4_request(request, serving.default_chat_template_kwargs)
    return original(serving, request, is_multimodal)


def after_keep_reasoning_tokens(result, serving, request):
    if _qwen4_reasoning(serving):
        request.skip_special_tokens = False


def around_thinking(original, serving, request):
    if not _qwen4_reasoning(serving):
        return original(serving, request)
    enable, effort = _qwen4_thinking_kwargs(request.chat_template_kwargs or {})
    return enable if enable is not None else effort != "off"


def around_reasoning_history(original, serving):
    if _qwen4_reasoning(serving):
        if getattr(serving.template_manager, "chat_template_name", None) is None:
            return True
    return original(serving)


def after_parse_non_stream(result, parser, *args, **kwargs):
    sink = _errors.get()
    error = getattr(parser.detector, "parse_error", None)
    if sink is not None and isinstance(error, ToolCallParseError):
        sink.append(error)


def _raise_natural_stop(error, finish_reason):
    if (
        error is not None
        and isinstance(finish_reason, dict)
        and finish_reason.get("type") == "stop"
        and not isinstance(finish_reason.get("matched"), str)
    ):
        raise error


def around_tool_calls(original, serving, text, tools, finish_reason, *args, **kwargs):
    if serving.tool_call_parser != "qwen4":
        return original(serving, text, tools, finish_reason, *args, **kwargs)
    incoming = dict(finish_reason)
    errors = []
    token = _errors.set(errors)
    try:
        result = original(serving, text, tools, finish_reason, *args, **kwargs)
    finally:
        _errors.reset(token)
    if errors:
        _raise_natural_stop(errors[0], incoming)
    return result


def around_build_chat(original, serving, *args, **kwargs):
    try:
        return original(serving, *args, **kwargs)
    except ToolCallParseError as exc:
        return serving.create_error_response(
            str(exc), err_type=exc.error_type, status_code=500
        )


async def around_tool_stream(
    original, serving, index, delta, parser_dict, content, request,
    has_tool_calls, created, continuous_usage_stats=False, flush=False,
):
    stream = original(
        serving, index, delta, parser_dict, content, request, has_tool_calls,
        created, continuous_usage_stats, flush,
    )
    if serving.tool_call_parser != "qwen4" or not flush:
        async for chunk in stream:
            yield chunk
        return
    chunks = [chunk async for chunk in stream]
    detector = getattr(parser_dict.get(index), "detector", None)
    _raise_natural_stop(
        getattr(detector, "parse_error", None), content["meta_info"].get("finish_reason")
    )
    for chunk in chunks:
        yield chunk


def register_hooks():
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES
    from sglang.srt.parser import template_detection as td
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if "qwen4" in FunctionCallParser.ToolCallParserEnum and "qwen4" in ReasoningParser.DetectorMap:
        return

    from hcu_sglang.models.qwen.qwen4_tool_detector import Qwen4Detector

    FunctionCallParser.ToolCallParserEnum.setdefault("qwen4", Qwen4Detector)
    ReasoningParser.DetectorMap.setdefault("qwen4", Qwen4ReasoningDetector)
    for names in (TOOL_CALL_PARSER_NAMES, REASONING_PARSER_NAMES):
        if "qwen4" not in names:
            names.append("qwen4")
    rule = td.DetectionRule(name="qwen4", value="qwen4", predicate=_is_qwen4_template)
    td.REASONING_PARSER_RULES = (rule, *td.REASONING_PARSER_RULES)
    td.TOOL_CALL_PARSER_RULES = (rule, *td.TOOL_CALL_PARSER_RULES)
    mode = td.DetectionRule(
        name="qwen4_reasoning_effort",
        value=td.ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True),
        predicate=_is_qwen4_template,
    )
    td.REASONING_MODE_RULES = (mode, *td.REASONING_MODE_RULES)
    HookRegistry.register(
        "sglang.srt.parser.template_detection._architecture_auto_parsers",
        around_architecture,
        HookType.AROUND,
    )
    chat = "sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat"
    responses = "sglang.srt.entrypoints.openai.serving_responses.OpenAIServingResponses"
    for target, hook, kind in (
        (chat + "._convert_to_internal_request", around_convert, HookType.AROUND),
        (chat + "._process_messages", around_process_messages, HookType.AROUND),
        (chat + "._patch_reasoning_skip_special_tokens", after_keep_reasoning_tokens, HookType.AFTER),
        (chat + "._get_reasoning_from_request", around_thinking, HookType.AROUND),
        (chat + ".supports_native_reasoning_history", around_reasoning_history, HookType.AROUND),
        (chat + "._process_tool_calls", around_tool_calls, HookType.AROUND),
        (chat + "._build_chat_response", around_build_chat, HookType.AROUND),
        (chat + "._process_tool_call_stream", around_tool_stream, HookType.AROUND),
        (responses + "._is_thinking_enabled_for_request", around_thinking, HookType.AROUND),
        ("sglang.srt.function_call.function_call_parser.FunctionCallParser.parse_non_stream", after_parse_non_stream, HookType.AFTER),
    ):
        HookRegistry.register(target, hook, kind)
