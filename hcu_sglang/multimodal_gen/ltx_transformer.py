import ast
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache, wraps
from importlib import import_module
from types import FunctionType
import hashlib
import inspect
import logging
import textwrap

from hcu_sglang.config import ltx_transformer_options

logger = logging.getLogger(__name__)
_MODEL = "sglang.multimodal_gen.runtime.models.dits.ltx_2."
_STAGE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2."
_NORM_SOURCE_SHA256 = "1abb04eea15a3120ff55c78011abfe57277dc321e0883e5171a17cc3c4265b66"


def after_model_kwargs(result, stage, ctx, batch, model_inputs):
    from hcu_sglang.multimodal_gen.ltx_adaln import eligible
    from sglang.multimodal_gen.runtime.distributed import get_sp_world_size

    if ltx_transformer_options()[1]:
        result = dict(result)
        result["_ltx_uniform_adaln_condition"] = eligible(ctx, batch, get_sp_world_size())
    return result


@lru_cache(maxsize=None)
def _signature(original):
    return inspect.signature(original)


def _supports_inference(hidden_states):
    import torch

    return (torch.version.hip is not None and hidden_states.is_cuda
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing())


def around_model_forward(original, model, hidden_states, *args, **kwargs):
    pointwise, adaln, verify = ltx_transformer_options()
    proof = kwargs.pop("_ltx_uniform_adaln_condition", False)
    if not (pointwise or adaln) or not _supports_inference(hidden_states):
        return original(model, hidden_states, *args, **kwargs)
    with ExitStack() as stack:
        if pointwise:
            from hcu_sglang.multimodal_gen.ltx_pointwise import (
                PointwiseRuntime, _POINTWISE_CURRENT,
            )

            runtime = getattr(model, "_ltx_pointwise_runtime", None)
            if runtime is None:
                runtime = PointwiseRuntime()
                model._ltx_pointwise_runtime = runtime
            token = _POINTWISE_CURRENT.set(runtime)
            stack.callback(_POINTWISE_CURRENT.reset, token)
        scope = None
        if adaln and proof:
            from hcu_sglang.multimodal_gen.ltx_adaln import Scope, _ADALN_CURRENT

            arguments = _signature(original).bind(model, hidden_states, *args, **kwargs)
            if not arguments.arguments.get("video_memory_prefix_len", 0):
                scope = Scope("post_projection", "plugin", verify)
                scope.model = model
                scope.batch_size = hidden_states.shape[0]
                token = _ADALN_CURRENT.set(scope)
                stack.callback(_ADALN_CURRENT.reset, token)
        try:
            return original(model, hidden_states, *args, **kwargs)
        finally:
            if scope is not None:
                stats = getattr(model, "_hcu_ltx_adaln_stats", None)
                if stats is None:
                    stats = model._hcu_ltx_adaln_stats = Counter()
                first = not stats["post_projection_calls"]
                stats.update(scope.counts)
                if first and scope.counts["post_projection_calls"]:
                    logger.info("LTX_ADALN_POST_PROJECTION_READY counts=%s shapes=%s",
                                dict(scope.counts), dict(scope.shapes))


def around_adaln_forward(original, module, *args, **kwargs):
    from hcu_sglang.multimodal_gen.ltx_adaln import _ADALN_CURRENT, compact_projected

    result = original(module, *args, **kwargs)
    scope = _ADALN_CURRENT.get()
    if scope is None:
        return result
    name = next((name for name in ("adaln_single", "audio_adaln_single")
                 if module is getattr(scope.model, name, None)), None)
    if name is None:
        return result
    if len(result) != 2 or any(x.ndim != 2 or x.shape[0] % scope.batch_size for x in result):
        raise RuntimeError("LTX AdaLN projection output contract changed")
    temb, embedded = (x.view(scope.batch_size, -1, x.shape[-1]) for x in result)
    compact = compact_projected(scope.model, name, temb, embedded,
                                eligible_uniform=True, video_memory_prefix_len=0)
    return tuple(x.view(-1, x.shape[-1]) for x in compact)


def _try_leaf(kind, original, *args):
    from hcu_sglang.multimodal_gen.ltx_pointwise import current_runtime

    runtime = current_runtime()
    if runtime is not None:
        result = getattr(runtime, kind)(*args)
        if result is not None:
            return result
    return original(*args)


def around_modulate(original, x, scale, shift):
    return _try_leaf("modulate", original, x, scale, shift)


def around_ada9(original, table, batch_size, timestep):
    return _try_leaf("ada9", original, table, batch_size, timestep)


@lru_cache(maxsize=None)
def _norm_globals(original):
    syntax = ast.parse(textwrap.dedent(inspect.getsource(original)))
    for node in ast.walk(syntax):
        if getattr(node, "type_params", None) == []:
            node._fields = tuple(name for name in node._fields if name != "type_params")
    node = syntax.body[0]
    digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if digest != _NORM_SOURCE_SHA256:
        raise RuntimeError("LTX TP RMSNorm baseline changed; review reduction and adapter ownership")
    return original.__globals__


def around_tp_norm(original, norm, x):
    from hcu_sglang.multimodal_gen.ltx_pointwise import _bf16_inputs, current_runtime
    import torch

    runtime = current_runtime()
    if runtime is None or not _bf16_inputs(x):
        return original(norm, x)
    namespace = _norm_globals(original)
    if namespace["get_tp_world_size"]() == 1:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
    else:
        local_sumsq = x.float().pow(2).sum(dim=-1, keepdim=True)
        global_sumsq = namespace["tensor_model_parallel_all_reduce"](local_sumsq)
        var = global_sumsq / float(norm.full_hidden_size)
    inv_rms_fp32 = torch.rsqrt(var + norm.eps)
    result = runtime.norm_epilogue(x, inv_rms_fp32, norm.weight)
    if result is not None:
        return result
    return (x.float() * inv_rms_fp32).to(x.dtype) * norm.weight.to(x.dtype)


def _native_ltx():
    return import_module(_MODEL.rstrip("."))


def _function_hash(original):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    for child in ast.walk(tree):
        if getattr(child, "type_params", None) == []:
            child._fields = tuple(f for f in child._fields if f != "type_params")
    return hashlib.sha256(ast.dump(tree.body[0], include_attributes=False).encode()).hexdigest()


@lru_cache(maxsize=None)
def _bind_method(original, donor, expected):
    from hcu_sglang.multimodal_gen import ltx_methods, ltx_pointwise

    if not isinstance(original, FunctionType) or original.__closure__ or _function_hash(original) != expected:
        raise RuntimeError("LTX 0.5.22 method changed; review baseline and wrapper ownership")
    namespace = dict(original.__globals__)
    namespace["_pointwise_runtime"] = ltx_pointwise.current_runtime
    namespace["_reference_residual_gate_add"] = namespace["residual_gate_add"]
    for name in ("residual_gate_add", "_ltx2_masked_residual_gate_add", "_ltx2_attention_scale_gate"):
        helper = getattr(ltx_methods, name)
        namespace[name] = FunctionType(helper.__code__, namespace, name, helper.__defaults__)
    result = FunctionType(donor.__code__, namespace, original.__name__, donor.__defaults__)
    result.__kwdefaults__ = donor.__kwdefaults__
    return wraps(original)(result)


def _replacement(original, donor, expected):
    @wraps(original)
    def forward(*args, **kwargs):
        from hcu_sglang.multimodal_gen.ltx_pointwise import current_runtime

        if current_runtime() is None:
            return original(*args, **kwargs)
        return _bind_method(original, donor, expected)(*args, **kwargs)
    return forward


def register_hooks(registry=None):
    pointwise, adaln, _ = ltx_transformer_options()
    if not (pointwise or adaln):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is None:
        registry = HookRegistry
    targets = [("LTX2VideoTransformer3DModel.forward", around_model_forward)]
    if pointwise:
        from hcu_sglang.multimodal_gen import ltx_methods

        native = _native_ltx()
        targets.extend([
            ("_ltx2_modulate", around_modulate),
            ("_ltx2_try_fused_ada_values9", around_ada9),
            ("LTX2TPRMSNormAcrossHeads.forward", around_tp_norm),
        ])
        for name, expected in (
            ("LTX2Attention", "d348147dea5d4770aad1744847f5ada4f9dfcc3412af10f19582f6194a35d0de"),
            ("LTX2TransformerBlock", "0a7547fa09e75d32b9ed7e6fdf83b3398b1e859041afe1bd8278fbcb9d3cb102"),
        ):
            original = getattr(native, name).forward
            donor = getattr(ltx_methods, name).forward
            registry.register(_MODEL + name + ".forward", _replacement(original, donor, expected), HookType.REPLACE)
    if adaln:
        targets.append(("LTX2AdaLayerNormSingle.forward", around_adaln_forward))
        registry.register(_STAGE + "denoising.LTX2DenoisingStage._build_ltx2_base_model_kwargs",
                          after_model_kwargs, HookType.AFTER)
    for target, hook in targets:
        registry.register(_MODEL + target, hook, HookType.AROUND)
