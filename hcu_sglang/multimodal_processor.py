"""Compatibility hooks for the generic Transformers multimodal processor."""

from __future__ import annotations

from functools import partial, wraps
from importlib import import_module
from inspect import Parameter, signature
from typing import Any, Callable


def after_load_processor(result, *args, **kwargs):
    _adapt_glm5next_image_processor(getattr(result, "image_processor", result))
    return result


def after_load_encoder_processor(result, preprocessor, *args, **kwargs):
    _adapt_glm5next_image_processor(preprocessor.image_processor)
    return result


def _adapt_glm5next_image_processor(image_processor):
    cls = type(image_processor)
    if cls.__name__ not in {"Glm5nextImageProcessorFast", "Glm5NextImageProcessorFast"}:
        return

    original = cls._preprocess
    if getattr(original, "_sglang_resample_compat", False):
        return
    preprocess_signature = signature(original)
    interpolation = preprocess_signature.parameters.get("interpolation")
    if interpolation is None or interpolation.default is not Parameter.empty:
        return

    resize = cls.resize
    resize_signature = signature(resize)
    if (
        "resample" in resize_signature.parameters
        and "interpolation" not in resize_signature.parameters
        and not getattr(resize, "_sglang_resize_compat", False)
    ):

        @wraps(resize)
        def resize_compat(self, *args, **kwargs):
            if "interpolation" in kwargs:
                interpolation = kwargs.pop("interpolation")
                if "resample" not in resize_signature.bind_partial(
                    self, *args, **kwargs
                ).arguments:
                    kwargs["resample"] = interpolation
            return resize(self, *args, **kwargs)

        resize_compat._sglang_resize_compat = True
        cls.resize = resize_compat

    @wraps(original)
    def preprocess(self, *args, **kwargs):
        if "interpolation" not in preprocess_signature.bind_partial(
            self, *args, **kwargs
        ).arguments:
            from transformers.image_utils import pil_torch_interpolation_mapping

            resample = kwargs.get("resample", self.resample)
            kwargs["interpolation"] = pil_torch_interpolation_mapping.get(
                resample, resample
            )
        return original(self, *args, **kwargs)

    preprocess._sglang_resample_compat = True
    cls._preprocess = preprocess


def _run_encoder_worker(module_name, worker_name, *args, **kwargs):
    from sglang.srt.plugins import load_plugins

    module = import_module(module_name)
    worker = getattr(module, worker_name)
    load_plugins()
    return worker(*args, **kwargs)


def _before_launch_encoder_workers(module_name, worker_name, *args, **kwargs):
    module = import_module(module_name)
    worker = getattr(module, worker_name)
    if getattr(worker, "func", None) is not _run_encoder_worker:
        setattr(
            module,
            worker_name,
            partial(_run_encoder_worker, worker.__module__, worker.__name__),
        )


def after_build_mm_items(
    items: list[Any], processor: Any, processor_output: dict, input_ids: Any
) -> list[Any]:
    del processor_output
    from sglang.srt.managers.schedule_batch import Modality

    multi_images = getattr(Modality, "MULTI_IMAGES", None)
    if multi_images is None:
        return items

    image_token_id = processor.mm_tokens.image_token_id
    if image_token_id is None:
        return items
    for item in items:
        if item.modality == multi_images:
            item.offsets = processor.get_mm_items_offset(input_ids, image_token_id)
    return items


async def around_process_mm_data_async(
    original: Callable[..., Any], *args, **kwargs
) -> Any:
    output = await original(*args, **kwargs)
    if output is None:
        return None

    token_type_ids = getattr(output, "token_type_ids", None)
    if token_type_ids is not None and not isinstance(token_type_ids, list):
        tolist = getattr(token_type_ids, "tolist", None)
        if tolist is not None:
            output.token_type_ids = tolist()
    return output


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    encoder = "sglang.srt.disaggregation.encoder"
    HookRegistry.register(
        f"{encoder}.preprocessor.EncoderPreprocessor._load_mm_processor",
        after_load_encoder_processor,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.utils.hf_transformers.processor.get_processor",
        after_load_processor,
        HookType.AFTER,
    )
    for module_name, launch, worker in (
        (f"{encoder}.runtime", "launch_local_runtime", "launch_encoder"),
        (f"{encoder}.runtime", "launch_dp_runtime", "launch_dp_worker"),
        (f"{encoder}.grpc_server", "serve_grpc_encoder", "launch_encoder"),
    ):
        HookRegistry.register(
            f"{module_name}.{launch}",
            partial(_before_launch_encoder_workers, module_name, worker),
            HookType.BEFORE,
        )

    target = (
        "sglang.srt.multimodal.processors.transformers_auto."
        "TransformersAutoMultimodalProcessor"
    )
    HookRegistry.register(
        f"{target}._build_mm_items", after_build_mm_items, HookType.AFTER
    )
    HookRegistry.register(
        f"{target}.process_mm_data_async",
        around_process_mm_data_async,
        HookType.AROUND,
    )
