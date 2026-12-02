# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TypedDict, Unpack
import unittest
from unittest.mock import patch

from hcu_sglang.multimodal.glm5next_processor import _build_media_processors


PACKAGE = "hcu_sglang.multimodal.glm5next"
SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/multimodal/glm5next"
DOCSTRING = "Base video processor test documentation."


class Component:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class ImageProcessor(Component):
    pass


class ImageProcessorFast(ImageProcessor):
    def _preprocess(self):
        pass


class VideoProcessor(Component):
    pass


class Tokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<|image|>": 11, "<|video|>": 12}[token]


class ProcessorMixin:
    def __init__(self, *args, chat_template):
        self.chat_template = chat_template
        for name, argument in zip(self.attributes, args, strict=True):
            self.check_argument_for_proper_class(name, argument)
            setattr(self, name, argument)

    def check_argument_for_proper_class(self, name, argument):
        expected = {
            "image_processor": ImageProcessor,
            "tokenizer": Tokenizer,
            "video_processor": VideoProcessor,
        }[name]
        if not isinstance(argument, expected):
            raise TypeError(f"Invalid {name}")
        return expected


def add_start_docstrings(*parts):
    def decorate(cls):
        cls.__doc__ = "".join(parts) + (cls.__doc__ or "")
        return cls

    return decorate


def transformers_modules(docstring_present):
    video_utils = SimpleNamespace(BaseVideoProcessor=VideoProcessor)
    if docstring_present:
        video_utils.BASE_VIDEO_PROCESSOR_DOCSTRING = DOCSTRING
    return {
        "transformers": SimpleNamespace(video_processing_utils=video_utils),
        "transformers.video_processing_utils": video_utils,
        "transformers.processing_utils": SimpleNamespace(
            ImagesKwargs=TypedDict("ImagesKwargs", {}),
            VideosKwargs=TypedDict("VideosKwargs", {}),
            ProcessingKwargs=TypedDict("ProcessingKwargs", {}),
            ProcessorMixin=ProcessorMixin,
            MultiModalData=object,
            Unpack=Unpack,
        ),
        "transformers.image_utils": SimpleNamespace(
            OPENAI_CLIP_MEAN=(),
            OPENAI_CLIP_STD=(),
            ChannelDimension=object,
            ImageInput=object,
            PILImageResampling=SimpleNamespace(BICUBIC=3),
            SizeDict=dict,
            get_image_size=object,
        ),
        "transformers.utils": SimpleNamespace(
            logging=SimpleNamespace(get_logger=logging.getLogger),
            TensorType=object,
            add_start_docstrings=add_start_docstrings,
        ),
        "transformers.feature_extraction_utils": SimpleNamespace(BatchFeature=object),
        "transformers.image_processing_utils": SimpleNamespace(BatchFeature=object),
        "transformers.tokenization_utils_base": SimpleNamespace(
            PreTokenizedInput=list, TextInput=str
        ),
        "transformers.video_utils": SimpleNamespace(
            VideoInput=object,
            VideoMetadata=object,
            group_videos_by_shape=object,
            reorder_videos=object,
        ),
        "numpy": SimpleNamespace(ndarray=object),
        "torch": SimpleNamespace(Tensor=object),
        "torchvision.transforms.v2": SimpleNamespace(functional=object()),
        PACKAGE + ".image_processing_glm5next": SimpleNamespace(
            Glm5nextImageProcessor=ImageProcessor,
            Glm5nextImageProcessorFast=ImageProcessorFast,
            ResizeMode=str,
            _get_pad_content_size=object,
            smart_resize=object,
        ),
    }


class Glm5nextProcessorCompatTests(unittest.TestCase):
    def check_legacy_processor(self, docstring_present):
        with patch.dict(sys.modules, transformers_modules(docstring_present)):
            spec = importlib.util.spec_from_file_location(
                PACKAGE, SOURCE / "__init__.py"
            )
            package = importlib.util.module_from_spec(spec)
            sys.modules[PACKAGE] = package
            spec.loader.exec_module(package)

            self.assertEqual(
                DOCSTRING in package.Glm5nextVideoProcessor.__doc__, docstring_present
            )
            config = {
                "image_processor": {"image_processor_type": "Glm5NextImageProcessor"}
            }
            image, missing_video = _build_media_processors("legacy-checkpoint", config)
            tokenizer = Tokenizer()
            processor = package.Glm5nextProcessor(
                image, tokenizer, missing_video, "template"
            )
            self.assertIsNone(processor.video_processor)
            self.assertIs(processor.image_processor, image)
            self.assertIs(processor.tokenizer, tokenizer)
            self.assertEqual(processor.chat_template, "template")
            self.assertEqual(
                (processor.image_token_id, processor.video_token_id), (11, 12)
            )

            config["video_processor"] = {"min_image_tokens": 1, "max_image_tokens": 16}
            image, video = _build_media_processors("legacy-checkpoint", config)
            self.assertIsInstance(video, package.Glm5nextVideoProcessor)
            self.assertIs(
                package.Glm5nextProcessor(image, tokenizer, video).video_processor,
                video,
            )
            with self.assertRaisesRegex(TypeError, "video_processor"):
                package.Glm5nextProcessor(image, tokenizer, object())
            with self.assertRaisesRegex(TypeError, "image_processor"):
                package.Glm5nextProcessor(None, tokenizer, None)
            with self.assertRaisesRegex(TypeError, "tokenizer"):
                package.Glm5nextProcessor(image, None, None)

    def test_5_12_1_video_docstring_export(self):
        self.check_legacy_processor(docstring_present=True)

    def test_5_19_0_without_video_docstring_export(self):
        self.check_legacy_processor(docstring_present=False)
