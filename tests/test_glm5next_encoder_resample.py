import pickle
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from hcu_sglang import multimodal_processor as mm


class TorchvisionBackend:
    resample = 3

    def preprocess(self, images, **kwargs):
        kwargs.setdefault("resample", self.resample)
        return self._preprocess(images=images, **kwargs)

    def resize(self, images, size, resample="bilinear", **kwargs):
        return images, size, resample


class Glm5nextEncoderResampleTests(unittest.TestCase):
    def test_legacy_checkpoint_preprocess_uses_model_resample_mode(self):
        class Glm5nextImageProcessorFast(TorchvisionBackend):
            def _preprocess(self, images, interpolation, **kwargs):
                return self.resize(images, size=(28, 28), interpolation=interpolation)

        image_processor = Glm5nextImageProcessorFast()
        image = object()
        with self.assertRaisesRegex(
            TypeError, "required positional argument: 'interpolation'"
        ):
            image_processor.preprocess(image)

        image_utils = ModuleType("transformers.image_utils")
        image_utils.pil_torch_interpolation_mapping = {3: "bicubic", 0: "nearest"}
        encoder = SimpleNamespace(image_processor=image_processor)
        mm.after_load_encoder_processor(None, encoder)
        adapted = type(image_processor)._preprocess
        self.assertIs(mm.after_load_processor(encoder), encoder)
        self.assertIs(type(image_processor)._preprocess, adapted)

        with patch.dict(sys.modules, {"transformers.image_utils": image_utils}):
            self.assertEqual(
                image_processor.preprocess(image), (image, (28, 28), "bicubic")
            )
            self.assertEqual(
                image_processor.preprocess(image, resample=0),
                (image, (28, 28), "nearest"),
            )
            self.assertEqual(
                image_processor._preprocess(image, "explicit"),
                (image, (28, 28), "explicit"),
            )

    def test_processor_with_native_resample_signature_is_unchanged(self):
        class Glm5nextImageProcessorFast(TorchvisionBackend):
            def _preprocess(self, images, resample, **kwargs):
                return self.resize(images, size=(28, 28), resample=resample)

        original = Glm5nextImageProcessorFast._preprocess
        processor = Glm5nextImageProcessorFast()
        self.assertIs(mm.after_load_processor(processor), processor)
        self.assertIs(Glm5nextImageProcessorFast._preprocess, original)
        self.assertIs(Glm5nextImageProcessorFast.resize, TorchvisionBackend.resize)

    def test_spawn_target_is_pickleable_and_loads_hooks_before_worker(self):
        worker_module = ModuleType("encoder_worker_test")
        plugins = ModuleType("sglang.srt.plugins")
        calls = []

        def launch_encoder(rank):
            calls.append(rank)

        launch_encoder.__module__ = worker_module.__name__
        worker_module.launch_encoder = launch_encoder
        plugins.load_plugins = lambda: calls.append("load_plugins")
        with patch.dict(
            sys.modules,
            {worker_module.__name__: worker_module, plugins.__name__: plugins},
        ):
            mm._before_launch_encoder_workers(worker_module.__name__, "launch_encoder")
            target = worker_module.launch_encoder
            mm._before_launch_encoder_workers(worker_module.__name__, "launch_encoder")
            self.assertIs(worker_module.launch_encoder, target)
            serialized = pickle.dumps(target)
            worker_module.launch_encoder = launch_encoder
            pickle.loads(serialized)(1)
        self.assertEqual(calls, ["load_plugins", 1])


if __name__ == "__main__":
    unittest.main()
