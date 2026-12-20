from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang import config, multimodal_gen
from hcu_sglang.multimodal_gen import ltx_vae as vae
from hcu_sglang.multimodal_gen.vae_tile_parallel import parallel_decode_tiles

try:
    import torch
    import torch.distributed as dist
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = dist = None


def model_fixture():
    return SimpleNamespace(
        config=SimpleNamespace(arch_config=SimpleNamespace(video_decoder_variant="ltx_2_3")),
        use_tiling=True, use_slicing=False, spatial_compression_ratio=32,
        tile_sample_min_width=512, tile_sample_min_height=512,
        tile_sample_stride_width=448, tile_sample_stride_height=448,
    )


class TileConfigTests(unittest.TestCase):
    def test_disabled_does_not_register_or_require_sglang(self):
        registry = Mock()
        with patch.dict(os.environ, {config.LTX_VAE_TILE_SIZE_ENV: "unused"}, clear=True):
            vae.register_hooks(registry)
        registry.register.assert_not_called()

    def test_enabled_only_registers_decode_targets(self):
        registry = Mock()
        api = SimpleNamespace(HookRegistry=Mock(), HookType=SimpleNamespace(AROUND=object()))
        def load(name):
            return vae if name == vae.__name__ else Mock()

        with patch.object(multimodal_gen, "import_module", side_effect=load), \
                patch.dict(os.environ, {config.LTX_VAE_TILE_PARALLEL_ENV: "1"}, clear=True), \
                patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": api}):
            self.assertEqual(config.ltx_vae_tiles(), (384, 320))
            multimodal_gen._register(registry)
        calls = [call.args for call in registry.register.call_args_list]
        self.assertEqual(calls, [
            (vae._VAE + "decode", vae.around_decode, api.HookType.AROUND),
            (vae._VAE + "tiled_decode", vae.around_tiled_decode, api.HookType.AROUND),
        ])
        contract = Path(__file__).parent / "contracts/hcu_source_alignment_targets.json"
        self.assertTrue({c[0] for c in calls} <= set(json.loads(contract.read_text())["expected_hook_targets"]))
        api.HookRegistry.register.assert_not_called()

    def test_bad_config_fails_before_worker_registration(self):
        for key, value in [(config.LTX_VAE_TILE_PARALLEL_ENV, "maybe"),
                           (config.LTX_VAE_TILE_SIZE_ENV, "0"),
                           (config.LTX_VAE_TILE_SIZE_ENV, "383"),
                           (config.LTX_VAE_TILE_STRIDE_ENV, "384"),
                           (config.LTX_VAE_TILE_STRIDE_ENV, "400"),
                           (config.LTX_VAE_TILE_STRIDE_ENV, "-1")]:
            env = {config.LTX_VAE_TILE_PARALLEL_ENV: "1", key: value}
            with self.subTest(key=key, value=value), patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError):
                    vae.register_hooks(Mock())


def _distributed_check(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        group = SimpleNamespace(
            rank_in_group=rank, world_size=2, ranks=[0, 1],
            cpu_group=dist.group.WORLD, device_group=dist.group.WORLD,
        )
        with torch.inference_mode():
            _check_tiles(group)
            _check_rectangular_tiles(group)
    finally:
        dist.destroy_process_group()


def _check_rectangular_tiles(group):
    rank = group.rank_in_group
    x = torch.arange(7 * 13).view(1, 1, 7, 13)
    calls = []

    def decode_tile(chunk):
        calls.append(chunk[0, 0, 0, 0].item())
        return chunk.transpose(-1, -2)

    def merge_tiles(rows):
        assert rank == 0
        return torch.cat([
            torch.cat([t.transpose(-1, -2)[..., :3, :5] for t in row], dim=-1)
            for row in rows
        ], dim=-2)

    result, count, total = parallel_decode_tiles(
        x, group, tile_size=(4, 7), stride=(3, 5),
        decode_tile=decode_tile, merge_tiles=merge_tiles,
    )
    assert calls == [0, 5, 10, 39, 44, 49, 78, 83, 88][rank::2]
    assert (count, total) == (len(calls), 9)
    assert torch.equal(result, x)


def _check_tiles(group):
    rank = group.rank_in_group
    model = model_fixture()
    model.spatial_compression_ratio = 1
    model.tile_sample_min_width = model.tile_sample_min_height = 12
    model.tile_sample_stride_width = model.tile_sample_stride_height = 10
    active = False
    calls = []

    @contextmanager
    def local_only():
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    def decoder(x, temb, causal):
        assert active and causal and temb == 3
        calls.append(x[0, 0, 0, 0, 0].item())
        return x + temb + x[..., :1, :1]

    def merge(rows, h, w, sh, sw):
        assert rank == 0 and (h, w, sh, sw) == (2, 2, 10, 10)
        return torch.cat([torch.cat([t[..., :sh, :sw] for t in row], dim=-1)
                          for row in rows], dim=-2)

    model.decoder = decoder
    model._merge_spatial_tiles = merge

    def run(x):
        return vae._parallel_decode(model, x, 3, True, group, local_only)

    for height, width in ((34, 60), (23, 25)):
        x = torch.arange(2 * height * width).reshape(1, 1, 2, height, width).float()
        reference = torch.empty_like(x)
        origins = []
        for i in range(0, height, 10):
            for j in range(0, width, 10):
                origins.append(i * width + j)
                local = x[..., i:i + 10, j:j + 10]
                reference[..., i:i + 10, j:j + 10] = local + 3 + local[..., :1, :1]
        calls.clear()
        result = run(x)
        assert calls == origins[rank::2] and not active
        assert torch.equal(result, reference)

    with unittest.TestCase().assertRaisesRegex(RuntimeError, "geometry"):
        run(x[..., :width - rank])
    if rank == 1:
        model.decoder = Mock(side_effect=ValueError("decoder failed"))
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "rank 1"):
        run(x)
    assert not active
    model.decoder = decoder
    model._merge_spatial_tiles = Mock(side_effect=ValueError("blend failed"))
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "blend failed"):
        run(x)


@unittest.skipIf(torch is None, "requires Torch")
class TileDecodeTests(unittest.TestCase):
    def setUp(self):
        self.model = model_fixture()
        self.x = torch.zeros(2, 1, 2, 34, 60)
        env = patch.dict(os.environ, {config.LTX_VAE_TILE_PARALLEL_ENV: "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_fallback_preserves_original_receiver_and_arguments(self):
        original = Mock()
        for change in ({}, {"use_tiling": False}, {"config": None}):
            model = model_fixture()
            vars(model).update(change)
            self.assertIs(vae.around_decode(original, model, self.x, causal=True), original.return_value)
            original.assert_called_with(model, self.x, causal=True)
        vae.around_tiled_decode(original, self.model, self.x, None, False, False)
        original.assert_called_with(self.model, self.x, None, causal=False, return_dict=False)

    def test_other_decoder_variants_skip_parallelism(self):
        self.model.config.arch_config.video_decoder_variant = "ltx_2"
        original = Mock()
        with patch.object(vae, "_decode_group", side_effect=AssertionError):
            vae.around_decode(original, self.model, self.x)
        original.assert_called_once_with(self.model, self.x)

    def test_small_input_and_batched_temb_bypass_parallelism(self):
        original = Mock()
        with patch.object(vae, "_decode_group", side_effect=AssertionError):
            small = self.x[..., :12, :12]
            vae.around_decode(original, self.model, small)
            original.assert_called_with(self.model, small)
            vae.around_decode(original, self.model, self.x, temb=3)
            original.assert_called_with(self.model, self.x, temb=3)

    def test_two_rank_decode_must_match_tp_group(self):
        state = Mock()
        group = SimpleNamespace(rank_in_group=0, world_size=2, ranks=[2, 3])
        state.get_decode_parallel_group_coordinator.return_value = group
        state.get_tp_group.return_value = SimpleNamespace(ranks=[2, 3])
        layers = Mock()
        layers.spatial_parallel_decode_disabled.return_value = False
        modules = {
            "sglang.multimodal_gen.runtime.distributed": SimpleNamespace(parallel_state=state),
            "sglang.multimodal_gen.runtime.layers.parallel_conv": layers,
        }
        z = SimpleNamespace(is_cuda=True)
        with torch.inference_mode(), patch.dict(sys.modules, modules), \
                patch.object(torch.compiler, "is_compiling", return_value=False, create=True), \
                patch.object(torch.version, "hip", "test"), patch.object(dist, "is_initialized", return_value=True), \
                patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capture:
            self.assertIs(vae._decode_group(z), group)
            group.ranks = [0, 1]
            self.assertIsNone(vae._decode_group(z))
            group.ranks = [2, 3]
            group.world_size = 1
            self.assertIsNone(vae._decode_group(z))
            group.world_size = 2
            layers.spatial_parallel_decode_disabled.return_value = True
            self.assertIsNone(vae._decode_group(z))
            layers.spatial_parallel_decode_disabled.return_value = False
            capture.return_value = True
            self.assertIsNone(vae._decode_group(z))

    def test_scoped_tiled_decode_keeps_tuple_and_dict_contracts(self):
        decoded = torch.ones(1)
        group = object()
        self.model._hcu_ltx_tile_group = group
        modules = {
            "sglang.multimodal_gen.runtime.layers.parallel_conv": SimpleNamespace(
                disable_spatial_parallel_decode=Mock()
            ),
            "diffusers.models.autoencoders.vae": SimpleNamespace(DecoderOutput=SimpleNamespace),
        }
        with patch.dict(sys.modules, modules), patch.object(vae, "_parallel_decode", return_value=decoded) as run:
            original = Mock()
            self.assertIs(vae.around_tiled_decode(original, self.model, self.x, None).sample, decoded)
            self.assertIs(vae.around_tiled_decode(original, self.model, self.x, 3, True, False)[0], decoded)
            self.assertEqual(run.call_args.args[2:5], (3, True, group))
            original.assert_not_called()

    def test_request_settings_do_not_escape_after_failure(self):
        def decode(model, z, on_frames):
            self.assertIsNot(model, self.model)
            self.assertIs(model.config, self.model.config)
            self.assertTrue(model.use_slicing)
            self.assertEqual((model.tile_sample_min_height, model.tile_sample_stride_width), (512, 416))
            self.assertIs(on_frames, callback)
            raise ValueError("decode failed")

        callback = Mock()
        env = {config.LTX_VAE_TILE_SIZE_ENV: "512", config.LTX_VAE_TILE_STRIDE_ENV: "416"}
        with patch.dict(os.environ, env), patch.object(vae, "_decode_group", return_value=object()):
            with self.assertRaisesRegex(ValueError, "decode failed"):
                vae.around_decode(decode, self.model, self.x, on_frames=callback)
        self.assertEqual(self.model, model_fixture())

    @unittest.skipUnless(dist is not None and dist.is_gloo_available(), "requires Gloo")
    def test_two_ranks_match_serial_and_propagate_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(_distributed_check, args=(url,), nprocs=2)
