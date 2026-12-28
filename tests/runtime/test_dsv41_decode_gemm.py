import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from hcu_sglang.layers.quantization import (
    dsv41_decode_gemm as dispatch,
    dsv41_gemm_specializations as tuned,
    dsv41_gemm_kernels as kernels,
    dsv41_int8_service as service,
    quant_ops,
)
from hcu_sglang.models.deepseek.current_v4.hcu_backend import bf16_fp32


class DecodeGemmTests(unittest.TestCase):
    def setUp(self):
        dispatch._warmed.clear()
        dispatch._supported.cache_clear()
        self.addCleanup(dispatch._warmed.clear)
        self.addCleanup(dispatch._supported.cache_clear)

    def test_named_gemm_modes(self):
        switch = dispatch.envs.SGLANG_HCU_DSV41_DECODE_GEMM
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_HCU_DSV41_DECODE_GEMM", None)
            self.assertEqual(switch.get(), "blas")
        for mode, expected in (
            ("blas", "blas"),
            ("hybrid", "hybrid"),
            ("0", "blas"),
            ("1", "hybrid"),
            ("blas+triton", "hybrid"),
            ("blas+手写", "hybrid"),
        ):
            with self.subTest(mode=mode), switch.override(mode):
                self.assertEqual(switch.get(), expected)
        with self.assertRaises(ValueError):
            switch.parse("triton")

    def test_device_scope_and_switch(self):
        x = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))
        switch = dispatch.envs.SGLANG_HCU_DSV41_DECODE_GEMM
        with switch.override("blas"), patch.object(torch.cuda, "current_device") as device:
            self.assertFalse(dispatch._enabled(x))
            device.assert_not_called()
        for arch, cu, supported in [
            ("gfx938:xnack-", 64, True),
            ("gfx938", 72, True),
            ("gfx938", 60, False),
            ("gfx936", 72, False),
        ]:
            props = SimpleNamespace(gcnArchName=arch, multi_processor_count=cu)
            dispatch._supported.cache_clear()
            with (
                switch.override("hybrid"),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
            ):
                self.assertEqual(dispatch._enabled(x), supported)

    def test_all_launch_shapes(self):
        for table in (dispatch.INT8, dispatch.BF16, dispatch.ROUTER):
            for (m, n, k), config in table.items():
                bm, bn, bk, split = config[:4]
                self.assertTrue(0 < m <= 192 and bm > 0)
                self.assertEqual(k % (bk * split), 0)
                self.assertEqual(n % bn, 0)
        for bs in range(1, 33):
            self.assertIn((bs * 6, 384, 5120), dispatch.ROUTER)
            self.assertIn((bs * 5, 128, 5120), dispatch.ROUTER)

    def test_scaled_mm_warmup_layout_and_bias(self):
        m, n, k = min(dispatch.INT8, key=lambda t: t[1] * t[2])
        x = torch.empty(m, k, dtype=torch.int8)
        w = torch.empty(n, k, dtype=torch.int8)
        xs, ws = torch.ones(m, 1), torch.ones(n, 1)
        out = torch.zeros(m, n, dtype=torch.bfloat16)
        custom = torch.ones_like(out)
        library = Mock(return_value=(None, out))
        with (
            patch.object(dispatch, "_enabled", return_value=True),
            patch.object(kernels, "scaled_mm", return_value=custom) as hand,
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True) as capture,
            patch.object(quant_ops, "quant_ops", SimpleNamespace(hipblaslt_w8a8_gemm=library)),
        ):
            args = x, w, xs, ws, torch.bfloat16
            self.assertIs(quant_ops.blaslt_scaled_mm(*args), out)
            hand.assert_not_called()
            capture.return_value = False
            self.assertIs(quant_ops.blaslt_scaled_mm(*args), custom)
            capture.return_value = True
            self.assertIs(quant_ops.blaslt_scaled_mm(*args), custom)
            self.assertIs(quant_ops.blaslt_scaled_mm(*args, bias=torch.zeros(n)), out)
            self.assertIsNone(dispatch.try_scaled_mm(x, w, xs, ws[:-1]))
            self.assertIsNone(dispatch.try_scaled_mm(x, w, xs, ws.double()))
            self.assertIsNone(dispatch.try_scaled_mm(x[:0], w, xs[:0], ws))
            self.assertEqual(hand.call_count, 2)

    def test_unquantized_fallback_and_shape(self):
        x = torch.empty((3, 40, 5120), dtype=torch.bfloat16)
        layer = SimpleNamespace(weight=torch.empty(32, 5120, dtype=x.dtype))
        original = Mock(return_value=object())
        args = original, object(), layer, x
        self.assertIs(bf16_fp32.around_unquantized_linear(*args), original.return_value)
        with (
            patch.object(dispatch, "_enabled", return_value=True),
            patch.object(kernels, "linear", return_value=torch.empty(120, 32)) as linear,
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            y = bf16_fp32.around_unquantized_linear(*args)
            self.assertEqual(y.shape, (3, 40, 32))
            self.assertIsNone(dispatch.try_linear(x.transpose(0, 1), layer.weight))
            linear.assert_called_once()
        original.assert_called_once()

    def test_service_automatic_selection_is_explicit(self):
        service._service_config.cache_clear()
        self.addCleanup(service._service_config.cache_clear)
        with patch.dict(os.environ, {"SGLANG_DSV41_INT8_SERVICE_ALGO_CONFIG": "auto"}):
            self.assertEqual(service._service_config()["algorithms"], {})
        service._service_config.cache_clear()
        with patch.dict(os.environ, {"SGLANG_DSV41_INT8_SERVICE_ALGO_CONFIG": ""}):
            self.assertIs(service._service_config(), service._DEFAULT_SERVICE_CONFIG)

    def test_bs32_blas_and_fast_paths(self):
        with (
            patch.object(dispatch, "_enabled", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(tuned, "scaled") as custom,
        ):
            for m, n, k in [
                (160, 4608, 5120),
                (160, 5120, 2304),
                (192, 512, 5120),
                *tuned.PANEL,
                *tuned.SPLIT,
            ]:
                x, w = torch.empty(m, k, dtype=torch.int8), torch.empty(n, k, dtype=torch.int8)
                out = dispatch.try_scaled_mm(x, w, torch.ones(m, 1), torch.ones(n, 1))
                if (m, n, k) in tuned.PANEL or (m, n, k) in tuned.SPLIT:
                    self.assertIs(out, custom.return_value)
                else:
                    self.assertIsNone(out)
            self.assertEqual(custom.call_count, 5)

    def test_bs32_weight_lifetime_and_layout(self):
        w = torch.arange(32 * 128).to(torch.int8).view(32, 128)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True) as cap:
            self.assertIsNone(tuned._panel(w, 16, 16))
            cap.return_value = False
            first = tuned._panel(w, 16, 16)
            self.assertTrue(torch.equal(first.view(2, 8, 16, 16).transpose(1, 2).reshape_as(w), w))
            cap.return_value = True
            self.assertIs(first, tuned._panel(w, 16, 16))
            self.assertIsNone(tuned._panel(w, 16, 64))
            w.add_(1)
            self.assertIsNone(tuned._panel(w, 16, 16))
            cap.return_value = False
            self.assertFalse(torch.equal(first, tuned._panel(w, 16, 16)))

    def test_bs32_config(self):
        self.assertNotIn((160, 4608, 5120), dispatch.INT8)
        self.assertNotIn((160, 5120, 2304), dispatch.INT8)
        self.assertNotIn((192, 512, 5120), dispatch.INT8)

    def test_bs32_router_and_blas_fallback(self):
        switch = dispatch.envs.SGLANG_HCU_DSV41_DECODE_GEMM
        with (
            patch.multiple(
                bf16_fp32, _is_hcu=True, _use_aiter=False, _linear_bf16_fp32_algo="cublas"
            ),
            patch.object(dispatch, "_enabled", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(bf16_fp32, "_linear_bf16_fp32_cublas") as blas,
            patch.object(tuned, "router") as hand,
        ):
            for m, n in ((192, 384), (160, 128), (192, 1024)):
                x = torch.empty(m, 5120, dtype=torch.bfloat16)
                w = torch.empty(n, 5120, dtype=x.dtype)
                hand.return_value = torch.empty(m, n)
                with switch.override("blas"):
                    self.assertIs(bf16_fp32.linear_bf16_fp32(x, w), blas.return_value)
                with switch.override("hybrid"):
                    y = bf16_fp32.linear_bf16_fp32(x, w)
                    self.assertEqual(y.data_ptr(), hand.return_value.data_ptr())
            with switch.override("hybrid"):
                self.assertIs(bf16_fp32.linear_bf16_fp32(x, w[:17]), blas.return_value)
            self.assertEqual(hand.call_count, 3)
            self.assertEqual(blas.call_count, 4)

    def test_markov_dispatch_and_fallback(self):
        for m in (20, 32):
            with self.subTest(m=m):
                self._check_markov(m)

    def _check_markov(self, m):
        x = torch.empty((m, 1, 256), dtype=torch.bfloat16)
        w = torch.empty(129280, 256, dtype=torch.int8)
        s = torch.ones(129280, 1)
        packed = w.view(1, 1, -1)
        ops = Mock()
        with (
            patch.object(dispatch, "_enabled", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                service, "_packed_projection_plan", return_value=(packed, None, 256, 101, False)
            ),
            patch.object(
                service, "_quantize_pitched", return_value=(x.to(torch.int8), torch.ones(m, 1, 1))
            ),
            patch.object(service, "_load", return_value=ops),
            patch.object(kernels, "markov") as markov,
        ):
            args = x, w, s, 1, 129280
            self.assertIs(service._project_packed(*args), markov.return_value)
            ops.gemm.assert_not_called()
            service._project_packed(*args, output_dtype=torch.float32)
            ops.gemm.assert_called_once()
            markov.assert_called_once()


if __name__ == "__main__":
    unittest.main()
