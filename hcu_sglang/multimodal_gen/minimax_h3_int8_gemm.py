# SPDX-License-Identifier: Apache-2.0

import inspect
import logging
import os
from functools import lru_cache

import torch

from hcu_sglang.multimodal_gen import minimax_h3_lightop_gemm as legacy
from hcu_sglang.multimodal_gen import minimax_h3_quant_env as envs
from hcu_sglang.utils.detection import get_gcn_arch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _humming():
    try:
        from humming.ops import hip_w8a8
    except ImportError as exc:
        logger.warning("MiniMax-H3: Humming unavailable, using legacy GEMM: %s", exc)
        return None
    try:
        order = inspect.signature(hip_w8a8.hip_w8a8_gemm).parameters.get("input_scale_first")
    except (AttributeError, TypeError, ValueError):
        order = None
    if order is None or order.kind == inspect.Parameter.POSITIONAL_ONLY:
        logger.warning("MiniMax-H3: Humming lacks input_scale_first, using legacy GEMM")
        return None
    logger.info("MiniMax-H3 ordered Humming INT8 GEMM: %s", hip_w8a8.__file__)
    return hip_w8a8


def _eligible_weight(qw):
    if (
        torch.version.hip is None
        or not qw.is_cuda
        or qw.dtype != torch.int8
        or qw.ndim != 2
        or not qw.is_contiguous()
        or get_gcn_arch(qw.device.index).partition(":")[0] != "gfx936"
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    n, k = qw.shape
    if not 0 < k <= 16384 or k % 64 or n <= 0 or n % 64 or n * k > 2**31:
        return False
    lib = _humming()
    return lib is not None and lib.can_pack_w8a8_n32(qw)


def _eligible(qw):
    return not torch.is_grad_enabled() and not torch.compiler.is_compiling() and _eligible_weight(qw)


def is_packed(qw):
    return isinstance(qw, torch.Tensor) and qw.dtype == torch.int32 and qw.ndim == 5


def prepack_layer(layer):
    if (
        envs.int8_gemm_backend() != "humming"
        or not envs.SGLANG_MINIMAX_H3_HUMMING_PREPACK
        or not envs.SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM_WHOLE
        or layer.bias is not None
        or not _eligible_weight(layer.weight)
    ):
        return
    packed = _humming().pack_w8a8_n32(layer.weight)
    layer.weight = torch.nn.Parameter(packed, requires_grad=False)


def packed_gemm(qx, qw, sx, sw):
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or envs.int8_gemm_backend() != "humming"
    ):
        raise RuntimeError("Reload MiniMax-H3 without prepacking for non-Humming or non-eager execution")
    return _run(qx, qw, sx, sw, "mmac_n32")


def int8_gemm_enabled(qw):
    if is_packed(qw):
        return True
    if envs.int8_gemm_backend() == "humming" and _eligible(qw):
        return True
    return legacy.lightop_gemm_enabled(qw)


@lru_cache(maxsize=128)
def _log_path(path, m, n, k):
    logger.info("MiniMax-H3 INT8 GEMM path=%s Mp=%d N=%d K=%d", path, m, n, k)


def try_int8_gemm(qx, qw, sx, sw, bias=None):
    if is_packed(qw):
        if bias is not None:
            raise ValueError("Packed MiniMax-H3 INT8 GEMM does not accept bias")
        return packed_gemm(qx, qw, sx, sw)
    if envs.int8_gemm_backend() == "legacy":
        return legacy.try_lightop_gemm(qx, qw, sx, sw, bias)
    if (
        bias is not None
        or not _eligible(qw)
        or qx.ndim != 2
        or qx.shape[0] == 0
        or qx.shape[1] != qw.shape[1]
        or qx.dtype != torch.int8
        or sx.dtype != torch.float32
        or sw.dtype != torch.float32
        or sx.shape != (qx.shape[0], 1)
        or sw.numel() != qw.shape[0]
        or not all(t.device == qw.device and t.is_contiguous() for t in (qx, sx, sw))
    ):
        return legacy.try_lightop_gemm(qx, qw, sx, sw, bias)
    return _run(qx, qw, sx, sw, "raw")


_GFX936_80CU_SCHEDULES = {
    (4784, 28672, 5376): 35,
    (4784, 21504, 5376): 14,
    (4784, 5376, 14336): 22,
    (4784, 5376, 7168): 22,
    (38272, 28672, 5376): 33,
    (38272, 21504, 5376): 33,
    (38272, 5376, 14336): 22,
    (38272, 5376, 7168): 22,
}


def _schedule_id(device, m, n, k):
    schedule = _GFX936_80CU_SCHEDULES.get((m, n, k))
    if not schedule or os.getenv("HUMMING_TUNE_CONFIG"):
        return 0
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.partition(":")[0] != "gfx936" or props.multi_processor_count != 80:
        return 0
    return schedule


def _run(qx, qw, sx, sw, weight_format):
    schedule = _schedule_id(qx.device, qx.shape[0], sw.numel(), qx.shape[1])
    output = _humming().hip_w8a8_gemm(
        qx, qw, sx.reshape(-1), sw.reshape(-1),
        gemm_type="dense", weight_format=weight_format, weight_dtype=torch.int8,
        output_dtype=torch.bfloat16, input_scale_first=True, schedule_id=schedule,
    )
    if (
        not isinstance(output, torch.Tensor)
        or output.dtype != torch.bfloat16
        or output.device != qx.device
        or output.shape != (qx.shape[0], sw.numel())
        or not output.is_contiguous()
    ):
        raise RuntimeError("Humming returned an invalid MiniMax-H3 INT8 GEMM output")
    _log_path("humming/" + weight_format, qx.shape[0], sw.numel(), qx.shape[1])
    return output
