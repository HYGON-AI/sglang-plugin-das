# SPDX-License-Identifier: Apache-2.0
import ctypes
from functools import lru_cache, partial
import logging
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import torch
from torch import nn

from hcu_sglang.config import minimax_h3_vae_norm_fusion_enabled
from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _library(arch="gfx936"):
    import fcntl

    compiler = shutil.which("hipcc")
    if compiler is None:
        return None
    source = Path(__file__).with_name("csrc") / "minimax_h3_vae_norm.hip"
    flags = ("-std=c++17", "-O3", "-fPIC", "-shared", f"--offload-arch={arch}")
    identity = source.read_bytes() + repr((str(Path(compiler).resolve()), torch.version.hip, flags)).encode()
    cache = Path.home() / ".cache/hcu_sglang/minimax_h3_vae_norm" / hashlib.sha256(identity).hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / "minimax_h3_vae_norm.so"
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not binary.is_file():
            temporary = cache / ("minimax_h3_vae_norm." + str(os.getpid()) + ".so")
            command = [compiler, *flags, str(source), "-o", str(temporary)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            (cache / "build.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError("H3 VAE norm HIP build failed: " + result.stderr[-2000:])
            os.replace(temporary, binary)
    lib = ctypes.CDLL(str(binary))
    for fn, count in ((lib.launch_block, 3), (lib.launch_qk, 5)):
        fn.argtypes = [ctypes.c_void_p] * count + [ctypes.c_float, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


def _launch(fn, stream, *tensors):
    status = fn(*(t.data_ptr() for t in tensors), 1e-5, stream)
    if status:
        raise RuntimeError(f"H3 VAE {fn.__name__} failed with HIP error {status}")


def _cast(lib, stream, x, weight):
    y = torch.empty_like(x, dtype=torch.float16)
    _launch(lib.launch_block, stream, x, weight, y)
    return y


def _qk(lib, stream, x, cache, positions):
    q = x.new_empty((1, 1797, 32, 64))
    k = torch.empty_like(q)
    _launch(lib.launch_qk, stream, x, cache, positions, q, k)
    return q, k, x.view(1, 1797, 32, 192)[..., 128:]


def _plain(module):
    return not (module._forward_hooks or module._forward_pre_hooks or 'forward' in vars(module))


def _tensor(t, device, shape, dtype):
    return (isinstance(t, torch.Tensor) and t.shape == shape and t.dtype == dtype
            and t.device == device and t.is_contiguous() and t.data_ptr() % 16 == 0)


def _eligible(block, x, rope):
    if (not x.is_cuda or torch.is_grad_enabled() or block.training or torch.compiler.is_compiling()
            or not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') != torch.half
            or x.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing()
            or not _tensor(x, x.device, (1, 1797, 2048), torch.float32)
            or not isinstance(rope, (list, tuple)) or len(rope) != 4
            or not _tensor(rope[2], x.device, (1797, 48), torch.half)
            or not _tensor(rope[3], x.device, (1797,), torch.long)):
        return False
    from sglang.multimodal_gen import envs
    from .minimax_h3_vae_humming import _DecoderLinear

    a = block.attn
    if (not envs.MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM
            or not block.use_scale or (a.heads, a.dim_head) != (32, 64)
            or not _plain(a) or not _plain(block.ff)):
        return False
    for linear, n in ((a.to_qkv, 6144), (block.ff.w1, 16384)):
        if (type(linear) not in (nn.Linear, _DecoderLinear) or not _plain(linear)
                or (linear.in_features, linear.out_features) != (2048, n)):
            return False
    for norm, d in ((block.norm1, 2048), (block.norm2, 2048), (a.norm_q, 64), (a.norm_k, 64)):
        if (type(norm) is not nn.RMSNorm or not _plain(norm) or norm.eps != 1e-5
                or norm.normalized_shape != (d,)):
            return False
        if d == 64:
            if norm.weight is not None:
                return False
        elif not _tensor(norm.weight, x.device, (d,), torch.float32):
            return False
    return True


def _forward(block, original, lib, hidden_states, rotary_pos_emb=None, *, fused_norm=False,
             pending=None, pending_scale=None):
    if fused_norm or not _eligible(block, hidden_states, rotary_pos_emb):
        return original(hidden_states, rotary_pos_emb, fused_norm=fused_norm,
                        pending=pending, pending_scale=pending_scale)
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import base_module

    stream = torch.cuda.current_stream().cuda_stream
    a = block.attn
    x = _cast(lib, stream, hidden_states, block.norm1.weight)
    qkv = a.to_qkv(x)
    if not _tensor(qkv, x.device, (1, 1797, 6144), torch.half):
        return original(hidden_states, rotary_pos_emb)
    q, k, v = _qk(lib, stream, qkv, *rotary_pos_emb[2:])
    if a.attn is None:
        from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.attention import _sdpa_attention
        attended = _sdpa_attention(q, k, v)
    else:
        attended = a.attn(q, k, v)
    out = a.to_out(attended.reshape_as(x))
    residual = base_module._scaled_residual_add(hidden_states, out, block.scale1)
    if _tensor(residual, x.device, x.shape, torch.float32):
        normed = _cast(lib, stream, residual, block.norm2.weight)
        if not getattr(block, "_hcu_norm_reported", False):
            logger.info("H3 VAE norm hit QK+RoPE and Block RMSNorm+Cast x2 device=%s", x.device)
            block._hcu_norm_reported = True
    else:
        normed = block.norm2(base_module._vit_norm_input(block.norm2, residual)).to(residual.dtype)
    return base_module._scaled_residual_add(residual, block.ff(normed), block.scale2)


def after_vae_load(vae, loader, component_model_path, server_args, component_name, cpu_offload_flag=False):
    if (component_name != 'video_vae' or not minimax_h3_vae_norm_fusion_enabled()
            or not is_hcu() or get_gcn_arch().partition(':')[0] != 'gfx936'):
        return vae
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import TransformerBlock

    if type(vae) is not MiniMaxH3VideoVAE:
        return vae
    lib = _library()
    if lib is None:
        logger.warning('H3 VAE norm fusion unavailable without hipcc')
        return vae
    for block in vae.decoder.transformer_blocks:
        if type(block) is TransformerBlock and 'forward' not in vars(block):
            block.forward = partial(_forward, block, block.forward, lib)
    return vae
