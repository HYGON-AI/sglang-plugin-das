# SPDX-License-Identifier: Apache-2.0

import inspect
import logging
import os

import torch
from torch import nn

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

logger = logging.getLogger(__name__)


class _DecoderLinear(nn.Module):
    def __init__(self, linear, lib, group_m, report):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_m = group_m
        self.report = report
        self.gemm = lib.hip_w16a16_gemm
        weight = linear.weight.detach()
        packed = lib.pack_w16a16_n32(weight.cpu().contiguous())
        self.packed_weight = nn.Parameter(packed.to(weight.device), requires_grad=False)
        self.bias = nn.Parameter(linear.bias.detach().float().contiguous(), requires_grad=False)
        self.train(linear.training)

    @property
    def weight(self):
        return self._unpack()

    def _unpack(self):
        n, k = self.out_features, self.in_features
        words = self.packed_weight.view(k // 32, n // 32, 2, 4, 4, 4, 2, 2)
        raw = words.permute(1, 5, 4, 6, 0, 3, 2, 7).contiguous()
        return raw.view(torch.float16).view(n, k)

    def forward(self, x):
        eligible = (
            x.is_cuda and x.shape[-1] == self.in_features
            and x.numel() == 1797 * self.in_features
            and (x.dtype == torch.float16 or (
                x.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.float16
            ))
        )
        if not eligible:
            return nn.functional.linear(x, self._unpack(), self.bias.half())
        inputs = x.to(torch.float16).reshape(-1, self.in_features).contiguous()
        y = self.gemm(inputs, self.packed_weight, bias=self.bias, bias_group_m=self.group_m)
        if self.report:
            logger.info("H3 VAE Humming hit M=1797 N=%d K=2048 group_m=%d", self.out_features, self.group_m)
            self.report = False
        return y.view(*x.shape[:-1], self.out_features)


def _install(decoder, lib):
    targets = []
    for i, block in enumerate(decoder.transformer_blocks):
        for parent, name, n, group_m in ((block.attn, "to_qkv", 6144, 8), (block.ff, "w1", 16384, 15)):
            linear = getattr(parent, name)
            if not (
                type(linear) is nn.Linear and linear.bias is not None
                and linear.weight.dtype == linear.bias.dtype == torch.float16
                and linear.weight.shape == (n, 2048) and linear.bias.shape == (n,)
                and not linear.weight.is_meta
            ):
                return 0
            targets.append((parent, name, linear, group_m, i == 0))
    for parent, name, linear, group_m, report in targets:
        setattr(parent, name, _DecoderLinear(linear, lib, group_m, report))
    return len(targets)


def after_vae_load(vae, loader, component_model_path, server_args, component_name, cpu_offload_flag=False):
    if component_name != "video_vae" or os.getenv("SGLANG_MINIMAX_H3_VAE_HUMMING") != "1":
        return vae
    if not is_hcu() or get_gcn_arch().partition(":")[0] != "gfx936":
        return vae
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE

    if type(vae) is not MiniMaxH3VideoVAE:
        return vae
    try:
        from humming.ops import hip_w16a16 as lib
    except ImportError:
        logger.warning("H3 VAE: Humming unavailable, retaining native linear")
        return vae
    if "bias_group_m" not in inspect.signature(lib.hip_w16a16_gemm).parameters:
        logger.warning("H3 VAE: Humming lacks bias support, retaining native linear")
        return vae
    count = _install(vae.decoder, lib)
    logger.info("H3 VAE Humming packed %d decoder linears", count)
    return vae
