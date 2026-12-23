# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from hcu_sglang.utils.detection import get_gcn_arch

_QKVZ = 12288
_BA = 64
_ROWS = _QKVZ + _BA
_PADDING = -_ROWS % 512


def finalize(original, layer):
    result = original(layer)
    weight = layer._fused_in_proj_weight
    if (
        weight is None
        or weight.shape != (_ROWS, 2048)
        or weight.dtype != torch.bfloat16
        or layer._fused_in_proj_scale is not None
        or layer._fused_in_proj_qkvz_width != _QKVZ
        or layer.attn_tp_size != 1
        or layer.config.model_type != "qwen4_exp_text"
        or not weight.is_cuda
        or get_gcn_arch(weight.device.index).split(":", 1)[0] != "gfx938"
    ):
        return result

    padded = torch.nn.functional.pad(weight, (0, 0, 0, _PADDING))
    layer.in_proj_qkvz.weight.data = padded[:_QKVZ]
    layer.in_proj_ba.weight.data = padded[_QKVZ:_ROWS]
    layer._fused_in_proj_weight = padded
    layer._hcu_gdn_aligned = True
    return result


def project(original, layer, hidden_states):
    qkvz, ba = original(layer, hidden_states)
    if getattr(layer, "_hcu_gdn_aligned", False) and ba.shape[-1] == _BA + _PADDING:
        ba = ba[..., :_BA]
    return qkvz, ba
