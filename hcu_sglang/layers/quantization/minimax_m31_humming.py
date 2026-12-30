# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from functools import cache

_LOG = logging.getLogger(__name__)
_SELECTOR = "HCU_PLUGIN_MINIMAX_M31_HUMMING"


def _selected():
    choice = os.getenv(_SELECTOR, "off")
    if choice not in ("off", "w8a8"):
        raise ValueError(f"{_SELECTOR} expects off or w8a8")
    if choice == "off" or os.getenv("HCU_PLUGIN_MINIMAX_M31_DEEPEP", "0") != "1":
        return False
    from hcu_adapter.kernels import humming_gemm_dtk

    return humming_gemm_dtk.enabled()


@cache
def _announce(n, k):
    _LOG.info("MiniMax M3.1 Humming W8A8 N=%d K=%d packed for HIP N32", n, k)


def _replace_pair(layer, name, packed):
    from torch.nn import Parameter

    weight, scale = packed
    setattr(layer, name, Parameter(weight, requires_grad=False))
    setattr(layer, name + "_scale", Parameter(scale, requires_grad=False))


def prepare_linear(layer):
    n, k = layer.weight.shape
    if not _selected() or n % 8 or k % 64:
        return False
    from hcu_adapter.kernels.humming_gemm_dtk import pack_w8a8

    _replace_pair(layer, "weight", pack_w8a8(layer.weight.data, layer.weight_scale.data))
    layer._minimax_humming_w8a8 = True
    _announce(n, k)
    return True


def prepare_experts(layer):
    native = getattr(layer, "_minimax_humming_native", None)
    if native is None:
        return False
    native.prepare(layer, _replace_pair)
    return True
