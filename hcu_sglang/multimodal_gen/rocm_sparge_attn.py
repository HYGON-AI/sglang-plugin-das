# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_attn import (
    SpargeAttentionBackend,
    SpargeAttentionImpl,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args


class RocmSpargeAttentionBackend(SpargeAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return RocmSpargeAttentionImpl


class RocmSpargeAttentionImpl(SpargeAttentionImpl):
    def __init__(self, *args, packed_trailing_padding=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.packed_trailing_padding = packed_trailing_padding
        config = get_global_server_args().attention_backend_config or {}
        precision = config.get("precision", "int8")
        if precision not in ("int8", "int8_bf16", "int4", "int8_fp8"):
            raise ValueError(f"Unsupported HCU SpargeAttention precision: {precision!r}")
        if precision != "int8" and self.head_size != 128:
            raise ValueError(f"SpargeAttention {precision} requires head size 128")
        kernel = self._attention_op

        def attention_op(query, key, value, **options):
            return kernel(
                query, key, value, precision=precision, output_dtype=query.dtype, **options
            )

        self._attention_op = attention_op

    def forward_varlen(
        self, query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
    ):
        if (
            query.ndim != 3
            or query.shape != key.shape
            or query.shape != value.shape
            or query.shape[-1] != self.head_size
        ):
            raise ValueError("Expected matching packed [tokens, heads, head_dim] Q/K/V")
        if query.dtype not in (torch.float16, torch.bfloat16) or not (
            query.dtype == key.dtype == value.dtype
        ):
            raise ValueError("Expected matching FP16 or BF16 Q/K/V")
        if query.shape[0] == 0:
            return torch.empty_like(query)
        used = None
        if self.packed_trailing_padding and cu_seqlens.numel() == 3:
            bounds = (
                cu_seqlens_host if cu_seqlens_host is not None else cu_seqlens.tolist()
            )
            used = trailing_padding_used_len(query.shape[0], max_seqlen, bounds)
        if used == 0:
            return torch.zeros_like(query)
        if used is not None:
            cu_seqlens = cu_seqlens[:2]
        cu = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
        result = self._attention_op(
            query[:used].contiguous(),
            key[:used].contiguous(),
            value[:used].contiguous(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            is_causal=self.causal,
            scale=self.softmax_scale,
            tensor_layout="NHD",
            topk=self.topk,
        )
        if used is None:
            return result
        output = torch.zeros_like(query)
        output[:used] = result
        return output
