# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

from hcu_sglang.multimodal_gen.attention import triton_aiter_varlen


class HcuAiterBackend(AttentionBackend):
    @staticmethod
    def get_enum():
        return AttentionBackendEnum.AITER

    @staticmethod
    def get_impl_cls():
        return HcuAiterImpl

    @staticmethod
    def get_metadata_cls():
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        raise NotImplementedError("AITER does not use a metadata builder")


class HcuAiterImpl(AttentionImpl):
    def __init__(
        self, num_heads, head_size, softmax_scale, causal=False, num_kv_heads=None,
        prefix="", dropout_p=0.0, **kwargs,
    ):
        if num_kv_heads is not None and num_heads % num_kv_heads:
            raise ValueError("AITER requires a whole number of query heads per KV head")
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout_p = dropout_p

    def forward(self, query, key, value, attn_metadata):
        from aiter.ops.triton.mha import flash_attn_func

        output = flash_attn_func(
            query, key, value, dropout_p=self.dropout_p,
            softmax_scale=self.softmax_scale, causal=self.causal,
        )
        return output[0] if isinstance(output, tuple) else output

    forward_varlen = triton_aiter_varlen
