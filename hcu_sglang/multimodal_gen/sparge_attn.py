from __future__ import annotations

import torch
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_attn import (
    SpargeAttentionBackend,
    SpargeAttentionImpl,
)


def _sparge_attention(query, key, value, **kwargs):
    return spas_sage2_attn_meansim_topk_cuda(
        query, key, value, output_dtype=query.dtype, **kwargs
    )


class HcuSpargeAttentionBackend(SpargeAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[HcuSpargeAttentionImpl]:
        return HcuSpargeAttentionImpl


class HcuSpargeAttentionImpl(SpargeAttentionImpl):
    def __init__(self, *args, packed_trailing_padding=False, **kwargs):
        super().__init__(*args, **kwargs)
        if kwargs.get("dropout_p", 0.0):
            raise ValueError("SpargeAttention requires zero dropout.")
        self.packed_trailing_padding = packed_trailing_padding
        self._attention_op = _sparge_attention

    def forward_varlen(
        self, query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
    ):
        if query.shape[0] == 0:
            return torch.empty_like(query)
        if self.packed_trailing_padding:
            bounds = (
                cu_seqlens_host
                if cu_seqlens_host is not None
                else tuple(cu_seqlens.tolist())
            )
            used = trailing_padding_used_len(query.shape[0], max_seqlen, bounds)
            if used is not None:
                output = torch.zeros_like(query)
                if used:
                    output[:used] = self.forward(
                        query[None, :used],
                        key[None, :used],
                        value[None, :used],
                        None,
                    )[0]
                return output
        cu = (
            torch.tensor(cu_seqlens_host, dtype=torch.int32, device="cpu")
            if cu_seqlens_host is not None
            else cu_seqlens.to(dtype=torch.int32).contiguous()
        )
        return self._attention_op(
            query,
            key,
            value,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            is_causal=self.causal,
            scale=self.softmax_scale,
            topk=self.topk,
        )
