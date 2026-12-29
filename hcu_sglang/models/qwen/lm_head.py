import torch
import torch.nn.functional as F

from hcu_sglang.utils.detection import get_gcn_arch


def _supported_weight(head, shape):
    tp_size = getattr(head, "tp_size", 1)
    if tp_size == 1:
        return shape == (248320, 2048)
    return (
        tp_size == 4
        and shape == (62080, 2048)
        and getattr(head, "org_vocab_size", None) == 248320
        and getattr(head, "num_embeddings_padded", None) == 248320
        and getattr(head, "num_embeddings_per_partition", None) == shape[0]
    )


def around_compute_lm_head(original, self, hidden_states, lm_head, embedding_bias=None, **kwargs):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    x = hidden_states
    if (
        # SGLang 1.0.0 hosts call this with ``out=``: a logits buffer owned by the
        # caller and sized to the real rows, which a padded GEMM cannot write into.
        not kwargs
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.ndim == 2
        and x.shape[0] in (1, 2)
        and x.shape[1] == 2048
        and x.dtype == torch.bfloat16
        and embedding_bias is None
        and not self.use_fp32_lm_head
        and self.rl_on_policy_target is None
        and not hasattr(lm_head, "apply_lora")
        and not should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))
    ):
        weight = getattr(lm_head, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and _supported_weight(lm_head, weight.shape)
            and weight.dtype == x.dtype
            and weight.device == x.device
            and weight.is_contiguous()
            and get_gcn_arch(x.device.index).split(":", 1)[0] == "gfx938"
        ):
            rows = x.shape[0]
            padded = F.pad(x, (0, 0, 0, 4 - rows))
            return original(self, padded, lm_head, embedding_bias)[:rows]
    return original(self, x, lm_head, embedding_bias, **kwargs)
