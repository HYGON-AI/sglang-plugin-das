import importlib
import logging
import os
from functools import lru_cache

import torch

from hcu_sglang.utils.detection import get_gcn_arch


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_decode():
    try:
        module = importlib.import_module("boltops.mqa_logits")
    except ModuleNotFoundError as error:
        if error.name not in ("boltops", "boltops.mqa_logits"):
            raise
        module = None
    decode = getattr(module, "tilelang_qsa_mqa_decode", None)
    if decode is None:
        logger.warning("BoltOPs QSA decode is unavailable, using the existing scorer")
    return decode


@lru_cache(maxsize=16)
def _gcn_arch(device_index):
    return get_gcn_arch(device_index).split(":", 1)[0]


@lru_cache(maxsize=2)
def _log_active(arch):
    logger.info("QSA MQA BoltOPs %s decode active", arch)


def _qwen4_35b_model():
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.runtime_context import get_server_args

    try:
        server_args = get_server_args()
    except ValueError:
        return False
    config = model_config_of(server_args)
    text = config.hf_text_config
    return (
        getattr(config.hf_config, "model_type", None) == "qwen4_exp"
        and getattr(text, "hidden_size", None) == 2048
        and getattr(text, "num_hidden_layers", None) == 40
        and getattr(text, "num_experts", None) == 256
        and getattr(text, "num_experts_per_tok", None) == 8
        and getattr(text, "moe_intermediate_size", None) == 512
    )


def _get_decode(q, k_cache, page_table, context_lens, max_model_len):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.environ import envs

    disabled_ops = os.getenv("HCU_DISABLE_OPS", "").lower().replace(",", " ").replace(";", " ")
    if (
        envs.SGLANG_HCU_QSA_BOLTOPS_DECODE.get()
        and "qsa_mqa" not in disabled_ops.split()
        and not is_batch_invariant_mode_enabled()
        and q.is_cuda
        and q.dtype == k_cache.dtype == torch.bfloat16
        and q.ndim == 3 and q.shape[1:] == (4, 128) and q.shape[0] > 0
        and k_cache.ndim == 4 and k_cache.shape[1:] == (16, 1, 128)
        and k_cache.shape[0] > 0
        and page_table.dtype == context_lens.dtype == torch.int32
        and page_table.ndim == 2 and page_table.shape[0] == q.shape[0]
        and context_lens.shape == (q.shape[0],)
        and 0 < max_model_len == page_table.shape[1] * 16
        and q.device == k_cache.device == page_table.device == context_lens.device
        and all(t.is_contiguous() for t in (q, k_cache, page_table, context_lens))
    ):
        arch = _gcn_arch(q.device.index)
        if arch == "gfx938" or (
            arch == "gfx936"
            and envs.SGLANG_HCU_QSA_GFX936_PREFER_BOLTOPS.get()
            and not envs.SGLANG_HCU_QSA_DETERMINISTIC.get()
            and _qwen4_35b_model()
        ):
            return _load_decode()
    return None


def prefer_gfx936_decode(q, k_cache, page_table, context_lens, max_model_len):
    return (
        q.is_cuda and _gcn_arch(q.device.index) == "gfx936"
        and _get_decode(q, k_cache, page_table, context_lens, max_model_len) is not None
    )


def around_mqa_decode(
    original, q, k_cache, page_table, context_lens, max_model_len,
    score_scale=None, *, min_scored_len=0,
):
    decode = _get_decode(q, k_cache, page_table, context_lens, max_model_len)
    if decode is not None:
        with torch.cuda.device(q.device):
            scores = decode(q, k_cache, page_table, context_lens, max_model_len, score_scale)
        _log_active(_gcn_arch(q.device.index))
        return scores

    return original(
        q, k_cache, page_table, context_lens, max_model_len,
        score_scale, min_scored_len=min_scored_len,
    )
