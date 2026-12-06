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
def _is_gfx938(device_index):
    return get_gcn_arch(device_index).split(":", 1)[0] == "gfx938"


@lru_cache(maxsize=1)
def _log_active():
    logger.info("QSA MQA BoltOPs gfx938 decode active")


def around_mqa_decode(
    original, q, k_cache, page_table, context_lens, max_model_len,
    score_scale=None, *, min_scored_len=0,
):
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
        and _is_gfx938(q.device.index)
    ):
        decode = _load_decode()
        if decode is not None:
            with torch.cuda.device(q.device):
                scores = decode(q, k_cache, page_table, context_lens, max_model_len, score_scale)
            _log_active()
            return scores

    return original(
        q, k_cache, page_table, context_lens, max_model_len,
        score_scale, min_scored_len=min_scored_len,
    )
