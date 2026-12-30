from contextvars import ContextVar
from functools import lru_cache

_low_index = ContextVar("qwen38_flash_low_index_ties", default=False)


def after_init(result, indexer, config, *args, **kwargs):
    if (
        getattr(config, "qwen38_flash_low_index_ties", False) is True
        and getattr(config, "model_type", None) == "qwen4_exp_text"
        and getattr(config, "source_model_type", None) is None
        and getattr(config, "num_experts", None) == 512
        and getattr(config, "hidden_size", None) == 2560
        and indexer.compress_ratio == 4
        and indexer.block_topk == 512
        and indexer.index_n_heads == 4
        and indexer.index_kv_heads == 1
        and indexer.index_head_dim == 128
    ):
        indexer._qwen38_low_index = True


def prefer_low_index(indexer):
    return getattr(indexer, "_qwen38_low_index", False) is True


def select(fn, *args, **kwargs):
    token = _low_index.set(True)
    try:
        return fn(*args, **kwargs)
    finally:
        _low_index.reset(token)


@lru_cache(maxsize=1)
def _module():
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

    args = make_cpp_args(512, is_arch_support_pdl(), True)
    return load_jit(
        "qwen38_fast_topk_low_index",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def around_fast_topk(original, score, lengths, topk, row_starts=None):
    if topk != 512 or not _low_index.get() or not score.is_cuda:
        return original(score, lengths, topk, row_starts)
    import torch

    indices = score.new_empty((score.shape[0], topk), dtype=torch.int32)
    if score.shape[0]:
        _module().fast_topk(score, row_starts, indices, lengths)
    return indices


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.__init__",
        after_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.fast_topk.fast_topk",
        around_fast_topk,
        HookType.AROUND,
    )
