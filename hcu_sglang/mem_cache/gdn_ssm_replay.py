import logging

STRATEGY = "gdn_ssm_replay"
VERIFY_TOKENS = 4
SSM_BYTES_PER_LAYER = 24 * 128 * 128 * 4
CONV_BYTES_PER_LAYER = 5120 * 3 * 2
SCRATCH_BYTES_PER_LAYER = VERIFY_TOKENS * (8 * 128 + 24 * 128 + 24) * 4 + 5120 * 6 * 2
_GIB = 1 << 30
logger = logging.getLogger(__name__)


def selected(server_args):
    return getattr(server_args, "mamba_radix_cache_strategy", None) == STRATEGY


def enabled():
    from sglang.srt.runtime_context import get_context

    try:
        args = get_context().server_args
    except ValueError:
        return False
    return selected(args)


def add_cli_choice(parser):
    action = parser._option_string_actions.get("--mamba-radix-cache-strategy")
    if action is not None and STRATEGY not in action.choices:
        action.choices = [*action.choices, STRATEGY]


def resolve_scheduler(server_args):
    if not selected(server_args):
        return
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

    cfg = resolving_view(server_args)
    assert cfg.speculative_algorithm in ("EAGLE", "EAGLE3", "NEXTN"), (
        f"{STRATEGY} requires EAGLE/NEXTN speculative decoding"
    )
    assert cfg.speculative_num_draft_tokens in (None, VERIFY_TOKENS), (
        f"{STRATEGY} requires --speculative-num-draft-tokens 4"
    )
    assert cfg.speculative_eagle_topk in (None, 1), f"{STRATEGY} requires topk=1"
    if cfg.disable_radix_cache:
        policy = "no_buffer"
    elif cfg.disable_overlap_schedule:
        policy = "extra_buffer"
    else:
        policy = "extra_buffer_lazy"
    declare_resolution(server_args, STRATEGY, mamba_radix_cache_strategy=policy)


def validate_config(cfg):
    assert cfg.speculative_algorithm in ("EAGLE", "EAGLE3", "NEXTN"), (
        f"{STRATEGY} requires EAGLE/NEXTN speculative decoding"
    )
    assert cfg.speculative_num_draft_tokens == VERIFY_TOKENS, (
        f"{STRATEGY} requires --speculative-num-draft-tokens 4"
    )
    assert cfg.speculative_eagle_topk == 1, (
        f"{STRATEGY} requires a linear VERIFY chain (--speculative-eagle-topk 1)"
    )
    assert not cfg.speculative_adaptive, f"{STRATEGY} requires a fixed VERIFY width"
    assert (
        cfg.tp_size == 2 and cfg.pp_size == 1 and cfg.attn_cp_size == 1
        and not cfg.enable_dp_attention
    ), (
        f"{STRATEGY} requires TP2, PP1 and no DP attention"
    )
    assert cfg.page_size == 64, f"{STRATEGY} requires --page-size 64"
    assert (
        not cfg.enable_linear_replayssm and not cfg.enable_linear_replayssm_spec
    ), f"{STRATEGY} owns the VERIFY work area and requires other ReplaySSM flags off"
    assert (
        cfg.disaggregation_mode == "null"
        and not cfg.enable_hierarchical_cache
        and not cfg.enable_int8_mamba_checkpoint
        and not cfg.enable_unified_memory
        and not cfg.enable_mixed_chunk
        and not cfg.enable_mis
    ), f"{STRATEGY} requires local FP32 state pools and unmixed VERIFY batches"
    assert cfg.mamba_ssm_dtype in (None, "float32"), f"{STRATEGY} requires FP32 SSM"
    assert cfg.disable_radix_cache or (
        (cfg.mamba_radix_cache_strategy == "extra_buffer" and cfg.disable_overlap_schedule)
        or (cfg.mamba_radix_cache_strategy == "extra_buffer_lazy" and not cfg.disable_overlap_schedule)
    ), f"{STRATEGY} requires the matching Mamba tracking policy"


def validate_resolution(server_args, previous):
    previous(server_args)
    if not selected(server_args):
        return
    import torch

    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.utils import get_bool_env_var

    cfg = resolving_view(server_args)
    validate_config(cfg)
    hf_config = model_config_of(cfg).hf_config
    assert hf_config.architectures[0] in (
        "Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"
    ), f"{STRATEGY} currently supports Qwen GDN only"
    text = getattr(hf_config, "text_config", hf_config)
    shape = (
        text.linear_num_key_heads, text.linear_num_value_heads,
        text.linear_key_head_dim, text.linear_value_head_dim,
        text.linear_conv_kernel_dim,
    )
    assert shape == (16, 48, 128, 128, 4), f"{STRATEGY} has unsupported GDN layout: {shape}"
    assert not (
        get_bool_env_var("SGLANG_HCU_QWEN_GDN_RMS_INT8_FUSION")
        or get_bool_env_var("SGLANG_HCU_QWEN_GDN_RMS_FP8_FUSION")
    ), f"{STRATEGY} requires the other GDN forward overlays off"
    assert torch.version.hip and torch.cuda.is_available(), f"{STRATEGY} requires HIP"
    assert all(
        torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] == "gfx936"
        for i in range(torch.cuda.device_count())
    ), f"{STRATEGY} requires gfx936 devices"


def check_geometry(params):
    import torch

    shape = params.shape
    assert (
        not params.is_kda
        and tuple(shape.temporal) == (24, 128, 128)
        and tuple(shape.conv) == ((5120, 3),)
        and getattr(shape, "num_k_heads_per_tp", None) == 8
        and params.dtype.temporal == torch.float32
        and params.dtype.conv == torch.bfloat16
    ), f"{STRATEGY} requires 8 Q/K heads, 24 V heads, D128, FP32 SSM and BF16 Conv"


def state_bytes(slots, requests, layers, extra_per_slot=0):
    persistent = layers * (SSM_BYTES_PER_LAYER + CONV_BYTES_PER_LAYER) + extra_per_slot
    return (slots + 1) * persistent + (requests + 1) * layers * SCRATCH_BYTES_PER_LAYER


def plan_budget(available, fraction, slots, requested, ratio, layers, extra_per_slot=0):
    limit = requested if requested is not None else 4096

    def cost(count):
        return state_bytes(count, min(count // ratio, limit), layers, extra_per_slot)

    if slots is None:
        budget = int(available * fraction / (1 + fraction))
        lo, hi = 0, budget // (layers * (SSM_BYTES_PER_LAYER + CONV_BYTES_PER_LAYER))
        if ratio == 1 and requested is not None:
            hi = min(hi, requested)
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if cost(middle) <= budget:
                lo = middle
            else:
                hi = middle - 1
        slots = lo

    running = min(slots // ratio, limit)
    charged = cost(slots)
    assert running > 0 and charged < available, (
        f"{STRATEGY} has insufficient Mamba/KV memory: {slots=} {running=} "
        f"{charged=} {available=}"
    )
    return slots, running, charged


def around_memory_budget(original, config, total_rest_memory):
    if not enabled() or config.is_draft_worker:
        return original(config, total_rest_memory)
    from sglang.srt.runtime_context import get_context, get_schedule

    assert config.hybrid_gdn_config is not None and config.pp_size == 1
    check_geometry(config.mambaish_config.mamba2_cache_params)
    assert config.attn_dp_size == 1
    schedule = get_schedule()
    slots, running, charged = plan_budget(
        int(total_rest_memory * _GIB), schedule.mamba_full_memory_ratio,
        schedule.max_mamba_cache_size, schedule.max_running_requests,
        config._calculate_mamba_ratio(), len(config._get_mamba_layer_ids_for_req_pool()),
        config.extra_mamba_cache_bytes_per_req,
    )
    get_context().override(STRATEGY, max_mamba_cache_size=slots)
    logger.info("%s: Mamba slots=%d, max requests before KV cap=%d, reserved bytes=%d",
                STRATEGY, slots, running, charged)
    return total_rest_memory - charged / _GIB


def allocate(pool, layers, requests, device):
    import torch

    steps = (layers, requests + 1, VERIFY_TOKENS)
    pool.log4_k = torch.empty((*steps, 8, 128), dtype=torch.float32, device=device)
    pool.log4_delta = torch.empty((*steps, 24, 128), dtype=torch.float32, device=device)
    pool.log4_decay = torch.empty((*steps, 24), dtype=torch.float32, device=device)
    pool.log4_conv = torch.empty((layers, requests + 1, 5120, 6), dtype=torch.bfloat16, device=device)
    strides = pool.log4_conv.stride()
    return pool.log4_conv.as_strided((*steps, 5120, 3), (*strides[:2], 1, strides[2], 1))
