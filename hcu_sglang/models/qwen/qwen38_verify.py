def around_self_attention(original, layer, positions, hidden_states, forward_batch):
    if (
        getattr(hidden_states, "shape", None) == (0, 2560)
        and getattr(layer.config, "qwen38_flash_empty_verify", False) is True
        and layer.config.model_type == "qwen4_exp_text"
        and getattr(layer.config, "source_model_type", None) is None
        and layer.config.num_experts == 512
        and layer.is_qsa
        and layer.attn_output_gate
        and layer.attn_tp_size == 1
        and forward_batch.forward_mode.is_target_verify()
    ):
        from sglang.srt.layers.layer_boundary import get_attn_tp_context
        from sglang.srt.runtime_context import get_forward, get_parallel

        parallel = get_parallel()
        if (
            parallel.attn_dp_size > 1
            and parallel.attn_cp_size == parallel.attn_dcp_size == 1
            and not get_forward().sp_active
            and not get_attn_tp_context().input_scattered
        ):
            return hidden_states
    return original(
        layer, positions=positions, hidden_states=hidden_states, forward_batch=forward_batch
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention",
        around_self_attention,
        HookType.AROUND,
    )
