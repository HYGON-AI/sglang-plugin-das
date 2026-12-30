from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hcu_sglang.layers.moe import mega_moe
from hcu_sglang.environ import register_envs


def moe_and_batch():
    topk = Mock()
    topk.topk_config.apply_routed_scaling_factor_on_output = True
    gate = Mock(e_score_correction_bias_vl=torch.ones(1))
    experts = SimpleNamespace(moe_runner_config=SimpleNamespace(swiglu_limit=None))
    config = SimpleNamespace(hidden_size=4, moe_intermediate_size=8, num_experts_per_tok=1)
    moe = SimpleNamespace(gate=gate, experts=experts, config=config, topk=topk,
                          layer_id=7, num_fused_shared_experts=0, is_hash=False)
    batch = Mock(input_embeds=None, mm_input_embeds=None)
    batch.forward_mode.is_extend_without_speculative.return_value = True
    batch.contains_image_inputs.return_value = False
    return moe, batch


@pytest.mark.parametrize("capture,dp,extend,vision,use_vl", [
    # Since #228 the router gate is batch_uses_vl_routing: only an extend batch
    # that carries image inputs takes the per-token VL bias. Capture mode and
    # attn_dp_size no longer select vision_topk on their own, so they are kept
    # here to pin that they cannot turn VL routing on.
    (False, 1, True, False, False),
    (True, 1, True, False, False),
    (False, 2, True, False, False),
    (False, 1, True, True, True),
    (True, 2, True, True, True),
    (False, 1, False, True, False),
])
def test_capture_and_modality_routing(capture, dp, extend, vision, use_vl):
    register_envs()
    from hcu_sglang.multimodal.dsv41 import vl_routing

    moe, batch = moe_and_batch()
    batch.forward_mode.is_extend_without_speculative.return_value = extend
    batch.contains_image_inputs.return_value = vision
    x = torch.empty(1, 4)
    ids = torch.zeros(1, dtype=torch.long)
    with patch.object(mega_moe, "_is_hcu", True), \
         patch.object(mega_moe, "get_is_capture_mode", return_value=capture), \
         patch.object(mega_moe, "get_parallel", return_value=SimpleNamespace(attn_dp_size=dp)), \
         patch.object(mega_moe.ExpertLocationDispatchInfo, "init_new"), \
         patch.object(vl_routing, "vision_topk") as vl, \
         patch.object(mega_moe, "run_mega_routed_experts") as run:
        mega_moe._run_mega_routed(moe, x, batch, ids, 1)
    selected = vl if use_vl else moe.topk
    selected.assert_called_once()
    (moe.topk if use_vl else vl).assert_not_called()
    assert run.call_args.args[2] is selected.return_value.topk_ids


@pytest.mark.parametrize("algorithm,skip,expected", [
    ("lp", False, 1), ("lp", True, 0), ("static", False, 0),
])
def test_empty_rank_lp_participation(algorithm, skip, expected):
    moe, batch = moe_and_batch()
    moe.experts._skip_expert_location = skip
    ctx = SimpleNamespace(moe=SimpleNamespace(ep_dispatch_algorithm=algorithm))
    x = torch.empty(0, 4)
    with patch.object(mega_moe, "_is_hcu", True), \
         patch.object(mega_moe, "get_exec", return_value=ctx), \
         patch.object(mega_moe, "run_mega_routed_experts") as run:
        mega_moe._run_mega_routed(moe, x, batch, None, 0)
    assert moe.topk.empty_topk_output.call_count == expected
    if expected:
        moe.topk.empty_topk_output.assert_called_once_with(x.device, layer_id=7)
    assert run.call_args.args[2:4] == (None, None)


@pytest.mark.parametrize("enabled,decode,runtime,valid,skip", [
    (True, True, "deep_gemm", 1, True),
    (True, True, "deep_gemm", 3, False),
    (True, True, "deep_gemm", None, False),
    (False, True, "deep_gemm", 1, False),
    (True, False, "deep_gemm", 1, False),
    (True, True, "megamoe", 1, False),
])
def test_cp8_decode_skips_only_padded_routes(enabled, decode, runtime, valid, skip):
    register_envs()
    moe, batch = moe_and_batch()
    moe.is_hash = True
    moe.config.model_type = "deepseek_v41"
    moe.config.num_experts_per_tok = 2
    moe.experts._mega_moe_hcu_w8a8_weights = True
    moe.experts._mega_moe_hcu_runtime = runtime
    batch.forward_mode.is_decode.return_value = decode
    batch.moe_num_token_non_padded.return_value = None if valid is None else torch.tensor(valid)
    ids = torch.tensor([[0, 7], [0, 0], [0, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.4, 0.6], [0.0, 0.0], [0.0, 0.0]])
    moe.topk.return_value = SimpleNamespace(topk_ids=ids.clone(), topk_weights=weights.clone())
    parallel = SimpleNamespace(
        enable_prefill_cp=True, attn_cp_size=8, tp_size=8, moe_ep_size=8, attn_dp_size=1
    )
    flag = mega_moe.envs.SGLANG_HCU_DSV41_CP8_SKIP_MEGA_MOE_DECODE_PADDING
    with (
        patch.object(flag, "get", return_value=enabled),
        patch.object(mega_moe, "_is_hcu", True),
        patch.object(mega_moe, "get_parallel", return_value=parallel),
        patch.object(mega_moe, "get_exec", return_value=SimpleNamespace(moe=SimpleNamespace(enable_eplb=False))),
        patch.object(mega_moe.ExpertLocationDispatchInfo, "init_new"),
        patch.object(mega_moe, "run_mega_routed_experts") as run,
    ):
        mega_moe._run_mega_routed(moe, torch.empty(3, 4), batch, torch.arange(3), 3)
    if skip:
        ids[valid:] = -1
    assert torch.equal(run.call_args.args[2], ids)
    assert torch.equal(run.call_args.args[3], weights)
