import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from sglang.srt import runtime_context
from sglang.srt.layers import layer_boundary
from sglang.srt.model_executor import forward_batch_info as FB
from sglang.srt.models import qwen4_exp as model
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from hcu_sglang.models.qwen import qwen38_verify
from hcu_sglang.utils.detection import is_hcu

Mode = model.ForwardMode
TARGET = "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention"


def verify_layout(coordinated):
    class BeforePadding(Exception):
        pass

    def capture(runner, tokens, size):
        raise BeforePadding(tokens, size)

    rows = [32, 4, 4, 4, 4, 4, 4, 0]
    batch = NS(
        batch_size=0,
        forward_mode=Mode.IDLE,
        is_extend_in_batch=True,
        global_num_tokens_cpu=rows,
        global_num_tokens_for_logprob_cpu=rows,
        can_run_dp_prefill_cuda_graph=False,
        dp_spec_prefill_coordination_applied=coordinated,
        dp_spec_prefill_coordination_prefills=None,
        spec_algorithm=None,
        spec_info=NS(is_draft_input=lambda: False, num_tokens_per_req=4),
        _pad_inputs_to_size=capture,
    )
    runner = NS(model_config=object(), attn_tp_sequence_sharded=lambda rows: False)
    cfg = NS(graph=NS(cuda_graph_config=NS(prefill=NS(bs=[]))))
    with (
        patch.object(FB, "get_exec", return_value=cfg),
        patch.object(FB, "get_parallel", return_value=NS(attn_tp_size=1)),
        patch.object(FB, "dp_slot_in", return_value=7),
        patch.object(FB, "mambaish_config", return_value=object()),
        patch.object(FB, "_mega_moe_materializes_idle_rank", return_value=False),
        patch.object(FB, "set_is_extend_in_batch"),
        patch.object(FB, "set_dp_buffer_len_from_batch"),
        patch.object(
            FB.DpPaddingMode, "get_dp_padding_mode", return_value=FB.DpPaddingMode.MAX_LEN
        ),
    ):
        try:
            FB.ForwardBatch.prepare_mlp_sync_batch(batch, runner)
        except BeforePadding as captured:
            assert batch.forward_mode == Mode.TARGET_VERIFY
            assert captured.args == ((0, 0) if coordinated else (32, 8))
            return captured.args[0], batch.forward_mode
    raise AssertionError("expected to reach padding")


class LocalLayer(model.Qwen4ExpAttentionDecoderLayer):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.config = NS(model_type="qwen4_exp_text", num_experts=512)
        self.attn_tp_size = 1
        self.is_qsa = self.attn_output_gate = True
        self.kv_fp4_quant = False
        self.alt_stream = self.ple = None
        self.num_heads, self.head_dim = 2, 128
        self.q_size, self.kv_size = 256, 128
        self.q_norm = self.k_norm = NS(
            weight=torch.ones(128, device="cuda", dtype=torch.bfloat16),
            variance_epsilon=1e-6,
        )
        self.rotary_emb = lambda positions, q, k: (q, k)
        self.attn = lambda q, k, v, batch, **kwargs: q
        self.o_proj = lambda x: (torch.nn.functional.pad(x, (0, 2304)), None)
        self.attn_boundary = NS(prepare=lambda x, batch: x, finish=self.finish)
        self.events = []

    def qkv_proj(self, x):
        self.events.append("qkv")
        return x[:, :768].contiguous(), None

    def _compute_qsa_topk_indices(self, *args):
        return None

    def finish(self, x, batch):
        self.events.append("boundary")
        return x

    def _run_ffn_stage(self, hidden_states, forward_batch):
        self.events.append("ffn")
        if dist.is_initialized():
            slots = torch.zeros(8, device=hidden_states.device, dtype=torch.int32)
            slots[dist.get_rank()] = hidden_states.shape[0]
            dist.all_reduce(slots)
            assert slots.tolist() == [32, 4, 4, 4, 4, 4, 4, 0]
        return hidden_states + 1


def run():
    distributed = int(os.environ.get("WORLD_SIZE", "1")) == 8
    if distributed:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    assert is_hcu()
    verify_layout(False)
    empty = verify_layout(True)
    layer = LocalLayer()
    torch.manual_seed(38)
    data = torch.randn(32, 2560, device="cuda", dtype=torch.bfloat16)
    parallel = NS(
        attn_dp_size=8, attn_cp_size=1, attn_dcp_size=1, enable_cp_tp_group_sharing=False
    )
    forward = NS(sp_active=False)

    def step(n, mode):
        layer.events.clear()
        out = layer(torch.arange(n, device="cuda"), data[:n], NS(forward_mode=mode))
        assert layer.events == (["qkv"] if n else []) + ["boundary", "ffn"]
        assert out.shape == (n, 2560) and out.dtype == data.dtype
        return out

    def expect_failure():
        try:
            step(*empty)
        except RuntimeError as exc:
            assert "ambiguous" in str(exc) and layer.events == ["qkv"], str(exc)
        else:
            raise AssertionError("the baseline no longer reproduces the empty gate failure")

    with (
        patch.object(model, "get_forward", return_value=forward),
        patch.object(model, "get_parallel", return_value=parallel),
        patch.object(runtime_context, "get_forward", return_value=forward),
        patch.object(runtime_context, "get_parallel", return_value=parallel),
        patch.object(
            layer_boundary, "get_attn_tp_context", return_value=NS(input_scattered=False)
        ),
        patch.object(
            model.Qwen4ExpAttentionDecoderLayer,
            "self_attention",
            model.Qwen4ExpAttentionDecoderLayer.self_attention,
        ),
    ):
        expect_failure()
        cases = [(1, Mode.DECODE), (4, Mode.TARGET_VERIFY), (32, Mode.EXTEND)]
        reference = [step(n, mode) for n, mode in cases]
        with patch.object(HookRegistry, "register") as register:
            qwen38_verify.register_hooks()
            register.assert_called_once_with(
                TARGET, qwen38_verify.around_self_attention, HookType.AROUND
            )
            target, fn, kind = register.call_args.args
        HookRegistry._apply_target(target, [(kind, fn, None)])
        expect_failure()
        layer.config.qwen38_flash_empty_verify = True
        step(0, Mode.IDLE)
        for (n, mode), baseline in zip(cases, reference):
            step(*empty)
            assert torch.equal(step(n, mode), baseline)
        if distributed:
            dist.init_process_group("nccl")
            try:
                rank = dist.get_rank()
                n = [32, 4, 4, 4, 4, 4, 4, 0][rank]
                step(n, Mode.EXTEND if rank == 0 else Mode.TARGET_VERIFY)
            finally:
                dist.destroy_process_group()
        print(
            "PASS: HIP fused gate, opt-in, empty verify, IDLE, 1/4/32 rows, distributed =",
            distributed,
        )


if __name__ == "__main__":
    run()
