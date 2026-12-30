import os
import statistics
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers import hyperconnection as hyper
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from hcu_sglang.environ import register_plugin_fields
from hcu_sglang.models.qwen import hc_mix, qwen4_exp


def reference(x, down, up):
    x = x.double()
    t = torch.nn.functional.silu((x @ down.double().T) / 4)
    return (torch.sigmoid(t @ up.double().T) * x).unflatten(-1, (4, 2560)).mean(-2)


def latency(fn):
    samples = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(50):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 50)
    return statistics.median(samples)


def check(layer, inputs, ref, mode):
    changed = [0, 0]
    peak = 0.0
    times = []
    cfg = SimpleNamespace(
        model_type="qwen4_exp_text",
        hc_count=4,
        hc_lowrank=320,
        hidden_size=2560,
        num_experts=512,
        qwen38_flash_ordered_hc=mode != "stock",
    )
    model = SimpleNamespace(
        config=cfg, pp_group=SimpleNamespace(is_last_rank=True), hyper_connection_mixer=object()
    )
    batch = SimpleNamespace(forward_mode=qwen4_exp.ForwardMode.DECODE)

    def forward(model, x, positions, forward_batch):
        # sglang v1.0.1 renamed mix()'s pre-normalized input slot to
        # prepared_norm; the fused sum-of-squares form only arrives on the
        # gfx950 fused path, which this test never takes.
        return layer.mix(x, prepared_norm=x)[0]

    for rows in (1, 2, 3, 4, 8, 12, 16):
        x = inputs[0, :rows].clone()

        def run(x=x):
            return qwen4_exp.around_model_forward(forward, model, x, None, batch)

        with (
            patch.object(hc_mix, "_ordered_mix", wraps=hc_mix._ordered_mix) as ordered,
            patch.object(hc_mix, "split_mix", wraps=hc_mix.split_mix) as split,
        ):
            run()
            assert ordered.call_count == int(mode == "ordered")
            assert split.call_count == int(mode == "split")
        for _ in range(5):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = run()
        times.append(round(latency(graph.replay), 2))
        seen = {}
        for replay in (0, 1):
            for _ in range(16):
                for case in range(3):
                    x.copy_(inputs[case, :rows])
                    if replay:
                        graph.replay()
                        out = y.cpu()
                    else:
                        out = run().cpu()
                    bits = out.view(torch.int16)
                    changed[replay] += int(not torch.equal(bits, seen.setdefault(case, bits)))
                    target = ref[case, :rows]
                    error = float((out.double() - target).norm() / target.norm())
                    assert error < 0.01, error
                    peak = max(peak, error)
        del graph, y
    print(mode, "changed /336", changed, "max relative L2", peak, "replay us", times)
    if mode == "ordered":
        assert changed == [0, 0]


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "GPU lane disabled")
class TestOrderedHC(unittest.TestCase):
    def test_block_order(self):
        partial = torch.zeros((40, 16, 320), device="cuda")
        partial[0::4].fill_(2**25)
        partial[1::4].fill_(1.0)
        partial[2::4].fill_(-(2**25))
        partial[3::4].fill_(1.0)
        result = torch.empty((16, 320), dtype=torch.bfloat16, device="cuda")
        hc_mix._ordered_silu[(80,)](partial, result, 320, 4, 40, 64, num_warps=1)
        acc = torch.zeros_like(partial[0])
        for chunk in partial:
            acc += chunk
        expected = torch.nn.functional.silu(acc / 4).bfloat16()
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_ordered(self):
        self.assertTrue(torch.version.hip)
        register_plugin_fields()
        HookRegistry.reset()
        HookRegistry.register(
            "sglang.srt.layers.hyperconnection.fused_hc_mix",
            hc_mix.around_fused_hc_mix,
            HookType.AROUND,
        )
        HookRegistry.apply_hooks()
        torch.manual_seed(38)
        inputs = torch.randn(3, 16, 10240).bfloat16()
        inputs[1, 0].copy_(inputs[0, 0])
        down = (torch.randn(320, 10240) * 0.04).bfloat16()
        up = (torch.randn(10240, 320) * 0.05).bfloat16()
        ref = reference(inputs, down, up)
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            layer = hyper.GatedResidual(
                hyper.HyperConnectionConfig(
                    hidden_size=2560,
                    hc_lowrank=320,
                    hc_per_branch_norm=True,
                ),
                use_combine=False,
            ).cuda()
            layer.input_mix_weight_down.weight.copy_(down)
            layer.input_mix_weight_up.weight.copy_(up)
            x = inputs.cuda()
            for mode in ("stock", "split", "ordered"):
                with patch.dict(
                    os.environ, {"SGLANG_QWEN4_SPLIT_HC_MIX": str(int(mode == "split"))}
                ):
                    check(layer, x, ref, mode)


if __name__ == "__main__":
    unittest.main()
