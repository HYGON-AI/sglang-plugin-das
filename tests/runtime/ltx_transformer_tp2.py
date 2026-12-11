import json
import os
from pathlib import Path
from types import SimpleNamespace

if os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") != "1":
    raise SystemExit("Set HCU_PLUGIN_RUN_GPU_TESTS=1 for the explicit two-rank check")

import torch
import torch.distributed as dist

from hcu_sglang.multimodal_gen import ltx_adaln as adaln
from hcu_sglang.multimodal_gen import ltx_pointwise as pointwise
from hcu_sglang.multimodal_gen import ltx_transformer as hooks


def main():
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("This verification requires exactly two ranks")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    torch.manual_seed(42 + dist.get_rank())
    device = torch.device("cuda", local_rank)
    runtime = pointwise.PointwiseRuntime()
    report = {"rank": dist.get_rank(), "device": str(device), "cases": []}
    try:
        with torch.inference_mode():
            for batch in (1, 2):
                x, update = (torch.randn(batch, 17, 64, dtype=torch.bfloat16, device=device) for _ in range(2))
                gate, shift = (torch.randn(batch, 1, 64, dtype=x.dtype, device=device) for _ in range(2))
                mask = torch.randint(0, 2, (batch, 17, 1), device=device, dtype=torch.bool)
                inv_rms = torch.rand(batch, 17, 1, device=device)
                weight = torch.rand(64, device=device)
                heads = x.view(batch, 17, 4, 16)
                head_gate = torch.rand(batch, 17, 4, device=device, dtype=x.dtype)
                table = torch.randn(9, 64, device=device)
                timestep = torch.randn(batch, 17, 9 * 64, dtype=x.dtype, device=device)
                cases = [
                    ("modulate", lambda: runtime.modulate(x, gate, shift), lambda: x * (1 + gate) + shift),
                    ("residual", lambda: runtime.residual(x, update, gate), lambda: x + update * gate),
                    ("masked_residual", lambda: runtime.masked_residual(x, update, gate, mask), lambda: x + (update * mask) * gate),
                    ("norm_epilogue", lambda: runtime.norm_epilogue(x, inv_rms, weight), lambda: (x.float() * inv_rms).to(x.dtype) * weight.to(x.dtype)),
                    ("attention_scale_gate", lambda: runtime.attention_scale_gate(heads, head_gate), lambda: heads * (2.0 * head_gate.unsqueeze(-1))),
                ]
                for name, run, reference in cases:
                    for _ in range(2):
                        actual = run()
                        if actual is None or not torch.equal(actual, reference()):
                            raise AssertionError((name, batch, "not bitwise equal"))
                    report["cases"].append({"kind": name, "batch": batch, "exact": True})
                values = runtime.ada9(table, batch, timestep)
                for index, value in enumerate(values):
                    reference = timestep.view(batch, 17, 9, 64)[:, :, index] + table[index].to(x.dtype)[None, None]
                    if not torch.equal(value, reference):
                        raise AssertionError(("ada9", batch, index))
                report["cases"].append({"kind": "ada9", "batch": batch, "exact": True})

                full = torch.randn(batch, 1, 64, device=device, dtype=x.dtype).expand(batch, 17, 64).clone()
                scope = adaln.Scope("post_projection", "tp2", True)
                token = adaln._ADALN_CURRENT.set(scope)
                try:
                    selected = adaln.compact_projected(object(), "video", full, full,
                                                     eligible_uniform=True, video_memory_prefix_len=0)
                finally:
                    adaln._ADALN_CURRENT.reset(token)
                for value in selected:
                    if not torch.equal(value.expand_as(full), full):
                        raise AssertionError("AdaLN projected rows differ")
                    if value.untyped_storage().nbytes() != value.numel() * value.element_size():
                        raise AssertionError("AdaLN retained the complete storage")
                report["cases"].append({"kind": "post_projection", "batch": batch, "exact": True})

            from sglang.multimodal_gen.runtime.models.dits.ltx_2 import LTX2TPRMSNormAcrossHeads
            native = LTX2TPRMSNormAcrossHeads.forward
            native_namespace = native.__globals__
            old_world_size = native_namespace["get_tp_world_size"]
            old_reduce = native_namespace["tensor_model_parallel_all_reduce"]
            calls = []

            def reduce(value):
                calls.append(value.numel())
                dist.all_reduce(value)
                return value

            native_namespace["get_tp_world_size"] = lambda: 2
            native_namespace["tensor_model_parallel_all_reduce"] = reduce
            token = pointwise._POINTWISE_CURRENT.set(runtime)
            try:
                norm = SimpleNamespace(full_hidden_size=128, eps=1e-6, weight=weight)
                reference = native(norm, x)
                actual = hooks.around_tp_norm(native, norm, x)
                if len(calls) != 2 or not torch.equal(actual, reference):
                    raise AssertionError("TP norm changed the collective count or result")
            finally:
                pointwise._POINTWISE_CURRENT.reset(token)
                native_namespace["get_tp_world_size"] = old_world_size
                native_namespace["tensor_model_parallel_all_reduce"] = old_reduce
            if runtime.fallbacks or runtime.unsupported:
                raise AssertionError(runtime.stats())
            report["runtime"] = runtime.stats()
            report["tp_norm"] = {"exact": True, "all_reduce_calls": len(calls)}
            output = Path(os.environ["LTX_VERIFY_OUTPUT"])
            output.mkdir(parents=True, exist_ok=True)
            (output / f"rank{dist.get_rank()}.json").write_text(json.dumps(report, indent=2) + "\n")
            print("LTX_TP2_LEAF_PASS", json.dumps(report), flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
