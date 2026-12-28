# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
from contextlib import nullcontext
from copy import copy
from itertools import permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from hcu_sglang.multimodal_gen import ulysses_overlap as pipeline

GROUPS_ENV = "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS"


class _BlockingExchange:
    def __init__(self, src, group):
        self.dst = torch.empty_like(src)
        dist.all_to_all_single(pipeline._wire_view(self.dst), pipeline._wire_view(src), group=group)

    def wait(self):
        return self.dst


def report_overlap(trace, rank, mode):
    kernels = [
        e for e in json.loads(trace.read_text())["traceEvents"] if e.get("cat") == "kernel"
    ]
    attention = [
        e for e in kernels if "flash_fwd_kernel" in e["name"] or e["name"] == "_attn_fwd"
    ]
    comm = [e for e in kernels if "ccl" in e["name"].lower()]
    if not attention or not comm:
        print(f"rank {rank}: no matching attention or collective kernels, inspect {trace}")
        return
    shared = sum(
        max(0, min(a["ts"] + a["dur"], b["ts"] + b["dur"]) - max(a["ts"], b["ts"]))
        for a in comm for b in attention
    )
    total = sum(e["dur"] for e in comm)
    print(f"rank {rank}: {mode} {len(attention)} attention kernels, "
          f"{shared:.1f}/{total:.1f} us collective time inside attention")


def capture_trace(args, rank, run, layer, group):
    args.trace.mkdir(parents=True, exist_ok=True)
    config = torch.profiler._ExperimentalConfig(verbose=True) if args.with_stack else None
    torch.cuda.synchronize()
    dist.barrier(group=group)
    with torch.profiler.profile(
        with_stack=args.with_stack,
        record_shapes=args.with_stack,
        experimental_config=config,
    ) as profile:
        for step in range(3):
            with torch.profiler.record_function(f"MiniMax-H3 {args.mode.upper()} overlap / step {step + 1}"):
                run(layer)
        torch.cuda.synchronize()
    suffix = "-stack" if args.with_stack else ""
    trace = args.trace / f"overlap-rank-{rank}{suffix}.json"
    profile.export_chrome_trace(str(trace))
    report_overlap(trace, rank, args.mode)


@torch.inference_mode()
def benchmark(args, device):
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group
    from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    selected = {
        "sdpa": AttentionBackendEnum.TORCH_SDPA,
        "aiter": AttentionBackendEnum.AITER,
    }.get(args.mode, AttentionBackendEnum.FA2)
    backend = get_attn_backend(128, torch.bfloat16, selected_attention_backend=selected)
    if backend.get_enum() is not selected:
        raise RuntimeError(f"Expected {selected}, got {backend.get_enum()}")

    os.environ["SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FA2_FP8"] = str(int(args.mode == "fp8"))

    rank = dist.get_rank()
    group = get_sp_group().ulysses_group
    torch.manual_seed(42 + rank)
    qkv = torch.randn(args.tokens // 8, 3, 56, 128, dtype=torch.bfloat16, device=device)
    inputs = qkv.unbind(1)
    bounds = (0, args.tokens - 8, args.tokens)
    metadata = dict(
        cu_seqlens=torch.tensor(bounds, device=device, dtype=torch.int32),
        cu_seqlens_host=bounds, max_seqlen=bounds[1], ulysses_active=True,
    )

    def make_attention():
        impl = backend.get_impl_cls()(
            num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5,
            packed_trailing_padding=True, prefix="blocks.0.attn",
        )
        return SimpleNamespace(
            _attention_impl=impl, _attention_backend_enum=backend.get_enum()
        )

    serial, overlap = make_attention(), make_attention()
    widths = [count for _, count in pipeline.head_groups(56, 8, args.groups)]

    def run(layer):
        groups = "0" if layer is serial else str(args.groups)
        if os.environ.get(GROUPS_ENV) != groups:
            os.environ[GROUPS_ENV] = groups
        return minimax_h3._minimax_h3_attention_core_impl(layer, *inputs, **metadata)

    for _ in range(3):
        ref = run(serial)
        impl = overlap._attention_impl
        with patch.object(impl, "forward_varlen", wraps=impl.forward_varlen) as attend:
            result = run(overlap)
        expected = torch.float8_e4m3fn if args.mode == "fp8" else qkv.dtype
        calls = [c.args[0] for c in attend.call_args_list if c.args[0].shape[1] < 7]
        active = [x.shape[1] for x in calls] == widths and all(x.dtype == expected for x in calls)
        attend.reset_mock()
        del calls, attend
        with patch.object(pipeline, "_Exchange", _BlockingExchange):
            blocking = run(overlap)
        ok = (result == ref).all() & (blocking == ref).all() & torch.isfinite(result).all()
        verified = getattr(overlap, "_hcu_ulysses_verified", None)
        ok = ok.to(torch.int32) * int(active and bool(verified))
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if not ok.item():
            raise RuntimeError(f"{args.mode} overlap was inactive or differed from serial attention")
        del ref, result, blocking
        qkv.neg_()

    if rank == 0:
        print(f"{args.mode} verified 8 ranks, {args.tokens} tokens, {widths} heads, dtype={expected}")
    if args.trace_only:
        capture_trace(args, rank, run, overlap, group)
        return

    samples = {"serial": [], "blocking": [], "overlap": []}
    for order in permutations(samples):
        for name in order:
            layer = serial if name == "serial" else overlap
            context = patch.object(pipeline, "_Exchange", _BlockingExchange) if name == "blocking" else nullcontext()
            dist.barrier(group=group)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with context:
                start.record()
                for _ in range(5):
                    run(layer)
                end.record()
            end.synchronize()
            elapsed = torch.tensor(start.elapsed_time(end) / 5, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
            samples[name].append(elapsed.item())
    if rank == 0:
        print(args.mode, backend.__name__, "tokens", args.tokens, "max rank ms", samples)
        serial_ms, blocking_ms, overlap_ms = map(median, samples.values())
        print(f"serial {serial_ms:.3f} ms, blocking {blocking_ms:.3f} ms, "
              f"overlap {overlap_ms:.3f} ms, speedup {serial_ms / overlap_ms:.3f}x")
    if args.trace:
        capture_trace(args, rank, run, overlap, group)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=37760)
    parser.add_argument("--mode", nargs="+", choices=("fp8", "bf16", "sdpa", "aiter"), default=["fp8"])
    parser.add_argument("--groups", type=int, default=os.getenv(GROUPS_ENV, "-1"))
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--with-stack", action="store_true", help="Record Python stacks and input shapes")
    parser.add_argument("--trace-only", action="store_true", help="Skip timing after checking the three implementations")
    args = parser.parse_args()
    if (args.with_stack or args.trace_only) and not args.trace:
        parser.error("--with-stack and --trace-only require --trace DIR")
    if args.tokens <= 0 or args.tokens % 64 or os.getenv("WORLD_SIZE") != "8":
        parser.error("launch 8 ranks with --tokens a positive multiple of 64")
    if not pipeline.head_groups(56, 8, args.groups):
        parser.error("use --groups -1 or 2 through 7 to compare against the serial path")
    if args.groups < 0 and any(mode != "fp8" for mode in args.mode):
        parser.error("automatic grouping only applies to FA2 FP8; use --groups 2 for other modes")
    os.environ["SGLANG_PLUGINS"] = "hcu_diffusion"
    os.environ.setdefault("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FA2_STRIDED_QKV", "1")
    os.environ[GROUPS_ENV] = str(args.groups)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    from sglang.multimodal_gen.runtime.platforms.plugins import load_plugins, apply_plugin_hooks

    load_plugins()
    apply_plugin_hooks()
    from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
    from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator

    init_group = GroupCoordinator.__init__

    def without_extra_communicators(self, *params, **kwargs):
        kwargs["use_device_communicator"] = False
        init_group(self, *params, **kwargs)

    setup = (
        patch.object(GroupCoordinator, "__init__", without_extra_communicators)
        if args.trace_only else nullcontext()
    )
    try:
        with setup:
            ps.init_distributed_environment(
                world_size=8, rank=int(os.environ["RANK"]), local_rank=device.index,
                backend="nccl", timeout=120,
            )
            ps.initialize_model_parallel(sequence_parallel_degree=8, ulysses_degree=8, backend="nccl")
        for mode in args.mode:
            config = copy(args)
            config.mode = mode
            if args.trace and len(args.mode) > 1:
                config.trace = args.trace / mode
            benchmark(config, device)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
