# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import sys
import tempfile
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.functional import scaled_dot_product_attention

from hcu_sglang.multimodal_gen.ulysses_overlap import pipelined_attention


def _sdpa(q, k, v):
    rows, heads, dim = q.shape
    segment = min(64, rows)
    tensors = [x.reshape(-1, segment, heads, dim).transpose(1, 2).float() for x in (q, k, v)]
    out = scaled_dot_product_attention(*tensors)
    return out.to(q.dtype).transpose(1, 2).reshape(rows, heads, dim)


def _reference(tokens, group):
    rows, _, heads, dim = tokens.shape
    world = dist.get_world_size(group)
    local = heads // world
    packed = tokens.view(rows, 3, world, local, dim).permute(2, 0, 3, 1, 4).contiguous()
    received = torch.empty_like(packed)
    dist.all_to_all_single(received, packed, group=group)
    output = _sdpa(*received.view(-1, local, 3, dim).unbind(2))
    result = torch.empty_like(output)
    dist.all_to_all_single(result, output, group=group)
    return result.view(world, rows, local, dim).transpose(0, 1).reshape(rows, heads, dim)


@torch.inference_mode()
def _check(group, rows, heads, dim, dtype, groups):
    world = dist.get_world_size(group)
    tokens = torch.randn(rows, 3, heads, dim, dtype=dtype)
    reference = _reference(tokens, group)
    requests, completed = [], []
    send = dist.all_to_all_single

    def exchange(*args, **kwargs):
        work = send(*args, **kwargs)
        requests.append(work)
        return work

    def attend(*qkv):
        other = requests[-1]
        pending = not other.is_completed()
        out = _sdpa(*qkv)
        completed.append(int(pending and other.is_completed()))
        return out

    dist.barrier(group=group)
    with patch.object(dist, "all_to_all_single", exchange):
        out = pipelined_attention(*tokens.unbind(1), group, attend, groups=groups)
    assert len(requests) == 2 * groups and len(completed) == groups
    counts = torch.tensor([int(torch.equal(out, reference)), *completed])
    dist.all_reduce(counts, group=group)
    if dist.get_rank() == 0:
        print(f"{world=} {groups=} {rows=} {heads=} {dim=} {dtype=} exact ranks={counts[0].item()} "
              f"completed during SDPA={counts[1:].tolist()}")
    assert counts[0].item() == world


@torch.inference_mode()
def _check_sglang(rank):
    os.environ["SGLANG_PLUGINS"] = "hcu_diffusion"
    os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "cpu"
    if torch.version.hip and not torch.cuda.is_available():
        sys.modules.setdefault("flash_attn_2_cuda", None)
    from sglang.multimodal_gen.runtime.distributed import parallel_state
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPABackend
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3
    from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry, load_plugins
    from hcu_sglang.multimodal_gen import minimax_h3_ulysses as bridge

    load_plugins()
    target = minimax_h3.__name__ + "._minimax_h3_collective_pipelined_attention"
    hooks = HookRegistry._hooks[target]
    assert any(hook is bridge.around_collective_pipelined_attention for _, hook, _ in hooks)
    HookRegistry._apply_target(target, hooks)
    sp = SimpleNamespace(
        ulysses_group=dist.group.WORLD, ulysses_world_size=8,
        ulysses_rank=rank, ulysses_shm_handle=None,
    )
    impl = SDPABackend.get_impl_cls()(
        num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5,
    )
    layer = SimpleNamespace(_attention_impl=impl, _attention_backend_enum=SDPABackend.get_enum())
    inputs = torch.randn(8, 3, 56, 128, dtype=torch.float32).unbind(1)
    bounds = (0, 56, 64)

    def run():
        return minimax_h3._minimax_h3_attention_core_impl(
            layer, *inputs, cu_seqlens=torch.tensor(bounds, dtype=torch.int32),
            cu_seqlens_host=bounds, max_seqlen=56, ulysses_active=True,
        )

    key = "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS"
    with (
        patch.object(parallel_state, "_SP", sp),
        patch.object(bridge, "_eager_hcu", return_value=True),
        patch.dict(os.environ, {key: "0"}),
    ):
        reference = run()
        for count, expected in (
            (None, [7]), (1, [7]), (2, [3, 4, 7]), (2, [3, 4]), (3, [2, 2, 3, 7]),
            (7, [1] * 7 + [7]), (8, [7]),
        ):
            if count is None:
                os.environ.pop(key)
            else:
                os.environ[key] = str(count)
            with patch.object(impl, "forward_varlen", wraps=impl.forward_varlen) as attend:
                result = run()
            widths = [call.args[0].shape[1] for call in attend.call_args_list]
            passed = torch.tensor(int(torch.equal(result, reference) and widths == expected))
            dist.all_reduce(passed)
            if rank == 0:
                print(f"SGLang SDPA {count=} {widths=} passed ranks={passed.item()}")
            assert passed.item() == 8

        os.environ[key] = "2"
        base = impl.forward_varlen

        def disagree(q, k, v, **kwargs):
            result = base(q, k, v, **kwargs)
            return result + 1 if rank == 3 and q.shape[1] == 3 else result

        with patch.object(impl, "forward_varlen", side_effect=disagree) as attend:
            assert torch.equal(run(), reference)
            assert layer._hcu_ulysses_disabled
            assert torch.equal(run(), reference)
            assert [call.args[0].shape[1] for call in attend.call_args_list] == [3, 4, 7, 7]
        dist.barrier()
        if rank == 0:
            print("One-rank perturbation: all 8 ranks returned the reference and stayed serial")


def _worker(rank, path, sglang):
    torch.set_num_threads(1)
    torch.manual_seed(100 + rank)
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=8,
        timeout=timedelta(seconds=120),
    )
    try:
        for world, rows, heads, dim, dtype, groups in (
            (2, 13, 10, 32, torch.float32, 3),
            (4, 16, 24, 64, torch.float16, 2),
            (8, 8, 56, 128, torch.bfloat16, 3),
            (8, 4720, 56, 128, torch.bfloat16, 2),
        ):
            group = dist.group.WORLD
            if world < 8:
                for first in range(0, 8, world):
                    ranks = list(range(first, first + world))
                    sub = dist.new_group(ranks)
                    if rank in ranks:
                        group = sub
            _check(group, rows, heads, dim, dtype, groups)
        if sglang:
            _check_sglang(rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sglang", action="store_true", help="Also exercise the SGLang 1.0.1 H3 hook")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        torch.multiprocessing.spawn(_worker, args=(root + "/store", args.sglang), nprocs=8)
