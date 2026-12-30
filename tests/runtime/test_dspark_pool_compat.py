"""DSpark must see the exact sampling table supplied by Scheduler."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("shared", [False, True])
def test_dspark_draft_pool(shared):
    from hcu_sglang.environ import register_envs

    register_envs()
    from hcu_sglang.speculative_dspark_worker import _WorkerMethods

    draft = Mock()
    worker = SimpleNamespace(
        _hosts_draft=True,
        _is_context_only_pp_prefill_rank=False,
        _is_lifecycle_only_pp_prefill_rank=False,
        _draft_worker=draft,
    )
    pools = dict(
        memory_pool_config=object(),
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=object(),
    )
    if shared:
        pools["sampling_params_pool"] = object()
    _WorkerMethods.alloc_memory_pool(worker, **pools)
    draft.alloc_memory_pool.assert_called_once_with(**pools)
    if shared:
        assert draft.alloc_memory_pool.call_args.kwargs["sampling_params_pool"] is pools["sampling_params_pool"]
    worker._is_lifecycle_only_pp_prefill_rank = True
    _WorkerMethods.alloc_memory_pool(worker, **pools)
    draft.alloc_memory_pool.assert_called_once()


@pytest.mark.parametrize("edits", [False, True])
def test_verify_sampling_before_accept(monkeypatch, edits):
    """Use the same VerifyStep for penalty adjustment and history commit."""
    from unittest.mock import MagicMock

    import torch

    from hcu_sglang.environ import register_envs

    register_envs()
    from hcu_sglang import speculative_dspark_worker as worker

    w, batch = MagicMock(), MagicMock()
    w.device = "cpu"
    w._draft_is_moe = w._simulate_acc_greedy = False
    w.model_runner.hisparse_coordinator = None
    batch.spec_info = Mock(spec=worker.DFlashDraftInputV2)
    batch.forward_mode.is_idle.return_value = False
    batch.seq_lens.__len__.return_value = 1
    batch.sampling_info.facts.edits_logits = edits
    batch.sampling_info.facts.all_greedy = False
    batch.sampling_info.facts.grammar = False
    batch.sampling_info.facts.custom_logit_processor = False
    proposal = w._proposer.propose.return_value
    proposal.draft_block_ids = torch.tensor([[4, 0, 0]])
    proposal.draft_block.draft_tokens = torch.tensor([[5, 6]])
    w._verify_planner.should_run_compact.return_value = False
    window = SimpleNamespace(positions_2d=torch.tensor([[9, 10, 11]]))
    monkeypatch.setattr(worker, "alloc_verify_window", lambda **kwargs: window)
    monkeypatch.setattr(
        worker, "prepare_mamba_track_for_verify", lambda batch: None, raising=False
    )
    executor = w._verify_executor
    executor.verify_epilogue = None
    output = executor.run_non_compact.return_value.logits_output
    pipeline = w.target_worker.model_runner.sampling_pipeline
    step = pipeline.bind_verify.return_value
    step.needs_host_tree = False
    adjusted = object()
    step.adjust.return_value = (adjusted, object())

    class CommitReached(Exception):
        pass

    step.commit.side_effect = CommitReached
    with pytest.raises(CommitReached):
        worker._WorkerMethods._forward_decode(w, batch, on_publish=None)

    rows = pipeline.bind_verify.call_args.args[1]
    assert rows.draft_tokens.tolist() == [[4, 5, 6]]
    assert rows.positions is window.positions_2d
    step.adjust.assert_called_once_with(
        output, host_tree=None, barrier=w.target_worker.sampling_barrier
    )
    args = executor.accept_and_finalize.call_args.kwargs
    assert args["target_logits"] is adjusted
    expected = step.adjust.return_value[1] if edits else batch.sampling_info
    assert args["sampling_info"] is expected
    step.commit.assert_called_once_with(
        executor.accept_and_finalize.return_value, logits_output=output
    )
    batch.sampling_info.penalties.commit.assert_not_called()


def test_verify_penalty_backend(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.sampling import penalties

    from hcu_sglang import sampling

    monkeypatch.setattr(HookRegistry, "register", Mock())
    monkeypatch.setattr(penalties, "_has_verify_kernel", True)
    monkeypatch.setattr(sampling, "is_hcu", lambda: False)
    sampling.register_hooks()
    assert penalties._has_verify_kernel
    monkeypatch.setattr(sampling, "is_hcu", lambda: True)
    sampling.register_hooks()
    assert not penalties._has_verify_kernel
