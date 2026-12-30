from unittest.mock import patch

import pytest


@pytest.mark.parametrize("existing", [False, True])
def test_weight_name_mapper_registration(existing):
    from hcu_sglang.environ import register_envs
    register_envs()
    from sglang.srt.models import deepseek_v4
    from hcu_sglang.models.deepseek.deepseek_v4.hooks import causal_lm

    class Host:
        pass

    if existing:
        Host.remap_weight_name_to_dpsk_hf_format = staticmethod(lambda name: "old." + name)
    with (
        patch.object(deepseek_v4, "DeepseekV4ForCausalLM", Host),
        patch.object(causal_lm, "is_hcu", return_value=True),
        patch.object(causal_lm.HookRegistry, "register"),
        patch.object(causal_lm, "register_method_replaces_from_path", return_value=0),
    ):
        causal_lm.register_hooks()
        mapper = Host().remap_weight_name_to_dpsk_hf_format
        if existing:
            assert mapper("head.weight") == "old.head.weight"
        else:
            assert mapper("aligner.w1.bias") == "aligner.w1.bias"
            assert mapper("head.weight") == "lm_head.weight"
            assert mapper("embed.weight") == "model.embed_tokens.weight"


def test_moe_backends_initialized_for_precompile():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from hcu_sglang.environ import register_envs
    register_envs()
    from hcu_sglang.models.deepseek.deepseek_v2.methods import moe
    from sglang.srt.layers.moe.mega_moe import should_fuse_mega_moe_shared_experts

    class BeforeWeights(Exception):
        pass

    class Config:
        @property
        def routed_scaling_factor(self):
            raise BeforeWeights

    instance = moe.N0.DeepseekV2MoE.__new__(moe.N0.DeepseekV2MoE)
    backend = Mock()
    backend.is_megamoe.return_value = True
    runner = object()
    with (
        patch.object(moe.N0, "get_moe_a2a_backend", return_value=backend),
        patch.object(moe.N0, "get_moe_runner_backend", return_value=runner),
        patch.object(moe.N0, "get_parallel", return_value=SimpleNamespace(tp_size=8, moe_ep_size=8)),
        pytest.raises(BeforeWeights),
    ):
        moe.__init__(instance, Config(), 0)
    assert instance.moe_a2a_backend is backend
    assert instance.moe_runner_backend is runner
    instance.experts = SimpleNamespace(_mega_moe_weights_built=False)
    assert not should_fuse_mega_moe_shared_experts(instance)
