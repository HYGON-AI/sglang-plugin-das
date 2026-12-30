import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from hcu_sglang.environ import register_envs

register_envs()


class TestDsv41W4a8IpcAndMegaMoeAndNuma(unittest.TestCase):
    def test_w4a8_ipc_protocol_detection_and_layout_stamp(self):
        from hcu_sglang.weight_cache import protocol

        cfg = {
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "format": "pack-quantized",
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "strategy": "channel",
                        "dynamic": False,
                        "symmetric": True,
                        "actorder": None,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "token",
                        "dynamic": True,
                        "symmetric": True,
                    },
                }
            },
        }
        with mock.patch("hcu_sglang.utils.detection.is_hcu", return_value=True):
            self.assertTrue(
                protocol.is_hcu_dsv41_w4a8_ipc(
                    "compressed-tensors", cfg, "DeepseekV41ForCausalLM"
                )
            )
            self.assertFalse(
                protocol.is_hcu_dsv41_w4a8_ipc(
                    "compressed-tensors", cfg, "Qwen3ForCausalLM"
                )
            )

            moe_ok = SimpleNamespace(
                enable_eplb=False,
                moe_a2a_backend="megamoe",
                moe_runner_backend="auto",
                deepep_mode="auto",
                init_expert_location="missing.pt",
                ep_num_redundant_experts=0,
            )
            with (
                mock.patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(moe=moe_ok),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="prefill"),
                ),
                mock.patch.dict(
                    os.environ, {"SGLANG_HCU_MEGA_MOE_RUNTIME": "deep_gemm"}
                ),
            ):
                protocol.check_ipc_quant_support(
                    "compressed-tensors",
                    cfg,
                    where="daemon",
                    model_arch="DeepseekV41ForCausalLM",
                )
            with (
                mock.patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(moe=moe_ok),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="decode"),
                ),
                mock.patch.dict(
                    os.environ, {"SGLANG_HCU_MEGA_MOE_RUNTIME": "deep_gemm"}
                ),
            ):
                protocol.check_ipc_quant_support(
                    "compressed-tensors",
                    cfg,
                    where="client",
                    model_arch="DeepseekV41ForCausalLM",
                )
                s_base = protocol.compute_weight_layout_stamp(hcu_dsv41_w4a8=False)
                s_w4a8 = protocol.compute_weight_layout_stamp(hcu_dsv41_w4a8=True)
                self.assertNotEqual(s_base, s_w4a8)

            moe_bad = SimpleNamespace(
                enable_eplb=True,
                moe_a2a_backend="megamoe",
                moe_runner_backend="auto",
                deepep_mode="auto",
            )
            with (
                mock.patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(moe=moe_bad),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="prefill"),
                ),
            ):
                with self.assertRaises(protocol.upstream.UnsupportedQuantForIPCError):
                    protocol.check_ipc_quant_support(
                        "compressed-tensors",
                        cfg,
                        where="client",
                        model_arch="DeepseekV41ForCausalLM",
                    )

    def test_megamoe_decode_opt_max_tokens_configured(self):
        from hcu_sglang.layers.moe import mega_moe

        captured = []
        fake_mega = types.ModuleType("deepgemm.mega")
        fake_mega.set_megamoe_w8a8_decode_opt_max_tokens = lambda v: captured.append(v)
        fake_dg = types.ModuleType("deepgemm")
        fake_dg.mega = fake_mega

        experts = SimpleNamespace(_mega_moe_weights_built=True)
        with (
            mock.patch.dict(
                sys.modules, {"deepgemm": fake_dg, "deepgemm.mega": fake_mega}
            ),
            mock.patch.object(mega_moe, "_use_amd_flydsl_mega_moe", return_value=True),
            mock.patch.dict(
                os.environ,
                {"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK": "256"},
            ),
            mock.patch(
                "sglang.srt.layers.moe.mega_moe_flydsl.build_mega_moe_experts_weights",
                create=True,
            ),
        ):
            mega_moe.build_mega_moe_experts_weights(experts)
        self.assertEqual(captured, [256])

    def test_channel_fp8_sets_decode_limit_before_reusing_packed_experts(self):
        from hcu_sglang.layers.moe import mega_moe

        fake_dg = types.ModuleType("deepgemm")
        fake_dg.mega = types.ModuleType("deepgemm.mega")
        setter = fake_dg.mega.set_megamoe_w8a8_decode_opt_max_tokens = mock.Mock()
        experts = SimpleNamespace(_mega_moe_weights_built=True, _mega_moe_hcu_runtime="deep_gemm")
        with (
            mock.patch.dict(sys.modules, {"deepgemm": fake_dg, "deepgemm.mega": fake_dg.mega}),
            mock.patch.dict(os.environ, {"SGLANG_HCU_MEGA_MOE_RUNTIME": "deep_gemm",
                                         "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK": "128"}),
        ):
            mega_moe.build_hcu_w8a8_mega_moe_experts_weights(experts)
        setter.assert_called_once_with(128)

    def test_hcu_numa_utils_pci_bdf_and_hooks(self):
        from sglang.srt.environ import envs
        from hcu_sglang import numa_utils

        with (
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(pci_bus_id=91),
            ),
            mock.patch("os.path.isdir", side_effect=lambda p: p == "/sys/bus/pci/devices/0000:5b:00.0"),
        ):
            self.assertEqual(numa_utils._hcu_pci_bdf(0), "0000:5b:00.0")

        with mock.patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(pci_bus_id="0000:9D:00.0"),
        ):
            self.assertEqual(numa_utils._hcu_pci_bdf(1), "0000:9d:00.0")

        with (
            mock.patch.object(numa_utils, "is_hcu", return_value=True),
            mock.patch.dict(os.environ, {"SGLANG_HCU_AUTO_NUMA_BIND": "0"}),
        ):
            self.assertFalse(numa_utils.around_is_numa_available(lambda: True))
            self.assertEqual(numa_utils.around_query_numa_node_for_gpu(lambda d: [9], 0), [])

        with (
            mock.patch.object(numa_utils, "is_hcu", return_value=True),
            mock.patch.dict(os.environ, {"SGLANG_HCU_AUTO_NUMA_BIND": "1"}),
            mock.patch.object(numa_utils, "_hcu_pci_bdf", return_value="0000:5b:00.0"),
            mock.patch("sglang.srt.utils.numa_utils._read_pci_numa_node", return_value=[1]),
        ):
            self.assertTrue(envs.SGLANG_HCU_AUTO_NUMA_BIND.get())
            self.assertEqual(numa_utils.around_query_numa_node_for_gpu(lambda d: [9], 0), [1])


def test_sglang_101_preallocation_shares_forward_buffer():
    from hcu_sglang.layers.moe import mega_moe as m
    from sglang.srt.layers.moe import mega_moe as host
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    group = SimpleNamespace(rank=lambda: 1)
    parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=group))
    factory = mock.Mock(side_effect=lambda *a, **kw: SimpleNamespace(buffer=SimpleNamespace(nbytes=128)))
    dg = types.ModuleType("deepgemm")
    dg.mega = types.ModuleType("deepgemm.mega")
    dg.mega.get_symm_buffer_for_mega_moe = factory
    config = SimpleNamespace(num_experts_per_tok=8, hidden_size=5120, moe_intermediate_size=2048)
    experts = SimpleNamespace(num_experts=384, _mega_moe_weights_built=True)
    layer = SimpleNamespace(config=config, experts=experts, num_fused_shared_experts=0)
    layer.mega_moe_buffer = lambda: DeepseekV2MoE.mega_moe_buffer(layer)
    model = SimpleNamespace(modules=lambda: [layer], config=config)
    backend = mock.Mock()
    backend.is_megamoe.return_value = True
    with (
        mock.patch.dict(sys.modules, {"deepgemm": dg, "deepgemm.mega": dg.mega}),
        mock.patch.dict(os.environ, {"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK": "256"}),
        mock.patch.object(m, "get_parallel", return_value=parallel),
        mock.patch.object(m, "_MEGA_MOE_SYMM_BUFFER", {}),
        mock.patch.object(m, "_is_hcu", True),
        mock.patch.object(m, "get_hcu_mega_moe_runtime", return_value="deep_gemm"),
        mock.patch.object(host, "_mega_moe_buffer", m._mega_moe_buffer),
        mock.patch.object(host, "get_moe_a2a_backend", return_value=backend),
        mock.patch.object(host, "_use_amd_flydsl_mega_moe", return_value=False),
        mock.patch.object(host, "is_mega_moe_experts_ready", m.is_mega_moe_experts_ready),
    ):
        for i, w4a8 in enumerate((False, True), 1):
            experts._mega_moe_hcu_w4a8_weights = w4a8
            host.allocate_mega_moe_buffers(model)
            buf = m._experts_buffer(experts, 256, 8, 5120, 2048, 0, "fp8xfp4", "deep_gemm")
            assert layer.mega_moe_buffer() is buf
            assert factory.call_count == i
            assert factory.call_args.args == (group, 384, 256, 8, 5120, 2048)
            expected = dict(use_fp8_dispatch=True, activation="swiglu")
            if w4a8:
                expected["quant_mode"] = "w4a8"
            assert factory.call_args.kwargs == expected
