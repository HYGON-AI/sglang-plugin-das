# SPDX-License-Identifier: Apache-2.0
import gc
import os
import socket
import time
from typing import Dict, Tuple

import msgspec
import torch
from sglang.srt.weight_cache import daemon as upstream
from sglang.srt.weight_cache.daemon import (
    TORCH_IPC_BACKEND, LoadConfig, SpawnRanks, current_platform,
    get_parallel, logger, publish, recv_msg, send_msg, spawn_world_rank,
)
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.weight_cache.config import build_load_spec, path_checkpoint_id
from sglang.srt.weight_cache.protocol import (
    PROTOCOL_VERSION, ProtocolVersionError, check_protocol_version,
    load_spec_mismatches, resolve_cache_quantization, weight_cache_incompatibility,
)

from .protocol import LoadSpec, check_ipc_quant_support, collect_layout_env, compute_weight_layout_stamp, is_hcu_dsv41_w4a8_ipc
from .transport import TorchIpcTransportBackend


class WeightCacheDaemon(upstream.WeightCacheDaemon):
    def load(self):
        """Full loading pipeline: disk → TP shard → quantize → export IPC handles."""
        os.environ["WEIGHT_CACHE"] = "daemon"
        # CUDA IPC weight sharing relies on torch's _share_cuda_ handle export,
        # which only exists on CUDA-alike platforms (CUDA / ROCm). Fail loud here
        # instead of dying deep inside the export with an opaque error.
        if not current_platform.is_cuda_alike():
            raise RuntimeError(
                f"[WeightCacheDaemon] the weight cache daemon requires a CUDA-alike "
                f"platform (CUDA or ROCm) for CUDA IPC weight sharing, but the "
                f"active platform device type is {current_platform.device_type!r}. "
                f"Disable the weight cache (--weight-cache-mode off)."
            )
        # The HCU extension exports its rank extra state over torch_ipc only.
        if self.transport_name != TORCH_IPC_BACKEND:
            raise RuntimeError(
                "[WeightCacheDaemon] the HCU weight cache daemon extension "
                "carries rank extra state over the torch_ipc transport; set "
                "--weight-cache-transport torch_ipc."
            )
        # expandable_segments makes torch's caching allocator hand out memory
        # that cannot be exported via _share_cuda_, so the IPC export below would
        # die mid-way with an opaque CUDA error. Fail fast with an actionable
        # message before touching the device.
        self._assert_ipc_compatible_allocator()
        current_platform.set_device(current_platform.get_device(self.gpu_id))
        # Pick the transport before loading (v1.0.1 daemon.py:319-320): the
        # serve loop answers the handshake with this backend's name.
        self.transport_backend = TorchIpcTransportBackend()

        # Reduce thread contention during multi-process loading
        torch.set_num_threads(1)

        # Lazy imports to avoid circular dependencies and speed up startup
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.model_loader.loader import get_model_loader

        server_args = self.server_args
        publish(
            server_args,
            role="weight_cache_daemon",
            ranks=SpawnRanks(
                world_rank=spawn_world_rank(
                    server_args, tp_rank=self.tp_rank, pp_rank=self.pp_rank
                ),
                gpu_id=self.gpu_id,
            ),
        )

        from sglang.srt.layers.moe import initialize_moe_config
        from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
        from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
        from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config

        # Weight post-processing reads these process-wide kernel choices (such
        # as the AITER expert shuffle), so set them as the scheduler does before
        # loading (v1.0.1 daemon.py:347-352).
        initialize_moe_config()
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()

        # Initialize distributed backend for model loading
        # (must be done after server_args and model_config are available)
        # Build model config first, then init distributed
        # Use the same context length and model overrides as the target runner.
        model_config = ModelConfig.from_server_args(server_args)

        # v1.0.1 daemon.py:364 moved quant resolution into
        # protocol.resolve_cache_quantization.
        quant_method, quant_config = resolve_cache_quantization(model_config)
        model_arch = (model_config.hf_config.architectures or [""])[0]

        # Refuse unsupported quant methods before creating distributed groups
        # or touching model weights.
        check_ipc_quant_support(quant_method, quant_config, where="daemon", model_arch=model_arch)
        self._hcu_dsv41_w4a8 = is_hcu_dsv41_w4a8_ipc(quant_method, quant_config, model_arch)
        # Refuse incompatible launch modes before creating distributed groups
        # (v1.0.1 daemon.py:370-377).
        if reason := weight_cache_incompatibility(
            speculative_algorithm=get_spec().speculative_algorithm,
            elastic_ep_backend=get_exec().moe.elastic_ep_backend,
            enable_eplb=bool(get_exec().moe.enable_eplb),
        ):
            raise ValueError(reason)

        # The initialized groups are the authority for rank identity. This
        # avoids maintaining a second copy of the model-parallel hierarchy.
        self._init_distributed(server_args, model_config)
        self._initialize_eplb_expert_location_metadata(model_config)
        # Describe the weights before loading them: loading may mutate
        # hf_config.quantization_config, which would produce a different
        # fingerprint than what the engine computes (v1.0.1 daemon.py:381-389).
        # The HCU expert-layout stamp rides in a LoadSpec subclass (see
        # hcu_sglang.weight_cache.protocol.LoadSpec).
        self.config = msgspec.to_builtins(
            LoadSpec(
                **msgspec.to_builtins(
                    build_load_spec(
                        model_config,
                        checkpoint_id=path_checkpoint_id(),
                        device=torch.device(current_platform.device_type, self.gpu_id),
                    )
                ),
                weight_layout_stamp=compute_weight_layout_stamp(
                    hcu_dsv41_w4a8=self._hcu_dsv41_w4a8
                ),
            )
        )

        current_platform.empty_cache()
        memory_before_load = torch.cuda.memory_reserved(self.gpu_id)

        # Build load config
        load_config = LoadConfig(
            load_format=self.load_format,
            model_loader_extra_config=self.model_loader_extra_config,
            tp_rank=self.tp_rank,
        )

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Loading model from disk: {self.model_path}"
        )
        tic = time.perf_counter()

        # Load model using DefaultModelLoader (includes TP sharding + quant post-process)
        # v1.0.1 daemon.py:401-413: bind the model's shared-experts layout the
        # same way the engine runner does before building the model.
        from sglang.srt.model_loader.loader import resolve_model_shared_experts
        from sglang.srt.runtime_context import get_model

        shared_experts = resolve_model_shared_experts(model_config, load_config)
        loader = get_model_loader(load_config=load_config, model_config=model_config)
        with get_model().override(shared_experts=shared_experts):
            self.model = loader.load_model(
                model_config=model_config,
                device_config=DeviceConfig(current_platform.device_type, self.gpu_id),
            )

        elapsed = time.perf_counter() - tic
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Model loaded from disk in {elapsed:.2f}s"
        )

        # Ensure every post-processing kernel has retired before we export the
        # memory: clients map these tensors read-only via IPC and would otherwise
        # risk observing half-written weights.
        gc.collect()
        current_platform.synchronize()
        current_platform.empty_cache()
        self.preloaded_weights_bytes = max(
            0, torch.cuda.memory_reserved(self.gpu_id) - memory_before_load
        )

        # Export all parameters and buffers as IPC handles
        self._export_state()

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Exported {len(self.state_entries)} tensors as IPC handles."
        )

    def _export_state(self):
        """Export model state entries through the selected transport backend."""
        self.state_entries.clear()

        # remove_duplicate=False so tied weights are recognized as parameters
        # under every name. state_dict() below emits both tied keys, and with the
        # deduped set the duplicate would be mis-registered as a buffer, not a
        # parameter, on the client.
        param_names = set(
            name for name, _ in self.model.named_parameters(remove_duplicate=False)
        )
        state_dict_names = set(self.model.state_dict().keys())
        state_tensors: Dict[str, Tuple[torch.Tensor, bool]] = {}

        # Export all items from state_dict (parameters + persistent buffers)
        for name, tensor in self.model.state_dict().items():
            state_tensors[name] = (tensor.data, name in param_names)

        # Also export non-persistent buffers (not in state_dict but needed
        # for inference, e.g. rotary embedding cos_sin_cache)
        non_persistent_count = 0
        # remove_duplicate=False: a buffer object shared by several modules
        # (e.g. one rotary table for all layers) is needed under every name.
        for name, buf in self.model.named_buffers(remove_duplicate=False):
            if name not in state_dict_names:
                state_tensors[name] = (buf.data, False)
                non_persistent_count += 1

        from .extra_state import export_extra_state, export_host_state

        # Modules that keep weights in shareable host memory hand those out
        # themselves; their tensors must not go through device IPC.
        host_state, host_covered = export_host_state(self.model)
        for name in host_covered:
            state_tensors.pop(name, None)
        on_cpu = [n for n, (t, _) in state_tensors.items() if t.device.type == "cpu"]
        if on_cpu:
            raise RuntimeError(
                f"[WeightCacheDaemon] {len(on_cpu)} state tensor(s) live in host "
                f"memory and no module exports them (export_ipc_host_state): "
                f"{on_cpu[:10]}. Device IPC cannot share them."
            )

        # self.transport_backend is created in load() before loading
        # (v1.0.1 daemon.py:319-320); reuse it here.
        self.state_entries = self.transport_backend.prepare_export(state_tensors)

        self.extra_state = export_extra_state(
            self.model, self.transport_backend.export_extra_tensor
        )
        self.extra_state["host"] = host_state
        self.extra_state["env"] = collect_layout_env()
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id}] Extra (non state_dict) state: "
            f"{len(self.extra_state['tensors'])} tensors, "
            f"{len(self.extra_state['scalars'])} scalars, "
            f"{len(self.extra_state['opaque'])} opaque attributes, "
            f"{len(host_state)} host-memory module(s)"
        )

        # Log approximate serialized metadata size (not payload-backed bytes).
        # Only the handle blob carries real weight, so measure it directly:
        # stringifying every entry would allocate a copy of all handles.
        total_bytes = sum(
            len(handle)
            for handle in (entry.get("handle") for entry in self.state_entries.values())
            if isinstance(handle, (str, bytes, bytearray))
        )
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id}] "
            f"Exported {len(self.state_entries)} tensors "
            f"({non_persistent_count} non-persistent buffers), "
            f"transport={self.transport_backend.name}, "
            f"metadata size ~{total_bytes / 1024 / 1024:.1f} MB"
        )

    def _initialize_eplb_expert_location_metadata(self, model_config) -> None:
        """Build the same initial physical expert layout as the engine.

        Not gated on --enable-eplb: like ModelRunner, a static
        --init-expert-location (with redundant experts) decides which expert
        each physical slot loads even when rebalancing is off. Skipping it
        here loads a trivial placement the engine then routes against with
        the configured one.
        """
        from sglang.srt.eplb.expert_location import (
            compute_initial_expert_location_metadata,
            set_global_expert_location_metadata,
        )

        set_global_expert_location_metadata(
            compute_initial_expert_location_metadata(
                model_config=model_config,
                moe_ep_rank=get_parallel().moe_ep_rank,
            )
        )

    def _handle_connection(self, conn: socket.socket):
        """Handle a single client connection (v1.0.1 wire protocol)."""
        req = recv_msg(conn)

        try:
            if req.get("type") == "handshake":
                check_protocol_version(req.get("protocol_version"))
                send_msg(
                    conn,
                    {
                        "status": "ok",
                        "protocol_version": PROTOCOL_VERSION,
                        "transport_backend": self.transport_backend.name,
                    },
                )
                req = recv_msg(conn)

            if req.get("type") == "fetch_state":
                # Reject legacy clients before they reach config or IPC handling.
                check_protocol_version(req.get("protocol_version"))
        except ProtocolVersionError as e:
            send_msg(
                conn,
                {
                    "status": "protocol_mismatch",
                    "protocol_version": PROTOCOL_VERSION,
                    "message": str(e),
                },
            )
            return

        if req.get("type") == "query_config":
            # Client asks for config without requesting handles
            send_msg(conn, {"status": "ok", "config": self.config})

        elif req.get("type") == "fetch_state":
            # Client requests full state with IPC handles.
            # self.config is the rank's LoadSpec as a dict; the HCU
            # weight_layout_stamp is compared like any other field.
            mismatches = load_spec_mismatches(self.config, req["config"])
            if mismatches:
                logger.warning(
                    f"[WeightCacheDaemon gpu={self.gpu_id}] "
                    f"Config mismatch: {mismatches}"
                )
                send_msg(conn, {"status": "mismatch", "daemon_config": self.config})
                return

            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id}] "
                f"Serving {len(self.state_entries)} tensors via "
                f"{self.transport_backend.name} transport"
            )
            self.transport_backend.send_fetch_state_response(
                conn,
                config=self.config,
                entries=self.state_entries,
                # PID so the client can watch daemon liveness: if this
                # process dies while clients hold IPC mappings, their
                # param.data (and any CUDA-graph-captured addresses) dangle.
                pid=os.getpid(),
                preloaded_weights_bytes=self.preloaded_weights_bytes,
                extra_state=self.extra_state,
            )

        elif req.get("type") == "ping":
            send_msg(conn, {"status": "ok"})

        else:
            send_msg(
                conn,
                {
                    "status": "error",
                    "message": f"Unknown request type: {req.get('type')}",
                },
            )
