# SPDX-FileCopyrightText: 2026 The GPUWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""HY4 DFly draft: block-parallel draft layers bundled in the target checkpoint.

One forward runs ``N + 1`` queries per request (the bonus token, then mask
tokens). Draft layer ``i`` keeps its KV in target layer ``target_kv_layers[i]``
and attends over externally built sparse indices; the drafts then come from a
sequential hidden-correction chain over the target LM head.
"""

import copy
from collections.abc import Mapping
from typing import Optional, Tuple

import torch
from torch import nn

from hcu_sglang.models.hy4_flash.vision_config import HYV4VLConfig
from hcu_sglang.models.hy4_flash.draft_config import (
    DFLY_CHECKPOINT_PREFIX,
    HYV4DFlySpec,
    check_hyv4_dfly_quant_config,
    flatten_dfly_config_groups,
)
from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Fp8,
)

try:
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A16Fp8,
        CompressedTensorsWNA16,
    )

    _EXTRA_DRAFT_SCHEMES = (
        CompressedTensorsW8A8Fp8,
        CompressedTensorsW8A16Fp8,
        CompressedTensorsWNA16,
    )
except ImportError:
    _EXTRA_DRAFT_SCHEMES = (CompressedTensorsW8A8Fp8,)
from sglang.srt.layers.quantization.compressed_tensors.utils import (
    check_equal_or_regex_match,
    should_ignore_layer,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, MoEGate
from hcu_sglang.models.hy4_flash.common import (
    HYV4_PACKED_MODULES_MAPPING,
    HYV4Attention,
)
from hcu_sglang.models.hy4_flash.vision import HYV4VLForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import BumpAllocator

_FUSED_CHECKPOINT_NAMES = {
    ".fused_qkv_a_proj_with_mqa.": (".q_a_proj.", ".kv_a_proj_with_mqa."),
    ".gate_up_proj.": (".gate_proj.", ".up_proj."),
}
# Attention KV-cache scales come from the quant config, not the checkpoint.
_RUNTIME_ONLY_PARAM_SUFFIXES = (".k_scale", ".v_scale")


def _dfly_checkpoint_layer_name(name: str) -> str:
    # model.layers.<i>.X -> model.dfly_layers.<i>.X; model.<module>.X likewise;
    # lm_head -> model.dfly_layers.lm_head.
    head, found, rest = name.partition("model.")
    if found:
        return f"{head}{DFLY_CHECKPOINT_PREFIX}{rest.removeprefix('layers.')}"
    if name == "lm_head" or name.endswith(".lm_head"):
        root = name.removesuffix("lm_head")
        return f"{root}{DFLY_CHECKPOINT_PREFIX}lm_head"
    return name


def _dfly_quant_config(
    quant_config, quantization_config: Optional[dict], *, for_flash: bool = False
):
    if not for_flash:
        check_hyv4_dfly_quant_config(quantization_config)
    if quant_config is None:
        return None
    if not isinstance(quant_config, CompressedTensorsConfig):
        if for_flash:
            return quant_config
        raise ValueError(
            "HYV4 DFly drafts follow a BF16 or compressed-tensors checkpoint; "
            f"got quantization {quant_config.get_name()!r}"
        )
    raw = copy.deepcopy(quant_config.config or quantization_config)
    if isinstance(raw, dict) and isinstance(raw.get("config_groups"), Mapping):
        raw["config_groups"] = flatten_dfly_config_groups(raw["config_groups"])
        packed_mapping = copy.deepcopy(quant_config.packed_modules_mapping)
        rebuilt = CompressedTensorsConfig.from_config(
            {**raw, "packed_modules_mapping": packed_mapping}
        )
    else:
        rebuilt = copy.deepcopy(quant_config)
    rebuilt.ignore_unmatched_layers = for_flash
    if not for_flash:
        rebuilt.checkpoint_layer_name = _dfly_checkpoint_layer_name
    return rebuilt


def _is_supported_draft_scheme(scheme: object) -> bool:
    if isinstance(scheme, _EXTRA_DRAFT_SCHEMES):
        return True
    return type(scheme).__name__ in (
        "CompressedTensorsW4AFP8",
        "CompressedTensorsW4A8Fp8",
        "CompressedTensorsW4A8Int8",
        "CompressedTensorsW8A8Int8",
    )


def _check_draft_linear_schemes(model: nn.Module) -> None:
    for name, module in model.named_modules():
        if (
            isinstance(module, LinearBase)
            and isinstance(module.quant_method, CompressedTensorsLinearMethod)
            and not _is_supported_draft_scheme(module.scheme)
        ):
            raise ValueError(
                f"HYV4 DFly draft linear {name} must be BF16, block FP8 or W4A8; the "
                f"checkpoint quantizes it as {type(module.scheme).__name__}"
            )


def check_hyv4_dfly_mxfp4_placement(
    quantization_config: dict, *, hf_config, spec: HYV4DFlySpec
) -> None:
    """Weight-only MXFP4 may quantize only the target's routed experts; every
    other target and draft projection must resolve to BF16 or block FP8."""
    is_vl = isinstance(hf_config, HYV4VLConfig)
    text_config = hf_config.text_config if is_vl else hf_config
    selected = _mxfp4_projections(
        quantization_config,
        _hyv4_target_projections(
            text_config, prefix="language_model." if is_vl else ""
        ),
        mapper=HYV4VLForConditionalGeneration.hf_to_sglang_mapper if is_vl else None,
    ) + _mxfp4_projections(
        quantization_config,
        [
            (_dfly_checkpoint_layer_name(name), module_cls)
            for name, module_cls in _dfly_draft_projections(spec)
        ],
        mapper=None,
    )
    if selected:
        more = f" and {len(selected) - 4} more" if len(selected) > 4 else ""
        raise ValueError(
            "HYV4 DFly admits weight-only MXFP4 only on the target's routed "
            f"experts; the checkpoint also selects it for {', '.join(selected[:4])}"
            f"{more}"
        )


def _mxfp4_projections(quantization_config, projections, *, mapper) -> list[str]:
    checkpoint_config = _compressed_tensors_config(quantization_config, mapper=None)
    loader_config = (
        checkpoint_config
        if mapper is None
        else _compressed_tensors_config(quantization_config, mapper=mapper)
    )
    selected = []
    for name, module_cls in _with_checkpoint_shards(projections):
        # The loader matches its own names against the mapped config; it never
        # quantizes a MoEGate, so only the checkpoint decides the router.
        loader_selects = module_cls is not MoEGate and _is_mxfp4(
            _loader_scheme(loader_config, name, module_cls)
        )
        checkpoint_names = (
            [name] if mapper is None else _checkpoint_names(name, mapper=mapper)
        )
        if loader_selects or _checkpoint_selects_mxfp4(
            checkpoint_config, checkpoint_names
        ):
            selected.append(name)
    return selected


def _checkpoint_selects_mxfp4(quant_config, names) -> bool:
    # The checkpoint stores the module under one of `names`. A target or ignore
    # entry naming any of them is taken to name the stored one, so only named
    # selections count; module-type targets decide a module the config never names.
    named = [
        quant_config.get_scheme_dict(object.__new__(nn.Module), name) for name in names
    ]
    if any(scheme is not None for scheme in named) or any(
        should_ignore_layer(
            name,
            ignore=quant_config.ignore,
            fused_mapping=quant_config.packed_modules_mapping,
        )
        for name in names
    ):
        return any(_is_mxfp4(scheme) for scheme in named)
    # Every checkpoint projection, the router and head included, is a Linear.
    linear = object.__new__(nn.Linear)
    return any(_is_mxfp4(quant_config.get_scheme_dict(linear, name)) for name in names)


def _compressed_tensors_config(quantization_config, *, mapper):
    # Built as the model loader builds the target's or the draft's config.
    raw = copy.deepcopy(quantization_config)
    if isinstance(raw.get("config_groups"), Mapping):
        raw["config_groups"] = flatten_dfly_config_groups(raw["config_groups"])
    quant_config = CompressedTensorsConfig.from_config(
        {**raw, "packed_modules_mapping": HYV4_PACKED_MODULES_MAPPING}
    )
    if mapper is not None:
        quant_config.apply_weight_name_mapper(mapper)
    # Unmatched modules select no scheme here; construction decides whether
    # that is an error.
    quant_config.ignore_unmatched_layers = True
    return quant_config


def _checkpoint_names(name, *, mapper) -> list[str]:
    # The mapper rewrites at most one substring, then one prefix, then one
    # suffix, so undoing any one of each in reverse order and keeping the exact
    # round trips yields every checkpoint name it maps onto `name`.
    weight = f"{name}.weight"
    names = {weight}
    names |= {
        candidate[: len(candidate) - len(new)] + orig
        for candidate in names
        for orig, new in mapper.orig_to_new_suffix.items()
        if new is not None and candidate.endswith(new)
    }
    names |= {
        orig + candidate[len(new) :]
        for candidate in names
        for orig, new in mapper.orig_to_new_prefix.items()
        if new is not None and candidate.startswith(new)
    }
    names |= {
        candidate[:start] + orig + candidate[start + len(new) :]
        for candidate in names
        for orig, new in mapper.orig_to_new_substr.items()
        if new is not None
        for start in range(len(candidate) + 1)
        if candidate.startswith(new, start)
    }
    checkpoint_names = sorted(
        candidate.removesuffix(".weight")
        for candidate in names
        if candidate.endswith(".weight") and mapper.apply_list([candidate]) == [weight]
    )
    if not checkpoint_names:
        raise RuntimeError(f"No checkpoint name maps onto {name}")
    return checkpoint_names


def _with_checkpoint_shards(projections):
    # A fused module is checked as itself and as each checkpoint projection it loads.
    for name, module_cls in projections:
        yield name, module_cls
        head, _, proj = name.rpartition(".")
        for shard in HYV4_PACKED_MODULES_MAPPING.get(proj, ()):
            yield f"{head}.{shard}", module_cls


def _loader_scheme(quant_config, name, module_cls) -> Optional[dict]:
    if module_cls is ParallelLMHead:
        # Heads match by name only, as in get_lm_head_scheme.
        target = next(
            (
                target
                for target in quant_config.target_scheme_map
                if check_equal_or_regex_match(layer_name=name, targets=[target])
            ),
            None,
        )
        if target is None:
            return None
        return quant_config.get_scheme_dict(
            object.__new__(module_cls), name, matched_target=target
        )
    # compressed-tensors matches module-type targets such as "Linear" on the class name.
    return quant_config.get_scheme_dict(object.__new__(module_cls), name)


def _is_mxfp4(scheme: Optional[dict]) -> bool:
    if scheme is None or scheme["weights"] is None:
        return False
    weights = scheme["weights"]
    wtype = getattr(weights.type, "value", weights.type)
    return weights.num_bits != 8 and wtype == "float"


def _hyv4_target_projections(text_config, *, prefix):
    projections = []
    for layer_id in range(text_config.num_hidden_layers):
        layer = f"{prefix}model.layers.{layer_id}"
        projections += _attention_projections(f"{layer}.self_attn")
        if not dsa_layer_skips_topk(text_config, layer_id):
            projections += [
                (f"{layer}.self_attn.indexer.{name}", ReplicatedLinear)
                for name in ("wq_b", "wk", "weights_proj")
            ]
        projections += [
            (f"{layer}.{hc}.hc_pre.hc_fn", ReplicatedLinear)
            for hc in ("hc_attn_layer", "hc_mlp_layer")
        ]
        if text_config.mlp_layer_types[layer_id] == "dense":
            projections += _mlp_projections(f"{layer}.mlp")
            continue
        # Routed experts are the admitted MXFP4 placement and stay unlisted.
        projections.append((f"{layer}.mlp.gate", MoEGate))
        if text_config.n_shared_experts:
            projections += _mlp_projections(f"{layer}.mlp.shared_experts")
    return projections + [
        (f"{prefix}model.hc_head.hc_head_fn", ReplicatedLinear),
        (f"{prefix}lm_head", ParallelLMHead),
    ]


def _dfly_draft_projections(spec: HYV4DFlySpec):
    projections = []
    for layer_id in range(spec.num_hidden_layers):
        layer = f"model.layers.{layer_id}"
        projections += _attention_projections(f"{layer}.self_attn")
        projections += _mlp_projections(f"{layer}.mlp")
    projections.append(("model.mtp_fusion.eh_proj", ReplicatedLinear))
    if spec.enable_hidden_correction:
        projections += _mlp_projections("model.hidden_correction")
    if spec.enable_logit_correction:
        projections += _mlp_projections("model.logit_correction")
        projections.append(("model.logit_correction.out_proj", ColumnParallelLinear))
    if spec.has_own_lm_head:
        projections.append(("lm_head", ColumnParallelLinear))
    return projections


def _attention_projections(attn):
    return [
        (f"{attn}.fused_qkv_a_proj_with_mqa", ReplicatedLinear),
        (f"{attn}.q_b_proj", ColumnParallelLinear),
        (f"{attn}.kv_b_proj", ColumnParallelLinear),
        (f"{attn}.o_proj", RowParallelLinear),
        (f"{attn}.linear_gate", ColumnParallelLinear),
    ]


def _mlp_projections(mlp):
    return [
        (f"{mlp}.gate_up_proj", MergedColumnParallelLinear),
        (f"{mlp}.down_proj", RowParallelLinear),
    ]


class DFlyDecoderLayer(nn.Module):
    def _init_norms(self, config):
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def _attend(
        self, positions, hidden_states, forward_batch, zero_allocator, **kwargs
    ):
        try:
            return self.self_attn(
                positions, hidden_states, forward_batch, zero_allocator, **kwargs
            )
        finally:
            get_attn_tp_context().clear_attn_inputs()


class HYV4DFlyDecoderLayer(DFlyDecoderLayer):
    def __init__(
        self, config, layer_id, quant_config=None, prefix="", *, use_mrope=False
    ):
        super().__init__()
        self.self_attn = HYV4Attention(
            config,
            layer_id,
            quant_config,
            f"{prefix}.self_attn",
            use_mrope=use_mrope,
            attn_post_proj_norm=config.attn_post_proj_norm is not False,
        )
        if self.self_attn.indexer is not None or not self.self_attn.skip_topk:
            raise ValueError("HYV4 DFly draft attention must take external top-k")
        # Mirrors the reference draft, which keeps the gate on the unfused path.
        self.self_attn._gate_backend = self.self_attn._gate_fallback_backend
        self._init_norms(config)
        self.mlp = DeepseekV2MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            reduce_results=False,
            allow_fused_down=False,
        )
        self.init_boundaries(config.attn_post_proj_norm is True)

    def init_boundaries(self, post_proj_norm: bool):
        self.attn_boundary, self.ffn_boundary = append_stages(
            (
                declare_attn(
                    output_transform=(
                        OutputTransform(self.self_attn.post_proj_norm)
                        if post_proj_norm
                        else None
                    )
                ),
                self.input_layernorm,
                {"qkv_latent_func": self.self_attn.prepare_qkv_latent},
            ),
            (declare_ffn(sparse=False), self.post_attention_layernorm),
        )

    def bind_target_kv_layer(self, target_layer_id: int) -> None:
        # The draft writes and reads its KV in the target layer's pool slots.
        attn = self.self_attn
        if (
            attn.attn_mqa_for_dsa_token_shard is not None
            or getattr(attn, "attn_mqa_for_dcp_decode", None) is not None
        ):
            raise ValueError(
                "HYV4 DFly draft attention does not support DSA token sharding or DCP"
            )
        attn.attn_mqa.layer_id = target_layer_id
        attn.attn_mha.layer_id = target_layer_id

    def forward(self, positions, hidden_states, forward_batch, zero_allocator, topk):
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self._attend(
            positions,
            hidden_states,
            forward_batch,
            zero_allocator,
            prev_topk_indices=topk,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class HYV4DFlyFusion(nn.Module):
    """Fuses the anchor embedding with the target's final hidden into slot 0
    (or slots 0..2 when ``mtp_fusion == 'fuse012'``)."""

    def __init__(
        self, config, quant_config=None, prefix="", *, mode: Optional[str] = None
    ):
        super().__init__()
        hidden_size = config.hidden_size
        self.mode = mode or getattr(config, "mtp_fusion", "slot0")
        self.enorm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.hnorm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.eh_proj",
        )
        self.gate = nn.Parameter(torch.empty(hidden_size), requires_grad=False)
        self.gate1: Optional[nn.Parameter] = (
            nn.Parameter(torch.empty(hidden_size), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )
        self.gate2: Optional[nn.Parameter] = (
            nn.Parameter(torch.empty(hidden_size), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )

    def forward(
        self, blocks: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if blocks.ndim == 2:
            if self.mode == "fuse012":
                raise ValueError(
                    "DFly fuse012 requires 3D block embeddings [bs, width, hidden]"
                )
            fused, _ = self.eh_proj(
                torch.cat((self.enorm(blocks), self.hnorm(target_hidden)), dim=-1)
            )
            return blocks + self.gate * fused
        anchors = blocks[:, 0]
        fused, _ = self.eh_proj(
            torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), dim=-1)
        )
        blocks = blocks.clone() if not blocks.is_contiguous() else blocks
        blocks[:, 0] = anchors + self.gate * fused
        if self.gate1 is not None and blocks.shape[1] > 1:
            blocks[:, 1] = blocks[:, 1] + self.gate1 * fused
        if self.gate2 is not None and blocks.shape[1] > 2:
            blocks[:, 2] = blocks[:, 2] + self.gate2 * fused
        return blocks


class HYV4DFlyHiddenCorrection(nn.Module):
    """Corrects a draft hidden state with the embedding of the previous draft."""

    def __init__(self, config, intermediate_size, quant_config=None, prefix=""):
        super().__init__()
        hidden_size = config.hidden_size
        self.hidden_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.embed_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, hidden, previous_embeds):
        combined = torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(previous_embeds.to(hidden.dtype)),
            ),
            dim=-1,
        )
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class HYV4DFlyLogitCorrection(nn.Module):
    """Low-rank logit correction:
    ``logits + out_proj(slot_scale[s] * down_proj(swiglu(norm(h) :: norm(E(prev)))))``.
    """

    def __init__(
        self,
        config,
        *,
        rank: int,
        intermediate_size: int,
        num_slots: Optional[int],
        quant_config=None,
        prefix="",
    ):
        super().__init__()
        hidden_size = config.hidden_size
        self.rank = rank
        self.hidden_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.embed_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            rank,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            prefix=f"{prefix}.down_proj",
        )
        self.out_proj = ColumnParallelLinear(
            rank,
            config.vocab_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        self.slot_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.ones(num_slots), requires_grad=False)
            if num_slots is not None
            else None
        )

    def project_low(
        self,
        hidden: torch.Tensor,
        previous_embed: torch.Tensor,
        slot: Optional[int] = None,
    ) -> torch.Tensor:
        combined = torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(previous_embed.to(hidden.dtype)),
            ),
            dim=-1,
        )
        gate_up, _ = self.gate_up_proj(combined)
        low, _ = self.down_proj(self.act(gate_up))
        if self.slot_scale is not None:
            if slot is None:
                raise ValueError("LogitCorrection with slot_scale requires slot")
            low = low * self.slot_scale[slot].to(low.dtype)
        return low

    def forward(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        previous_embed: torch.Tensor,
        slot: Optional[int] = None,
        *,
        gather_delta: bool = False,
        inplace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        low = self.project_low(hidden, previous_embed, slot=slot)
        delta, _ = self.out_proj(low)
        if (
            gather_delta
            and self.out_proj.tp_group is not None
            and self.out_proj.tp_group.world_size > 1
        ):
            delta = self.out_proj.tp_group.all_gather(delta, dim=-1)
        delta = delta.to(logits.dtype)
        corrected = (
            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta
        )
        return corrected, low


class HYV4DFlyConfidenceHead(nn.Module):
    """Per-position acceptance predictor: one logit per draft slot."""

    def __init__(self, input_size: int):
        super().__init__()
        self.proj = nn.Linear(input_size, 1)

    def forward(
        self, hidden: torch.Tensor, lc_low: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if lc_low is not None:
            hidden = torch.cat((hidden, lc_low.to(hidden.dtype)), dim=-1)
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float()


def _lm_head_shard_range(lm_head: nn.Module) -> tuple[int, int]:
    if isinstance(lm_head, ColumnParallelLinear):
        part = lm_head.output_size_per_partition
        return get_parallel().tp_rank * part, part
    shard = lm_head.shard_indices
    return shard.org_vocab_start_index, shard.num_org_elements


def _use_fp32_draft_lm_head(spec: HYV4DFlySpec) -> bool:
    if spec.enable_lm_head_fp32 is not None:
        return spec.enable_lm_head_fp32
    return not spec.has_own_lm_head


class DFlyDraftModel(nn.Module):
    """Both drafts fuse the anchor, decode the block, then correct each
    slot using the embedding of the preceding proposal."""

    hidden_correction: Optional[HYV4DFlyHiddenCorrection]
    logit_correction: Optional[HYV4DFlyLogitCorrection]
    confidence_head: Optional[HYV4DFlyConfidenceHead]
    confidence_head_with_lc: bool = False

    def _embed_block(self, input_ids, target_hidden, width):
        hidden = self.embed_tokens(input_ids.reshape(-1))
        blocks = hidden.view(-1, width, hidden.shape[-1])
        blocks = self.mtp_fusion(blocks, target_hidden)
        hidden = blocks.reshape(-1, hidden.shape[-1])
        return hidden, BumpAllocator(
            buffer_size=2 * len(self.layers), dtype=torch.float32, device=hidden.device
        )

    def compute_confidence(
        self, slot_hidden: torch.Tensor, lc_low: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.confidence_head is None:
            raise RuntimeError("DFly confidence_head is disabled")
        if self.confidence_head_with_lc:
            if lc_low is None:
                raise ValueError("confidence_head_with_lc=True requires lc_low")
        else:
            lc_low = None
        return torch.sigmoid(self.confidence_head(slot_hidden, lc_low))

    @staticmethod
    def _project_lm_head_shard(
        hidden_states: torch.Tensor, *, lm_head: nn.Module, spec: HYV4DFlySpec
    ) -> torch.Tensor:
        use_fp32 = _use_fp32_draft_lm_head(spec)
        if isinstance(lm_head, ColumnParallelLinear):
            if isinstance(lm_head.quant_method, CompressedTensorsLinearMethod) or (
                getattr(lm_head, "scheme", None) is not None
            ):
                logits, _ = lm_head(hidden_states)
                return logits.float() if use_fp32 else logits
            weight = lm_head.weight
        else:
            _, part = _lm_head_shard_range(lm_head)
            quant_method = getattr(lm_head, "quant_method", None)
            if should_apply_lm_head_quant_method(lm_head, quant_method):
                logits = quant_method.apply(lm_head, hidden_states)[:, :part]
                return logits.float() if use_fp32 else logits
            weight = lm_head.weight[:part]

        if use_fp32:
            if (
                hidden_states.is_cuda
                and hidden_states.dtype == weight.dtype == torch.bfloat16
            ):
                return hidden_states.float() @ weight.float().T
            return hidden_states.float() @ weight.float().T
        return torch.matmul(hidden_states.to(weight.dtype), weight.T)

    @classmethod
    def _project_lm_head_full(
        cls,
        hidden_states: torch.Tensor,
        *,
        lm_head: nn.Module,
        spec: HYV4DFlySpec,
        vocab_size: int,
    ) -> torch.Tensor:
        tp_group = get_parallel().tp_group
        if isinstance(lm_head, ColumnParallelLinear) or tp_group.world_size == 1:
            local = cls._project_lm_head_shard(
                hidden_states, lm_head=lm_head, spec=spec
            )
            return (
                local
                if tp_group.world_size == 1
                else tp_group.all_gather(local, dim=-1)[:, :vocab_size]
            )
        # Padded ParallelLMHead gather when vocab_size is not 64-aligned.
        use_fp32 = _use_fp32_draft_lm_head(spec)
        quant_method = getattr(lm_head, "quant_method", None)
        if should_apply_lm_head_quant_method(lm_head, quant_method):
            padded = quant_method.apply(lm_head, hidden_states)
            if use_fp32:
                padded = padded.float()
        elif use_fp32:
            if (
                hidden_states.is_cuda
                and hidden_states.dtype == lm_head.weight.dtype == torch.bfloat16
            ):
                padded = hidden_states.float() @ lm_head.weight.float().T
            else:
                padded = hidden_states.float() @ lm_head.weight.float().T
        else:
            padded = torch.matmul(
                hidden_states.to(lm_head.weight.dtype), lm_head.weight.T
            )
        return tp_group.all_gather(padded, dim=-1)[:, :vocab_size]

    @staticmethod
    def _argmax_vocab_shard(
        local_logits: torch.Tensor, *, lm_head: nn.Module
    ) -> torch.Tensor:
        vocab_start, part = _lm_head_shard_range(lm_head)
        tp_group = get_parallel().tp_group
        local_max, local_arg = local_logits[:, :part].max(dim=-1)
        local_ids = local_arg + vocab_start
        if tp_group.world_size == 1:
            return local_ids
        maxes = tp_group.all_gather(local_max.contiguous()[None], dim=0)
        ids = tp_group.all_gather(local_ids.contiguous()[None], dim=0)
        # argmax keeps the lowest rank on ties, i.e. the lowest vocab id.
        return ids.gather(0, maxes.argmax(dim=0, keepdim=True))[0]

    def _propose_drafts(
        self,
        hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        *,
        spec: HYV4DFlySpec,
        lm_head: nn.Module,
        vocab_size: int,
        confidence_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs = hidden.shape[0]
        slot_offset = 0 if spec.sample_from_anchor else 1
        num_steps = spec.num_speculative_tokens
        previous = bonus_tokens.to(torch.int64)
        drafts = []

        if self.logit_correction is not None:
            step_hiddens = (
                hidden[:, slot_offset : slot_offset + num_steps]
                .transpose(0, 1)
                .contiguous()
            )
            tp_size = get_parallel().tp_size
            tp_rank = get_parallel().tp_rank
            vocab_start, part_vocab = _lm_head_shard_range(lm_head)
            lc_part = self.logit_correction.out_proj.output_size_per_partition
            local_vocab_aligned = tp_size == 1 or (
                vocab_start == tp_rank * lc_part and part_vocab == lc_part
            )
            if local_vocab_aligned:
                base_logits = self._project_lm_head_shard(
                    step_hiddens.reshape(num_steps * bs, -1),
                    lm_head=lm_head,
                    spec=spec,
                ).view(num_steps, bs, -1)
                for step in range(num_steps):
                    slot_hidden = step_hiddens[step]
                    corrected, lc_low = self.logit_correction(
                        base_logits[step],
                        slot_hidden,
                        self.embed_tokens(previous),
                        slot=step,
                        gather_delta=False,
                        inplace=True,
                    )
                    if confidence_out is not None and self.confidence_head is not None:
                        confidence_out[:bs, step] = self.compute_confidence(
                            slot_hidden, lc_low
                        )
                    previous = self._argmax_vocab_shard(corrected, lm_head=lm_head)
                    drafts.append(previous)
            else:
                base_logits = self._project_lm_head_full(
                    step_hiddens.reshape(num_steps * bs, -1),
                    lm_head=lm_head,
                    spec=spec,
                    vocab_size=vocab_size,
                ).view(num_steps, bs, -1)
                for step in range(num_steps):
                    slot_hidden = step_hiddens[step]
                    corrected, lc_low = self.logit_correction(
                        base_logits[step],
                        slot_hidden,
                        self.embed_tokens(previous),
                        slot=step,
                        gather_delta=True,
                        inplace=True,
                    )
                    if confidence_out is not None and self.confidence_head is not None:
                        confidence_out[:bs, step] = self.compute_confidence(
                            slot_hidden, lc_low
                        )
                    previous = corrected.argmax(dim=-1)
                    drafts.append(previous)
            return torch.stack(drafts, dim=1)

        for step in range(num_steps):
            slot_hidden = hidden[:, slot_offset + step]
            corrected = (
                self.hidden_correction(slot_hidden, self.embed_tokens(previous))
                if self.hidden_correction is not None
                else slot_hidden
            )
            if confidence_out is not None and self.confidence_head is not None:
                confidence_out[:bs, step] = self.compute_confidence(corrected, None)
            local_logits = self._project_lm_head_shard(
                corrected, lm_head=lm_head, spec=spec
            )
            previous = self._argmax_vocab_shard(local_logits, lm_head=lm_head)
            drafts.append(previous)
        return torch.stack(drafts, dim=1)
