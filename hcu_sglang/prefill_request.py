# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations
from typing import TYPE_CHECKING, Dict, Mapping, Optional
from sglang.srt.managers import schedule_batch as N
from sglang.srt.mem_cache.storage_prefetch import StagedPrefetchPlan as _LegacyStagedPrefetchPlan
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from hcu_sglang.utils.detection import is_hcu, use_qwen4_kv_storage

import copy
import hashlib
import weakref
from array import array

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.disaggregation.base.conn import BaseKVSender
from sglang.srt.disaggregation.kv_events import (
    _encode_bidir_extra_key,
    _escape_causal_extra_key,
)
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.kv_hints import KvHintsEnvelope
from sglang.srt.managers.req import (
    LOAD_BACK_REFUSAL_LIMIT,
    ReqKvInfo,
    ReqLogprob,
)
from sglang.srt.managers.req_types import (
    BaseFinishReason,
    MultimodalDataItem,
    MultimodalInputs,
    get_return_hidden_states_mode,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, TreeLock
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.sampling.sampling_mask import SamplingMaskRows
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher
from sglang.srt.utils.weight_versions import (
    WeightVersionEvent,
    WeightVersionSpans,
)

if TYPE_CHECKING:  # the two states upstream's schedule_batch imports for typing only
    from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import UocrReqState
    from sglang.srt.sampling.custom_logit_processor import PageGuardState


_LEGACY_PLAN = [_LegacyStagedPrefetchPlan]


class Req(N.Req):
    def __init__(
        self,
        rid: str,
        origin_input_text: str,
        origin_input_ids: N.array[int],
        sampling_params: SamplingParams,
        return_logprob: bool = False,
        top_logprobs_num: int = 0,
        dllm_config: N.Optional[DllmConfig] = None,
        token_ids_logprob: N.List[int] = None,
        return_sampling_mask: bool = False,
        sampling_logprobs_mode: SamplingLogprobsMode = "selected",
        return_flat_raw_top_logprobs: bool = False,
        stream: bool = False,
        origin_input_ids_unpadded: N.Optional[N.array[int]] = None,
        lora_id: N.Optional[str] = None,
        input_embeds: N.Optional[N.List[N.List[float]]] = None,
        positional_embed_overrides: N.Optional[PositionalEmbeds] = None,
        token_type_ids: N.List[int] = None,
        session: N.Optional[Session] = None,
        custom_logit_processor: N.Optional[str] = None,
        require_reasoning: bool = False,
        return_hidden_states: ReturnHiddenStatesMode = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        return_indexer_topk: bool = False,
        eos_token_ids: N.Optional[Set[int]] = None,
        bootstrap_host: N.Optional[str] = None,
        bootstrap_port: N.Optional[int] = None,
        bootstrap_room: N.Optional[int] = None,
        disagg_mode: N.Optional[DisaggregationMode] = None,
        routed_dp_rank: N.Optional[int] = None,
        disagg_prefill_dp_rank: N.Optional[int] = None,
        kv_hints: N.Optional[KvHintsEnvelope] = None,
        vocab_size: N.Optional[int] = None,
        priority: N.Optional[int] = None,
        metrics_collector: N.Optional[SchedulerMetricsCollector] = None,
        extra_key: N.Optional[str] = None,
        routing_key: N.Optional[str] = None,
        dimensions: N.Optional[int] = None,
        encoding_format: Optional[str] = None,
        http_worker_ipc: N.Optional[str] = None,
        time_stats: N.Optional[
            N.Union[APIServerReqTimeStats, DPControllerReqTimeStats]
        ] = None,
        return_pooled_hidden_states: bool = False,
        multi_item_delimiter_indices: N.Optional[N.List[int]] = None,
        token_indices_to_pool: N.Optional[N.List[int]] = None,
        decision_layout: N.Optional[N.List[int]] = None,
        session_id: N.Optional[str] = None,
        cache_salt: N.Optional[str] = None,
        filler_seed: N.Optional[int] = None,
        *,
        bidir_prefix_len: int = -1,
    ):
        # Input and output info
        self.rid = rid
        self.cache_request_handle = CacheRequestHandle(rid=rid, attempt_id=0)
        self.origin_input_ids = origin_input_ids
        self.origin_input_ids_unpadded = (
            origin_input_ids_unpadded
            if origin_input_ids_unpadded
            else self.origin_input_ids
        )  # Before image padding
        # Each decode stage's output ids. Append-only by contract:
        # refresh_fill_ids infers how many output tokens are already in
        # full_untruncated_fill_ids from lengths alone, so in-place rewrites
        # that preserve length would silently corrupt fill_ids.
        self.output_ids = N.array("q")
        # Full untruncated sequence: origin + output (+ DLLM mask block).
        # Kept in sync by refresh_fill_ids; admission only updates
        # extend_end, never mutates this array's length.
        self.full_untruncated_fill_ids = N.array("q")
        # This round extends fill ids [prefix_len, extend_end).
        self.extend_end: N.Optional[int] = None
        self.dllm_initialized: bool = False

        self.session = session
        # SessionParams.share_history, unless the turn left its session's key
        # namespace (settled at match).
        self.shares_history = False
        # A sessionless request (a fork) whose ids start with a streaming
        # session's context it did not send.
        self.inherits_session_context = False
        # media added by this turn, excluding the session's borrowed history
        self._session_mm_items: N.List[MultimodalDataItem] = []
        self.session_id = session_id
        # Used by the session radix cache to reject registration after a close/reopen.
        self.session_generation: N.Optional[int] = None
        self.input_embeds = input_embeds
        self.positional_embed_overrides = positional_embed_overrides
        self.multi_item_delimiter_indices = multi_item_delimiter_indices
        self.token_indices_to_pool = token_indices_to_pool
        self.bidir_prefix_len = bidir_prefix_len
        self.decision_layout = decision_layout

        # For req-level memory management
        self.kv = ReqKvInfo()

        # Full-KV-derived boundary whose SWA window should be inserted after
        # the current prefill pass.
        self.swa_branching_seqlen: N.Optional[int] = None

        # for cross-encoder model
        self.token_type_ids = token_type_ids

        # The index of the extend / decode batch
        self.extend_batch_idx = 0
        self.decode_batch_idx = 0

        # For multi-http worker
        self.http_worker_ipc = http_worker_ipc

        # Require reasoning for the request
        self.require_reasoning = require_reasoning

        # State indicating whether the reasoning phase has finished (only meaningful when require_reasoning is True)
        self._is_reasoning_over = False
        self.reasoning_tokens = 0
        self._think_end_matcher: N.Optional[TokenSequenceMatcher] = None
        self._think_end_match_len = 0
        self._think_start_match_len = 0

        # The request clips its limits in place; the incoming params stay as
        # received, since pipeline stages relay them onward.
        sampling_params = copy.copy(sampling_params)
        # Only custom logit processors read "__req__", and the reference is weak
        # so the request still dies by refcount.
        if custom_logit_processor is not None and isinstance(
            sampling_params.custom_params, dict
        ):
            sampling_params.custom_params = sampling_params.custom_params | {
                "__req__": weakref.proxy(self)
            }
        self.sampling_params = sampling_params
        # Seed this row samples with in a seeded batch when it has no sampling_seed.
        self.filler_seed = filler_seed
        # Index in the sampling params pool's PenaltyStatePool, held while the
        # request uses a penalty; a retraction keeps it.
        self.penalty_index: Optional[int] = None
        self.custom_logit_processor = custom_logit_processor
        # Running page count of DeepseekOCRNoRepeatNGramLogitProcessor's page guard.
        self.page_guard_state: Optional[PageGuardState] = None
        # Unlimited-OCR v2 split-document window state; None for other requests.
        self.uocr_doc: Optional[UocrReqState] = None
        self.return_hidden_states = return_hidden_states
        self.return_hidden_states_mode = get_return_hidden_states_mode(
            return_hidden_states
        )

        # Extra key for caller-defined request classification.
        if lora_id is not None:
            extra_key = (
                extra_key or ""
            ) + lora_id  # lora_id is concatenated to the extra key

        if bidir_prefix_len >= 0:
            # State KV depends on the whole state block, so states never share radix nodes.
            state_hash = hashlib.sha256(
                array("q", origin_input_ids[:bidir_prefix_len]).tobytes()
            ).hexdigest()
            extra_key = _encode_bidir_extra_key(
                state_hash=state_hash, caller_key=extra_key
            )
        else:
            extra_key = _escape_causal_extra_key(extra_key)

        self.extra_key = extra_key
        self._user_cache_salt = cache_salt or None
        self.mm_cache_proof: Optional[MediaCacheProof] = None
        self.media_prefix_enabled = False
        self.media_prefix_identity = EMPTY_MEDIA_PREFIX
        self.lora_id = lora_id
        self.routing_key = routing_key

        # Lazy extra buffer + spec: False when the finishing verify wrote the
        # keep slot or had no plan, so the keep slot may not hold the state at
        # mamba_last_track_seqlen and the radix insert is skipped.
        self.mamba_lazy_checkpoint: bool = True

        # Check finish
        self.tokenizer = None
        self.finished_reason: N.Optional[BaseFinishReason] = None
        # finished position (in output_ids), used when checking stop conditions with speculative decoding
        self.finished_len = None
        # With ignore_eos: the finished_len its first stop token would have set. Reported, never trimmed.
        self.ignored_stop_token_len: Optional[int] = None
        # Whether this request has finished output
        self.finished_output = None
        # Set by exit_ledger (CI only).
        self.exit_via: Optional[str] = None
        self.send_via: Optional[str] = None
        # Owned by Scheduler.defer_response until its completion is retired.
        self.defer_output = False
        # If we want to abort the request in the middle of the event loop,
        # call request_finish instead of finish_outside_step.
        # Note: We should never set finished_reason in the middle, the req will get filtered and never respond
        self.to_finish: N.Optional[BaseFinishReason] = None

        # External KV abort cleanup state. Each action is independently
        # retryable so a request can move between scheduler queues without
        # losing progress when an asynchronous cleanup step fails.
        self.external_kv_abort_requested = False
        self.external_kv_pending_chunk_cleared = False
        self.external_kv_linker_released = False
        self.external_kv_sender_abort_requested = False
        self.external_kv_metadata_released = False
        self.external_kv_cache_released = False
        self.external_kv_finish_state_applied = False
        self.external_kv_response_sent = False
        self.external_kv_abort_response_via_chunked = False
        self.external_kv_cleanup_done = False
        self.external_kv_cleanup_steps = {}
        self.stream = stream
        self.eos_token_ids = eos_token_ids
        self.vocab_size = vocab_size
        self.priority = priority

        # For multimodal inputs
        self.multimodal_inputs: N.Optional[MultimodalInputs] = None
        # Raw client ids are not range-checked and may hold sentinel ids without media.
        self.bind_multimodal_cache_namespace()
        # Pre-computed multimodal prompt token counts; populated on the prefill
        # node and transferred to decode via the metadata buffer in disagg (PD) mode.
        self.mm_image_tokens: int = 0
        self.mm_audio_tokens: int = 0
        self.mm_video_tokens: int = 0
        self.mm_token_counts_ready: bool = False

        # Prefix info
        # Tokens [0, prefix_len) are already in the row, or, before allocation,
        # on the path to last_node; the next extend starts at prefix_len.
        self.prefix_len: int = 0
        # TODO(ispobock): rename to last_device_node
        self.last_node: N.Any = None
        self.last_host_node: N.Any = None
        self.best_match_node: N.Any = None
        # Per-component host hit lengths split off from host_hit_length:
        self.host_hit_length = 0
        # Host-hit tokens per window sub-pool.
        self.matched_window_host_hit_lengths: Mapping[str, int] = {}
        self.mamba_host_hit_length = 0
        # See LOAD_BACK_REFUSAL_LIMIT; a load or a retraction starts it over.
        self.load_back_refusals = 0
        # PP external linker: the prefix PP0 found restorable on every stage,
        # which later stages reuse instead of probing the store. None outside PP.
        self.external_cache_hit_length: Optional[int] = None
        self.pp_external_boundary_frozen = False
        # Where the part of that prefix PP0 found in the store starts, or None.
        self.external_cache_store_start: Optional[int] = None
        # Prefix end whose load verdict the PP ring still owes this request.
        self.pp_linker_verdict_end = 0
        self.pp_linker_verdict_pending = False
        # The branching point seqlen to track mamba state. If set, given by prefix
        # match, it will be the tracked seqlen in the ping pong buffer for the
        # right prefill pass.
        self.mamba_branching_seqlen: N.Optional[int] = None
        # Total cached prefix length (on-device prefix_len + host_hit_length),
        # capped at the max allowed prefix. Set during prefix matching at schedule
        # time and used to estimate uncached tokens / sort by longest prefix for
        # load reporting.
        self.num_matched_prefix_tokens = 0
        # Prefix end restorable from the external store, looked up once for ranking.
        self.external_hit_end: Optional[int] = None
        # gamma-Ada step clock when a sort pass first saw it (tp or pp > 1); kept on retraction.
        self.uniboost_first_seen_step: Optional[int] = None
        # Tokens loaded from storage backend (L3) during prefetch for this request
        self.storage_hit_length = 0
        self.storage_hit_start: N.Optional[int] = None
        # FULL host-hit tokens actually spliced to device by init_load_back at
        # admission; less than host_hit_length when the load-back was declined
        # or the staged splice dropped (that shortfall is re-prefilled).
        self.host_loaded_length = 0
        # Absolute external-cache hit boundary shared by PP0; None outside PP.
        self.external_cache_hit_length: N.Optional[int] = None
        # Buffer-mode host memory is transport staging, not an L2 cache tier.
        self.host_hit_is_storage = False
        self.storage_prefetch_retry_attempts = 0
        self.staged_prefetch_plan: N.Optional[StagedPrefetchPlan] = None
        # The tree lock this request holds; None while it runs on a session
        # slot's record or holds no lock.
        self.lock: N.Optional[TreeLock] = None
        # Device/host prefix used to plan the latest L3 lookup. Admission uses
        # it to detect newly exposed storage demand after queue-time eviction.
        self.storage_prefetch_last_match_len: N.Optional[int] = None
        # Logical-page KV sharding: rotation base of the chain this request
        # extends (owner of position-page P is (base + P) % shard_size).
        # Refreshed at every sharded alloc — read through last_node, or drawn
        # least-full for a new chain — and consumed by the radix insert to
        # stamp new tree nodes. Allocation itself must NOT read it back when
        # a tree node is available (the checkpoint dedup rebind
        # would make it stale); the only allocation-time reader is the
        # radix-disabled fallback, which keeps no nodes past the root and has
        # no rebind.
        self.kv_rotation_base: N.Optional[int] = None

        # The launched steps carrying this request whose results are not
        # processed yet.
        self.inflight_steps = 0

        # For retraction
        self.is_retracted = False
        # Indicates if the req has ever been retracted.
        self.retracted_stain = False

        self.weight_version_events: N.List[WeightVersionEvent] = []
        self.prefill_weight_versions: Optional[WeightVersionSpans] = None

        # Incremental streamining
        self.send_token_offset: int = 0
        # Whether the DetokenizeHeader went out, so the detokenizer holds its state.
        self.detokenize_header_sent = False
        # TODO (Byron): send_output_token_logprobs_offset and send_token_offset can be different in disaggregation mode
        # because the decode server does not have the first output token logprobs
        self.send_output_token_logprobs_offset: int = 0

        # Logprobs (arguments)
        self.return_logprob = return_logprob
        # Start index to compute logprob from.
        self.logprob_start_len = 0
        self.logprob = ReqLogprob(
            top_logprobs_num=top_logprobs_num,
            token_ids_logprob=token_ids_logprob,
        )
        self.return_sampling_mask = return_sampling_mask
        self.sampling_logprobs_mode = sampling_logprobs_mode
        self.return_flat_raw_top_logprobs = return_flat_raw_top_logprobs

        # Logprobs (return values)
        # True means the input logprob has been already sent to detokenizer.
        self.input_logprob_sent: bool = False
        # Temporary holder to store input_token_logprobs.
        self.input_token_logprobs: N.Optional[N.List[N.Tuple[int]]] = None
        self.temp_input_top_logprobs_val: N.Optional[N.List[N.torch.Tensor]] = None
        self.temp_input_top_logprobs_idx: N.Optional[N.List[int]] = None
        self.temp_input_top_logprobs_weights: N.Optional[N.List] = None
        self.temp_input_token_ids_logprobs_val: N.Optional[N.List[float]] = None
        self.temp_input_token_ids_logprobs_idx: N.Optional[N.List[int]] = None

        if return_logprob:
            # shape: (bs, 1)
            self.logprob.output_token_logprobs_val = []
            self.logprob.output_token_logprobs_idx = []
            # shape: (bs, k)
            self.logprob.output_top_logprobs_val = []
            self.logprob.output_top_logprobs_idx = []
            # Can contain either lists or GPU tensors (delayed copy optimization for prefill-only scoring)
            self.logprob.output_token_ids_logprobs_val = []
            self.logprob.output_token_ids_logprobs_idx = []
        self.sampling_mask_rows: N.Optional[SamplingMaskRows] = (
            SamplingMaskRows() if return_sampling_mask else None
        )
        self.hidden_states: N.List[N.List[float]] = []
        self.hidden_states_tensor = None  # Note: use tensor instead of list to transfer hidden_states when PD + MTP
        self.output_topk_p = None
        self.output_topk_index = None
        self.output_dsa_topk_indices = None

        # capture routed experts
        self.return_routed_experts = return_routed_experts
        self.routed_experts_start_len = routed_experts_start_len
        self.routed_experts: N.Optional[N.torch.Tensor] = (
            None  # cpu tensor: shape (seqlen, topk)
        )

        self.return_indexer_topk = return_indexer_topk
        self.indexer_topk: N.Optional[N.torch.Tensor] = (
            None  # cpu tensor: shape (seqlen, num_indexer_layers, index_topk)
        )
        # Customized info
        self.customized_info: N.Optional[Dict[str, N.List[N.Any]]] = None

        # Embedding (return values)
        self.embedding = None

        # Constrained decoding
        self.grammar_key: N.Optional[N.Tuple[str, str]] = None
        self.grammar: N.Optional[N.Union[BaseGrammarObject, Future[BaseGrammarObject]]] = (
            None
        )
        self.grammar_wait_ct = 0
        # GLM compile may overlap PD bootstrap/KV transfer, but must finish
        # before this request enters a prebuilt batch.

        # The number of cached tokens that were already cached in the KV cache
        self.cached_tokens = 0
        self.already_computed = 0

        # Detailed breakdown of cached tokens by source (for HiCache)
        self.cached_tokens_device = 0  # Tokens from device cache (GPU)
        self.cached_tokens_host = 0  # Tokens from host cache (CPU memory)
        self.cached_tokens_storage = 0  # Tokens from L3 storage backend
        self._cache_breakdown_computed = (
            False  # Track if breakdown was already computed
        )

        # Per-request count of verification forward passes.
        self.spec_verify_ct = 0

        # Per-request count of accepted draft tokens (excludes the bonus token).
        self.spec_num_correct_drafts = 0

        self.spec_num_block_accept_tokens = 0

        self.spec_num_cap_tokens = 0

        # Acceptance histogram for speculative decoding.
        # List index = number of accepted tokens in a step, List value = count of steps with that many accepted tokens.
        # Example: histogram[0] = 5 means 5 steps with 0 accepted tokens, histogram[3] = 10 means 10 steps with 3 accepted tokens.
        self.spec_correct_drafts_histogram: N.List[int] = []

        self.spec_cap_lens_histogram: N.List[int] = []

        # The number of times this request has been retracted / preempted.
        self.retraction_count = 0
        self.retraction_mb_id = None

        # The retraction_count of the last RequestOutputStats sent; None before
        # the first output.
        self.request_stats_retraction_count: Optional[int] = None

        # For observability
        self.metrics_collector = metrics_collector
        if time_stats is not None:
            self.time_stats = SchedulerReqTimeStats.new_from_obj(time_stats)
        else:
            self.time_stats = SchedulerReqTimeStats(disagg_mode=disagg_mode)
        self.time_stats.set_metrics_collector(metrics_collector)
        self.time_stats.set_scheduler_recv_time()
        self.has_log_time_stats: bool = False

        # For disaggregation
        self.bootstrap_host: str = bootstrap_host
        self.bootstrap_port: N.Optional[int] = bootstrap_port
        self.bootstrap_room: N.Optional[int] = bootstrap_room
        # Prefix excluded from linker offload, in raw tokens before bigram/page alignment.
        self.linker_offload_skip_prefix_len = 0
        # Override embeds give KV that the token ids alone do not determine.
        self.skip_radix_cache_insert = (
            bootstrap_host == FAKE_BOOTSTRAP_HOST
            or positional_embed_overrides is not None
        )
        # Set when the request's in-flight forward ran on KV that never landed:
        # that forward's output is dropped and the request finishes with it.
        self.discard_output_reason: N.Optional[N.FINISH_ABORT] = None
        self.disagg_kv_sender: N.Optional[BaseKVSender] = None

        self.routed_dp_rank: N.Optional[int] = routed_dp_rank
        self.disagg_prefill_dp_rank: N.Optional[int] = disagg_prefill_dp_rank
        # Orchestrator KV hints, forwarded to the HiCache storage backends.
        self.kv_hints: N.Optional[KvHintsEnvelope] = kv_hints

        # the start index of the sent kv cache
        # We want to send it chunk by chunk for chunked prefill.
        # After every chunk forward, we do the following:
        # kv_send(req.input_ids[req.start_send_idx:req.extend_end])
        # start_send_idx = req.extend_end
        self.start_send_idx: int = 0

        # For overlap schedule, we delay the kv transfer until `process_batch_result_disagg_prefill` rather than `process_prefill_chunk` in non-overlap
        # This is because kv is not ready in `process_prefill_chunk`.
        # We use `end_send_idx` to store the end index of the kv cache to send.
        self.end_send_idx: int = -1
        # Decode-side cached-prefix length; base of the staging chunk grid
        # (start_send_idx starts here but advances with every send).
        # None until bootstrap pops it off the sender: the prefill bootstrap
        # treats None as "not resolved yet", so a 0 here silently pins every
        # request's decode prefix to 0.
        self.disagg_decode_prefix_len: N.Optional[int] = None
        # At-rest device-resident prefix end, snapshotted on the request's
        # first prefill batch; the cached-prefix early-send never goes past it.
        self.early_send_prefix_end: N.Optional[int] = None
        # Upper bound on radix prefix reuse for DSpark PD-hidden requests.
        # Set at bootstrap to the decode-committed prefix; see
        # _compute_max_prefix_len.
        self.pd_hidden_max_prefix_len: N.Optional[int] = None
        self.metadata_buffer_index: int = -1
        self.expected_kv_checksum: int = 0
        # Used in overlap sequence to signal that an optimistic request should
        # abort chunking. Set in create_sender, consumed in process_batch_result.
        self.pending_bootstrap = False
        # Its last KV send is with the KV manager, queued when decode's transfer
        # info arrives.
        self.kv_sent_on_transfer_info = False
        # Number of optimistic prefill forward passes started. preserved across retracts.
        self.prefill_attempt_count = 0

        # For Matryoshka embeddings
        self.dimensions = dimensions
        self.encoding_format = encoding_format

        # Beam search overlay: leader and internal members share one BeamGroup.
        self.beam_group = None

        # Whether to return pooled hidden states (pre-head transformer output)
        self.return_pooled_hidden_states = return_pooled_hidden_states
        self.pooled_hidden_state = None

        # For diffusion LLM
        self.init_diffusion_llm(dllm_config)

        # For hisparse
        self.hisparse_staging = False

        # Snapshot of the scheduler prefill-token counter taken at waiting_queue entry; used by HRRN aging.
        self.arrival_processed_tokens: int = 0




    def get_mm_token_counts(self) -> Tuple[int, int, int]:
        """Return per-modality prompt counts, scanning media at most once."""
        if not self.mm_token_counts_ready and self.multimodal_inputs is not None:
            (
                self.mm_image_tokens,
                self.mm_audio_tokens,
                self.mm_video_tokens,
            ) = self.multimodal_inputs.compute_mm_token_counts()
            self.mm_token_counts_ready = True
        return self.mm_image_tokens, self.mm_audio_tokens, self.mm_video_tokens




    def inherit_mm_token_counts(self, other: Req) -> None:
        """Reuse counts from the request whose media history is shared."""
        (
            self.mm_image_tokens,
            self.mm_audio_tokens,
            self.mm_video_tokens,
        ) = other.get_mm_token_counts()
        self.mm_token_counts_ready = True




    def extend_image_inputs(self, image_inputs, *, cache_page_size: int = 0):
        if self.mm_token_counts_ready:
            image_tokens, audio_tokens, video_tokens = (
                image_inputs.compute_mm_token_counts()
            )
            self.mm_image_tokens += image_tokens
            self.mm_audio_tokens += audio_tokens
            self.mm_video_tokens += video_tokens
        if self.session is not None:
            self._extend_session_image_inputs(image_inputs)
        elif self.inherits_session_context:
            self._append_mm_after_context(image_inputs)
        elif self.multimodal_inputs is None:
            self.multimodal_inputs = image_inputs
        else:
            self.multimodal_inputs.merge(image_inputs)
        self.bind_multimodal_cache_namespace(cache_page_size=cache_page_size)




    def init_next_round_input(
        self,
        tree_cache: N.Optional[BasePrefixCache] = None,
        cow_mamba: N.Optional[bool] = None,
        *,
        defer_cow_slot: bool = False,
    ):
        if self.is_dllm():
            self._init_fill_ids_for_dllm()
        else:
            self.refresh_fill_ids()

        input_len = len(self.full_untruncated_fill_ids)

        # Streaming sessions reuse committed KV from the session slot, so
        # custom logprob_start_len is not supported — override to -1.
        if (
            self.session is not None
            and self.session.streaming
            and self.return_logprob
            and self.logprob_start_len >= 0
        ):
            N.logger.warning(
                "logprob_start_len=%d is not supported for streaming sessions "
                "and will be ignored (rid=%s). Only new-token logprobs are returned.",
                self.logprob_start_len,
                self.rid,
            )
            self.logprob_start_len = -1

        # Pass the full array with a raw-token cap (limit) instead of slicing,
        # avoiding an O(context) copy per prefill-batch build.
        token_ids_to_match = self.full_untruncated_fill_ids
        key_limit: N.Optional[int] = self._compute_max_prefix_len(input_len)

        # PP0 owns the canonical external-cache boundary. Apply it only while
        # admitting the request; cache insertion performs its own rematch and
        # must be allowed to see KV computed after that original boundary.
        if (
            tree_cache is not None
            and self.external_cache_hit_length is not None
            and getattr(tree_cache, "linker", None) is not None
            and getattr(tree_cache, "pp_size", 1) > 1
        ):
            capped = min(input_len, self.external_cache_hit_length)
            key_limit = capped if key_limit is None else min(key_limit, capped)

        # Disable prefix caching when embed overrides are present: same token IDs
        # with different override vectors must not share cached KV values. A
        # request whose host load-back keeps being refused recomputes instead.
        if (
            self.positional_embed_overrides is not None
            or self.load_back_refusals >= LOAD_BACK_REFUSAL_LIMIT
        ):
            token_ids_to_match = N.array("q")
            key_limit = None

        if tree_cache is not None:
            if cow_mamba is None:
                cow_mamba = tree_cache.supports_mamba()
            match_result = match_kv_cache(
                self,
                tree_cache,
                token_ids_to_match,
                cow_mamba=cow_mamba,
                defer_cow_slot=defer_cow_slot,
                max_prefix_len=key_limit,
            )
            self.mamba_branching_seqlen = match_result.mamba_branching_seqlen
            if match_result.cache_protected_len is None:
                self.kv.protect_prefix(self.prefix_len)

            if self.is_dllm():
                self._update_block_offset_for_dllm()

        if self.is_dllm():
            self.determine_dllm_phase()

        if (
            self.is_retracted
            and self.multimodal_inputs is not None
            and self.multimodal_inputs.mrope_positions is not None
        ):
            from sglang.srt.managers.mm_utils import (
                extend_mrope_positions_for_retracted_request,
            )

            self.multimodal_inputs.mrope_positions = (
                extend_mrope_positions_for_retracted_request(
                    self.multimodal_inputs.mrope_positions, len(self.output_ids)
                )
            )




    def _compute_max_prefix_len(self, input_len: int) -> int:
        # NOTE: the matched length is at most 1 less than the input length to enable logprob computation
        max_prefix_len = input_len - 1
        if (
            self.dllm_config is not None
            and self.dllm_config.requires_separate_context_encoding
        ):
            max_prefix_len = min(max_prefix_len, self.dllm_block_offset)
        if self.return_logprob and self.logprob_start_len >= 0:
            max_prefix_len = min(max_prefix_len, self.logprob_start_len)
        # DSpark PD ships hidden states for [decode prefix, end). A reused
        # prefix is never forwarded, so it yields no hidden rows; matching past
        # the decode-committed prefix would leave holes that abort the transfer.
        if self.pd_hidden_max_prefix_len is not None:
            max_prefix_len = min(max_prefix_len, self.pd_hidden_max_prefix_len)
        if self.bidir_prefix_len >= 0:
            # Question tokens attend to each other; only the state block is reusable.
            max_prefix_len = min(max_prefix_len, self.bidir_prefix_len)
        if self.is_dllm():
            # Appended masks and a partial prompt/output block are not reusable
            # KV: bidirectional attention depends on the rest of that block.
            # Bound the lookup by real tokens, even if another cached prompt
            # happens to contain the same token IDs as our synthetic masks.
            block_size = self.dllm_config.block_size
            committed_len = len(self.origin_input_ids) + len(self.output_ids)
            max_prefix_len = min(max_prefix_len, committed_len)
            max_prefix_len = max_prefix_len // block_size * block_size
        return max(max_prefix_len, 0)




    @property
    def auxiliary_swa_host_hit_length(self) -> int:
        plan = self.staged_prefetch_plan
        if isinstance(plan, _LEGACY_PLAN[0]):
            return 0
        auxiliary_swa = getattr(ComponentType, "AUXILIARY_SWA", None)
        if auxiliary_swa is None:
            # SGLang v1.0.0 names window slots dynamically; the plan's per-window host hits
            # (window_host_hit_lengths, read by needs_host_load_back) carry the auxiliary window.
            return 0
        return plan.window_tokens(auxiliary_swa) if plan is not None else 0

    def needs_host_load_back(self) -> bool:
        """Whether any cache layer has a host hit that needs L2 H2D load_back."""
        return (
            self.host_hit_length > 0
            or any(self.window_host_hit_lengths.values())
            or self.mamba_host_hit_length > 0
            or self.auxiliary_swa_host_hit_length > 0
        )


def register_hooks():
    if not is_hcu():
        return
    # Qwen4 KV storage mode (#304) runs the host's own request path.
    if use_qwen4_kv_storage() or N.Req.__module__ == "sglang.srt.managers.req":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("sglang.srt.managers.schedule_batch.Req", Req, HookType.REPLACE)
