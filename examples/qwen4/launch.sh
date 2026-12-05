#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
plugin_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
adapter_dir="${HCU_ADAPTER_SRC:?Set HCU_ADAPTER_SRC to the tested adapter checkout with its runtime installed}"
sglang_dir="${SGLANG_SRC:?Set SGLANG_SRC to the official SGLang checkout}"
MODEL="${QWEN4_MODEL_PATH:?Set QWEN4_MODEL_PATH to the local checkpoint}"
cache_dir="${QWEN4_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/qwen4-hcu}"
mkdir -p "$cache_dir/triton" "$cache_dir/tvm-ffi"
tp=${1:?TP size}
port=${2:?port}
mode=${3:?Use mtp or no_mtp}
shift 3
case "$mode" in
  mtp|no_mtp) ;;
  *) printf 'Expected mtp or no_mtp, got %s\n' "$mode" >&2; exit 2 ;;
esac
export PYTHONPATH="$adapter_dir:$sglang_dir/python:$plugin_dir"
export SGLANG_PLUGINS=hcu PYTHONDONTWRITEBYTECODE=1 HCU_SLIMQUANT=0
export SGLANG_USE_AITER=${SGLANG_USE_AITER:-0}
export SGLANG_ROCM_USE_AITER_MOE=${SGLANG_ROCM_USE_AITER_MOE:-1}
export SGLANG_USE_MARLIN_W16A16_MOE=0
export SGLANG_HCU_JIT_OVERLAY=1
export HCU_PLUGIN_CUSTOM_ALL_REDUCE_BACKEND=${HCU_PLUGIN_CUSTOM_ALL_REDUCE_BACKEND:-aiter}
export SGLANG_USE_FUSED_TOPK_SOFTMAX=${SGLANG_USE_FUSED_TOPK_SOFTMAX:-1}
export SGLANG_QWEN4_PREFILL_QSA_IMPL=${SGLANG_QWEN4_PREFILL_QSA_IMPL:-native-paged}
export SGLANG_HCU_QSA_DECODE_IMPL=${SGLANG_HCU_QSA_DECODE_IMPL:-native-paged}
export SGLANG_HCU_QSA_PREFILL_KEY_SPAN=4096 SGLANG_HCU_QSA_PREFILL_LOGITS_MIB=512
export SGLANG_HCU_QSA_PREFILL_MQA_IMPL=${SGLANG_HCU_QSA_PREFILL_MQA_IMPL:-lightop}
export LIGHTOP_MQA_LOGITS_BETA=1
export SGLANG_HCU_QSA_TRITON_DECODE_MQA=${SGLANG_HCU_QSA_TRITON_DECODE_MQA:-0}
export SGLANG_QWEN4_LIGHTOP_PREFILL_TOP512=${SGLANG_QWEN4_LIGHTOP_PREFILL_TOP512:-0}
export SGLANG_QWEN4_HC_COMBINE_NORM=${SGLANG_QWEN4_HC_COMBINE_NORM:-0}
export TRITON_CACHE_DIR="$cache_dir/triton" TVM_FFI_CACHE_DIR="$cache_dir/tvm-ffi"
spec=()
if [[ "$mode" == mtp ]]; then
  spec=(--speculative-algorithm NEXTN --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5)
fi
exec sglang serve "${spec[@]}" --model-path "$MODEL" --served-model-name qwen4-35b-a3b --tp "$tp"  --trust-remote-code --chat-template "$MODEL/tokenizer-compat/chat_template.jinja"  --reasoning-parser auto --tool-call-parser auto --no-ple-offload-embedding  --host 127.0.0.1 --port "$port" --context-length 8192 --kv-cache-dtype "${QWEN4_KV_DTYPE:-fp8_e5m2}"  --mem-fraction-static "${QWEN4_MEM_FRACTION:-0.60}" --cuda-graph-max-bs-decode 16  --cuda-graph-backend-prefill disabled --max-running-requests 16  --decode-log-interval 16 "$@"
