# Qwen4-35B-A3B on HCU

Use SGLang `v0.5.22` (`baa9befa3815`), this plugin, and the corresponding adapter `feat/qwen4` checkout. Prepare the HCU adapter runtime and its native libraries first. This recipe selects a local BF16 checkpoint with `tokenizer-compat/chat_template.jinja`, E5M2 KV and built-in NEXTN. The example uses the launch switches exercised for correctness; experimental HC, decode MQA and LightOp Top512 defaults here remain off.

```bash
export HCU_ADAPTER_SRC=/path/to/adapter-das
export SGLANG_SRC=/path/to/official-v0.5.22
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
HIP_VISIBLE_DEVICES=4,5,6,7 bash examples/qwen4/launch.sh 4 31914 mtp
# After stopping it, for TP8:
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash examples/qwen4/launch.sh 8 31918 mtp
```

In a separate shell with EvalScope 1.15.1, run the full default GSM8K main/test split. Keep the same published testcase cache and a different work-dir for each configuration. For the TP4 reference use `no_mtp` in the launcher, with all other switches unchanged.

```bash
evalscope eval --eval-type openai_api --model qwen4-35b-a3b \
  --api-url http://127.0.0.1:31914/v1 --api-key EMPTY_TOKEN \
  --datasets gsm8k --seed 42 --eval-batch-size 16 \
  --generation-config '{"max_tokens":4096,"temperature":0,"top_p":1,"seed":1234,"timeout":360}' \
  --dataset-dir ./gsm8k-data --work-dir ./gsm8k-tp4-mtp --no-timestamp
```

TP8 uses the URL with port 31918. Confirm both auto-detected parsers are `qwen4` and that each rank logs `ratio=4 rows=5 ring=8` for MTP. Save predictions and reviews, including finish reasons and differences paired by testcase. A valid result has 1,319 predictions and reviews, with any truncated items accounted for. For longer-context performance, rerun the same workloads with one candidate route enabled at a time; the GSM8K output check does not exercise all long-context kernels. The QSA long window here is limited to aggregated serving; PD keeps its legacy behavior.


## gfx936: verified TP8 + MTP recipe

Use the same launcher and flags shown above with `8 31918 mtp`; build the Adapter
extension for the target device:

```bash
cd "$HCU_ADAPTER_SRC"
AMDGPU_TARGETS=gfx936 MAX_JOBS=8 python3 setup_hip.py build_ext --inplace
```

The tested combination used SGLang `baa9befa3815`, Adapter `9a390a67d6c4` and
Plugin `010055ccf003` source, DTK 26.10, BF16 checkpoint and E5M2 KV. Keep AITER
W16A16 and AITER AllReduce enabled; both were observed in the TP8 service.
The tested route uses packed BF16 QSA for prefill. The native paged GQA fast
path requires a 12:1 Q/KV-head ratio; Qwen4 TP8 has 2:1 and uses its compatible
fallback. The gfx938-only QSA packed FP8 prefill, LightOp Top512, Triton decode
MQA and HC Combine + Norm routes are not part of this gfx936 recipe. The
adapter's BoltOps BF16 prefill MQA route passed direct gfx936 comparison.

With 4 NEXTN steps, top-k 1, and 5 draft rows, the service logged an 8-slot
pending ring and captured target verify, draft decode and draft extend graphs.
Prompts of 3,550 and 6,650 tokens returned the expected verification codes with
normal stop. GSM8K: **1,278/1,319 (96.89%)**, all requests stopped normally, no
request/scoring errors or missing answers. The ordered prompt/target fingerprint
matches the gfx938 run (1,283/1,319; a -0.38 pp difference). No optimization is
promoted based on this comparison; it is an accuracy and compatibility result,
not a controlled performance A/B.
