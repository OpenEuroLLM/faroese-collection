#!/usr/bin/env bash
# Reference runner for the Faroese base-model / CPT evaluation suite.
#
# Captures the exact commands, pinned revisions, seeds, and task profiles used
# in our TensorWave evaluations. Adapt MODEL_PATH, OUTPUT_DIR, and optional
# EXTRA_VLLM_ARGS (e.g., ",language_model_only=True" for multimodal-backbone
# models like Qwen3.5 / Gemma 4) to your local environment.
#
# Usage:
#   MODEL_PATH=/path/to/hf-model OUTPUT_DIR=./outputs/my-model \
#     bash scripts/run_eval_suite.sh [all|public|sib200|gsm|flores|euroeval]
#
# Required environments:
#   - LumiOpen lm-evaluation-harness @ ae57daf4afdf10aa4f174c87f7d70b02682aae51
#     (with vLLM backend for `public`, `sib200`, `gsm`, `flores`)
#   - EuroEval fork (jonabur/EuroEval @ e0d1ebcc, or upstream once PR #10/#11
#     equivalents are merged) for `euroeval`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-all}"

: "${MODEL_PATH:?Set MODEL_PATH to a local HF checkpoint or Hub model ID}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/$(basename "$MODEL_PATH")}"
SEED="${SEED:-4242}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
TP_SIZE="${TP_SIZE:-1}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

# For EuroEval API mode (e.g., serving vLLM in a separate container/process):
API_BASE="${API_BASE:-http://127.0.0.1:8000/v1}"
API_KEY="${API_KEY:-local}"
MODEL_ID="${MODEL_ID:-$(basename "$MODEL_PATH")}"

LMEVAL_PYTHON="${LMEVAL_PYTHON:-python3}"
EUROEVAL_BIN="${EUROEVAL_BIN:-euroeval}"

MODEL_ARGS="pretrained=${MODEL_PATH},dtype=bfloat16,tensor_parallel_size=${TP_SIZE},gpu_memory_utilization=${GPU_MEM_UTIL},max_model_len=${MAX_MODEL_LEN},seed=${SEED}${EXTRA_VLLM_ARGS}"

mkdir -p "$OUTPUT_DIR"

run_lmeval_profile() {
  local name="$1"
  local profile_dir="$2"
  local tasks="$3"
  local num_fewshot="$4"
  local include_dir="$5"
  local out="${OUTPUT_DIR}/${name}"
  mkdir -p "$out"

  echo "=== [${name}] Context audit ==="
  "$LMEVAL_PYTHON" "${REPO_ROOT}/scripts/audit_context.py" \
    --profile "${profile_dir}/profile.json" \
    --tasks "$include_dir" \
    --model "$MODEL_PATH" \
    --context-limit "$MAX_MODEL_LEN" \
    --output "${out}/context-audit.json"

  echo "=== [${name}] Running lm-eval (${tasks}, ${num_fewshot}-shot) ==="
  "$LMEVAL_PYTHON" -m lm_eval \
    --model vllm \
    --model_args "$MODEL_ARGS" \
    --tasks "$tasks" \
    --num_fewshot "$num_fewshot" \
    --include_path "$include_dir" \
    --batch_size auto \
    --seed "$SEED" \
    --output_path "$out" \
    --log_samples
}

run_public() {
  run_lmeval_profile \
    "public-harness-v2" \
    "${REPO_ROOT}/configs/public-harness-v2" \
    "global_piqa_parallel_cloze_fao_latn,global_piqa_nonparallel_cloze_fao_latn,multiblimp_fao" \
    0 \
    "${REPO_ROOT}/configs/public-harness-v2/tasks"
}

run_sib200() {
  run_lmeval_profile \
    "sib200-7shot-v1" \
    "${REPO_ROOT}/configs/sib200-7shot-v1" \
    "sib200_fao_Latn_7shot" \
    7 \
    "${REPO_ROOT}/configs/sib200-7shot-v1/tasks"
}

run_gsm() {
  # Audited max combined length is ~2,356 tokens (8 shots + 1,024 gen cap);
  # skip/mark CTX for models with native context <= 2,048.
  run_lmeval_profile \
    "gsm-symbolic-cot-8shot-v1" \
    "${REPO_ROOT}/configs/gsm-symbolic-cot-8shot-v1" \
    "gsm_symbolic_fao_orig_cot,gsm_symbolic_fao_synth_cot" \
    8 \
    "${REPO_ROOT}/configs/gsm-symbolic-cot-8shot-v1/tasks"
}

run_flores() {
  run_lmeval_profile \
    "flores200-reference-v1" \
    "${REPO_ROOT}/configs/flores200-reference-v1" \
    "reference_flores200_eng_Latn_fao_Latn,reference_flores200_fao_Latn_eng_Latn" \
    5 \
    "${REPO_ROOT}/configs/flores200-reference-v1"
}

run_euroeval() {
  local out="${OUTPUT_DIR}/euroeval-fork-v5-rstrip"
  mkdir -p "$out"
  echo "=== [euroeval] Running 4 base tasks (FoQA gen + 3 candidate-loglikelihood classifiers) ==="
  # Expects an OpenAI-compatible vLLM server listening at API_BASE serving MODEL_ID,
  # OR omit --api-base/--api-key to use EuroEval's native in-process vLLM backend.
  (
    cd "$out"
    "$EUROEVAL_BIN" \
      --model "$MODEL_ID" \
      --api-base "$API_BASE" \
      --api-key "$API_KEY" \
      --generative-type base \
      --use-candidate-loglikelihood \
      --few-shot \
      --evaluate-val-split \
      --num-iterations 10 \
      --max-context-length "$MAX_MODEL_LEN" \
      --device cpu \
      --debug \
      --raise-errors \
      --no-progress-bar \
      --cache-dir "${out}/euroeval-cache" \
      --dataset foqa \
      --dataset fosent \
      --dataset faroese-semantic-relations \
      --dataset faroese-metaphorical-explanations
  )
}

case "$MODE" in
  public)   run_public ;;
  sib200)   run_sib200 ;;
  gsm)      run_gsm ;;
  flores)   run_flores ;;
  euroeval) run_euroeval ;;
  all)
    run_public
    run_sib200
    run_gsm
    run_flores
    run_euroeval
    echo ""
    echo "Done with lm-eval + EuroEval suites."
    echo "For BOUQuET EN->FO (504 dev sentences, 120 paragraphs), run native bouquet_eval"
    echo "with 5 fixed FLORES-train demos and 1,024 max output tokens (sentence-mean chrF++)."
    echo "For UTF-8 BPB, run scripts/score_bpb.py on your FLORES / holdout JSONL files."
    ;;
  *)
    echo "Unknown mode: $MODE (expected: all|public|sib200|gsm|flores|euroeval)" >&2
    exit 2
    ;;
esac
