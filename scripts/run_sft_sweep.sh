#!/usr/bin/env bash
# Step 1 broad post-training (SFT/instruct) evaluation sweep runner.
#
# Runs a single model + decoding mode across the Step 1 sweep stages:
#   - euroeval_chat : multi-ifeval-fo, multi-bfcl-fo, ragtruth-fo,
#                     zebra-puzzles-easy-fo, zebra-puzzles-hard-fo, foqa, fone
#   - completion    : MultiBLiMP-fo, Global PIQA, SIB-200 7-shot (base regressions)
#   - chat_probes   : SIB-200 0-shot chat, Global PIQA 0-shot chat, GSM-Symbolic chat
#   - translation   : FLORES-200 & BOUQuET (EN->FO sent + para)
#   - english       : English IFEval + GSM8K (optional retention check)
#
# Usage:
#   MODEL_PATH=Qwen/Qwen3.5-9B MODE=non_thinking_greedy OUTPUT_DIR=./outputs/sft-sweep/qwen35-9b-nt-greedy \
#     bash scripts/run_sft_sweep.sh
#
# Key environment overrides:
#   STAGES="euroeval_chat completion translation"
#   EUROEVAL_BIN=/path/to/patched/euroeval
#   ENABLE_THINKING=0|1          # default: 0
#   TEMPERATURE=0.0              # default: 0.0 (greedy)
#   MAX_MODEL_LEN=40960          # set >= 40960 for 32K thinking-budget probes
#   LANGUAGE_MODEL_ONLY=1        # set for Qwen3.5 / Gemma 4
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to a local HF checkpoint or Hub model ID}"
MODE="${MODE:-non_thinking_greedy}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/sft-sweep/$(basename "$MODEL_PATH")-${MODE}}"
STAGES="${STAGES:-euroeval_chat completion}"

SEED="${SEED:-4242}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
TP_SIZE="${TP_SIZE:-1}"
ENABLE_THINKING="${ENABLE_THINKING:-0}"
TEMPERATURE="${TEMPERATURE:-0.0}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"

LMEVAL_PYTHON="${LMEVAL_PYTHON:-python3}"
EUROEVAL_BIN="${EUROEVAL_BIN:-euroeval}"
export LITELLM_LOCAL_MODEL_COST_MAP="${LITELLM_LOCAL_MODEL_COST_MAP:-True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p "$OUTPUT_DIR"

stage_euroeval_chat() {
  local out="${OUTPUT_DIR}/euroeval-chat"
  mkdir -p "$out"
  echo "=== [euroeval_chat] Running 0-shot instruct tasks (${MODEL_PATH}, mode=${MODE}) ==="
  (
    cd "$out"
    "$EUROEVAL_BIN" \
      --model "$MODEL_PATH" \
      --generative-type instruction_tuned \
      --zero-shot \
      --evaluate-val-split \
      --num-iterations 10 \
      --max-context-length "$MAX_MODEL_LEN" \
      --debug \
      --raise-errors \
      --no-progress-bar \
      --cache-dir "${out}/euroeval-cache" \
      --dataset multi-bfcl-fo \
      --dataset ragtruth-fo \
      --dataset zebra-puzzles-easy-fo \
      --dataset zebra-puzzles-hard-fo \
      --dataset foqa \
      --dataset fone

    "$EUROEVAL_BIN" \
      --model "$MODEL_PATH" \
      --generative-type instruction_tuned \
      --zero-shot \
      --evaluate-test-split \
      --num-iterations 10 \
      --max-context-length "$MAX_MODEL_LEN" \
      --debug \
      --raise-errors \
      --no-progress-bar \
      --cache-dir "${out}/euroeval-cache" \
      --dataset multi-ifeval-fo
  )
}

stage_completion() {
  echo "=== [completion] Running base-suite log-likelihood regressions (public + sib200) ==="
  MODEL_PATH="$MODEL_PATH" \
  OUTPUT_DIR="${OUTPUT_DIR}/completion-regressions" \
  STAGES="public sib200" \
  MAX_MODEL_LEN="$MAX_MODEL_LEN" \
  GPU_MEM_UTIL="$GPU_MEM_UTIL" \
  TP_SIZE="$TP_SIZE" \
  LANGUAGE_MODEL_ONLY="$LANGUAGE_MODEL_ONLY" \
    bash "${REPO_ROOT}/scripts/run_pretraining_eval.sh"
}

stage_english() {
  local out="${OUTPUT_DIR}/english-retention"
  mkdir -p "$out"
  local extra=""
  [[ "$LANGUAGE_MODEL_ONLY" == "1" ]] && extra=",language_model_only=True"
  local model_args="pretrained=${MODEL_PATH},dtype=bfloat16,tensor_parallel_size=${TP_SIZE},gpu_memory_utilization=${GPU_MEM_UTIL},max_model_len=${MAX_MODEL_LEN},seed=${SEED}${extra}"
  echo "=== [english] Running English IFEval + GSM8K (chat 0-shot) ==="
  "$LMEVAL_PYTHON" -m lm_eval \
    --model vllm \
    --model_args "$model_args" \
    --tasks "ifeval,gsm8k_cot" \
    --apply_chat_template \
    --batch_size auto \
    --seed "$SEED" \
    --output_path "$out" \
    --log_samples
}

for stage in $STAGES; do
  case "$stage" in
    euroeval_chat) stage_euroeval_chat ;;
    completion)    stage_completion ;;
    english)       stage_english ;;
    *)
      echo "Unknown stage: $stage (expected subset of: euroeval_chat completion english)" >&2
      exit 2
      ;;
  esac
done

echo "=== Completed SFT sweep stages (${STAGES}) for ${MODEL_PATH} (${MODE}) -> ${OUTPUT_DIR} ==="
