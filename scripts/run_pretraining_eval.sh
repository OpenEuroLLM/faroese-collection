#!/usr/bin/env bash
# Unified one-shot runner for the full Faroese base/CPT pretraining eval suite.
#
# Runs all 7 components in a single invocation and writes a consolidated
# `${OUTPUT_DIR}/summary.json`:
#   1. public   — MultiBLiMP-fo + Global PIQA (parallel & nonparallel) [lm-eval, 0-shot]
#   2. sib200   — SIB-200 Faroese [lm-eval, 7-shot balanced]
#   3. gsm      — GSM-Symbolic Faroese (100 orig + 2,000 synth) [lm-eval, 8-shot CoT]
#   4. flores   — FLORES-200 EN<->FO (1,012 devtest) [lm-eval, 5-shot, corpus chrF]
#   5. bouquet  — BOUQuET EN->FO dev (504 sent + 120 para) [vLLM, 5-shot, chrF & chrF++]
#   6. bpb      — FP32 UTF-8 BPB on FLORES-200 FO (256 sents) + optional HOLDOUT_JSONL
#   7. euroeval — FoQA (gen) + FoSent, Semantic Relations, Metaphors (candidate loglikelihood)
#
# Usage:
#   MODEL_PATH=/path/to/hf-model OUTPUT_DIR=./outputs/my-model \
#     bash scripts/run_pretraining_eval.sh
#
# Optional filters:
#   STAGES="public sib200 gsm flores bouquet bpb euroeval"   # default: all 7
#   SKIP_COMPLETED=1                                         # default: skip stages with .done/<stage>.ok (set FORCE_RERUN=1 to redo)
#   CONTINUE_ON_ERROR=1                                      # default: run remaining stages & write partial summary.json on error
#   STAGE_RETRIES=2                                          # default: retry failed stages once before recording failure
#   SIB200_PROFILE=sib200-7shot-v2                           # default: 5-prompt native Faroese MCF
#   SIB200_INCLUDE_CF=0                                      # set 1 to also run 5-prompt CF diagnostic
#   GSM_PROFILE=gsm-symbolic-cot-8shot-v2                    # default: native-reviewed v2
#   SUITE_CONFIG=configs/base-cpt-suite-v3.json              # default: v3 manifest
#   HOLDOUT_JSONL=/path/to/hplt4_holdout.jsonl               # pre-reconstructed HPLT4 holdout
#   HPLT4_SHARDS_DIR=/path/to/hplt4/fao_Latn                 # or local HPLT4 shards to reconstruct from
#   RECONSTRUCT_HPLT4=1                                      # or auto-download + reconstruct HPLT4 holdout
#   LANGUAGE_MODEL_ONLY=1                                    # set for Qwen3.5 / Gemma 4
#   EUROEVAL_BACKEND=vllm                                    # "vllm" (in-process) or "api"
#   API_BASE=http://127.0.0.1:8000/v1                        # used when EUROEVAL_BACKEND=api
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to a local HF checkpoint or Hub model ID}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/$(basename "$MODEL_PATH")}"
STAGES="${STAGES:-public sib200 gsm flores bouquet bpb euroeval}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
STAGE_RETRIES="${STAGE_RETRIES:-2}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-15}"
SIB200_PROFILE="${SIB200_PROFILE:-sib200-7shot-v2}"
SIB200_STYLE="${SIB200_STYLE:-mcf}"            # "mcf" (default), "cf" (small-model proxy), or "both"
SIB200_INCLUDE_CF="${SIB200_INCLUDE_CF:-0}"
PUBLIC_TASKS="${PUBLIC_TASKS:-global_piqa_parallel_cloze_fao_latn,global_piqa_nonparallel_cloze_fao_latn,multiblimp_fao}"
EUROEVAL_DATASETS="${EUROEVAL_DATASETS:-foqa fosent faroese-semantic-relations faroese-metaphorical-explanations}"
GSM_PROFILE="${GSM_PROFILE:-gsm-symbolic-cot-8shot-v2}"
SUITE_CONFIG="${SUITE_CONFIG:-${REPO_ROOT}/configs/base-cpt-suite-v3.json}"

SEED="${SEED:-4242}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
TP_SIZE="${TP_SIZE:-1}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
HOLDOUT_JSONL="${HOLDOUT_JSONL:-}"
HPLT4_SHARDS_DIR="${HPLT4_SHARDS_DIR:-}"
RECONSTRUCT_HPLT4="${RECONSTRUCT_HPLT4:-0}"

# Environment executables (override if EuroEval / lm-eval / PyTorch live in separate venvs)
LMEVAL_PYTHON="${LMEVAL_PYTHON:-python3}"
BOUQUET_PYTHON="${BOUQUET_PYTHON:-$LMEVAL_PYTHON}"
BPB_PYTHON="${BPB_PYTHON:-$LMEVAL_PYTHON}"
EUROEVAL_BIN="${EUROEVAL_BIN:-euroeval}"
EUROEVAL_BACKEND="${EUROEVAL_BACKEND:-vllm}"   # "vllm" (default) or "api"
API_BASE="${API_BASE:-}"
API_KEY="${API_KEY:-local}"
MODEL_ID="${MODEL_ID:-$(basename "$MODEL_PATH")}"
MODEL_VOCAB_SIZE="${MODEL_VOCAB_SIZE:-}"
MODEL_PARAMETERS="${MODEL_PARAMETERS:-}"
BOUQUET_DIR="${BOUQUET_DIR:-}"
export LITELLM_LOCAL_MODEL_COST_MAP="${LITELLM_LOCAL_MODEL_COST_MAP:-True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ "$LANGUAGE_MODEL_ONLY" == "1" && "$EXTRA_VLLM_ARGS" != *"language_model_only"* ]]; then
  EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS},language_model_only=True"
fi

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

stage_public() {
  run_lmeval_profile \
    "public-harness-v2" \
    "${REPO_ROOT}/configs/public-harness-v2" \
    "$PUBLIC_TASKS" \
    0 \
    "${REPO_ROOT}/configs/public-harness-v2/tasks"
}

stage_sib200() {
  local profile_dir="${REPO_ROOT}/configs/${SIB200_PROFILE}"
  local mcf_tasks cf_tasks tasks profile_file
  profile_file="profile.json"
  mcf_tasks="$("$LMEVAL_PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(",".join(t["task"] for t in p["tasks"]))' "${profile_dir}/profile.json")"
  cf_tasks=""
  if [[ -f "${profile_dir}/profile-cf.json" ]]; then
    cf_tasks="$("$LMEVAL_PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(",".join(t["task"] for t in p["tasks"]))' "${profile_dir}/profile-cf.json")"
  fi
  if [[ "$SIB200_STYLE" == "cf" && -n "$cf_tasks" ]]; then
    tasks="$cf_tasks"
    profile_file="profile-cf.json"
  elif [[ ( "$SIB200_STYLE" == "both" || "$SIB200_INCLUDE_CF" == "1" ) && -n "$cf_tasks" ]]; then
    tasks="${mcf_tasks},${cf_tasks}"
  else
    tasks="$mcf_tasks"
  fi
  local out="${OUTPUT_DIR}/${SIB200_PROFILE}"
  mkdir -p "$out"
  echo "=== [${SIB200_PROFILE}] Context audit (${profile_file}) ==="
  "$LMEVAL_PYTHON" "${REPO_ROOT}/scripts/audit_context.py" \
    --profile "${profile_dir}/${profile_file}" \
    --tasks "${profile_dir}/tasks" \
    --model "$MODEL_PATH" \
    --context-limit "$MAX_MODEL_LEN" \
    --output "${out}/context-audit.json"
  echo "=== [${SIB200_PROFILE}] Running lm-eval (${tasks}, 7-shot) ==="
  "$LMEVAL_PYTHON" -m lm_eval \
    --model vllm \
    --model_args "$MODEL_ARGS" \
    --tasks "$tasks" \
    --num_fewshot 7 \
    --include_path "${profile_dir}/tasks" \
    --batch_size auto \
    --seed "$SEED" \
    --output_path "$out" \
    --log_samples
}

stage_gsm() {
  local out="${OUTPUT_DIR}/${GSM_PROFILE}"
  mkdir -p "$out"
  if (( MAX_MODEL_LEN <= 2048 )); then
    echo "=== [gsm] Skipping: MAX_MODEL_LEN=${MAX_MODEL_LEN} cannot fit 8-shot prompt + 1,024 gen cap (recording CTX) ==="
    echo "context_limit=${MAX_MODEL_LEN}" > "${out}/CTX"
    return 0
  fi
  run_lmeval_profile \
    "$GSM_PROFILE" \
    "${REPO_ROOT}/configs/${GSM_PROFILE}" \
    "gsm_symbolic_fao_orig_cot,gsm_symbolic_fao_synth_cot" \
    8 \
    "${REPO_ROOT}/configs/${GSM_PROFILE}/tasks"
}

stage_flores() {
  run_lmeval_profile \
    "flores200-reference-v1" \
    "${REPO_ROOT}/configs/flores200-reference-v1" \
    "reference_flores200_eng_Latn_fao_Latn,reference_flores200_fao_Latn_eng_Latn" \
    5 \
    "${REPO_ROOT}/configs/flores200-reference-v1"
}

stage_bouquet() {
  local out="${OUTPUT_DIR}/bouquet"
  mkdir -p "$out"
  local extra_flags=()
  if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
    extra_flags+=(--language-model-only)
  fi
  if [[ -n "$BOUQUET_DIR" ]]; then
    extra_flags+=(--bouquet-dir "$BOUQUET_DIR")
  fi
  echo "=== [bouquet] Running 5-shot BOUQuET EN->FO dev (sentence + paragraph) ==="
  "$BOUQUET_PYTHON" "${REPO_ROOT}/scripts/run_bouquet.py" \
    --model "$MODEL_PATH" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --tensor-parallel-size "$TP_SIZE" \
    --seed "$SEED" \
    "${extra_flags[@]}" \
    --output "${out}/scores.json"
}

stage_bpb() {
  local out="${OUTPUT_DIR}/bpb"
  mkdir -p "$out"
  echo "=== [bpb] Scoring FP32 UTF-8 BPB on FLORES-200 FO (frozen 256-sentence index) ==="
  "$BPB_PYTHON" "${REPO_ROOT}/scripts/score_bpb.py" \
    --model "$MODEL_PATH" \
    --flores-index "${REPO_ROOT}/configs/bpb-holdouts/flores-fo-lm-v1-index.json" \
    --max-length 2048 \
    --stride 256 \
    --output "${out}/flores_bpb.json"

  local holdout_path="$HOLDOUT_JSONL"
  if [[ -z "$holdout_path" && ( -n "$HPLT4_SHARDS_DIR" || "$RECONSTRUCT_HPLT4" == "1" ) ]]; then
    echo "=== [bpb] Reconstructing frozen HPLT4 FO holdout (3,103 docs) from zero-text index ==="
    local recon_args=(--dataset hplt4 --output-dir "${out}/reconstructed")
    if [[ -n "$HPLT4_SHARDS_DIR" ]]; then
      recon_args+=(--hplt4-dir "$HPLT4_SHARDS_DIR" --no-download)
    fi
    "$BPB_PYTHON" "${REPO_ROOT}/scripts/reconstruct_bpb_holdouts.py" "${recon_args[@]}"
    holdout_path="${out}/reconstructed/hplt4-fo-lm-v1/documents.jsonl"
  fi

  if [[ -n "$holdout_path" ]]; then
    echo "=== [bpb] Scoring FP32 UTF-8 BPB on HPLT4 holdout: ${holdout_path} ==="
    "$BPB_PYTHON" "${REPO_ROOT}/scripts/score_bpb.py" \
      --model "$MODEL_PATH" \
      --input-jsonl "$holdout_path" \
      --max-length 2048 \
      --stride 256 \
      --output "${out}/holdout_bpb.json"
  fi
}

stage_euroeval() {
  local out="${OUTPUT_DIR}/euroeval-fork-v5-rstrip"
  mkdir -p "$out"
  echo "=== [euroeval] Running 4 base tasks (FoQA gen + 3 candidate-loglikelihood classifiers) ==="

  local backend_args=()
  local model_arg="$MODEL_PATH"
  local server_pid=""

  if [[ "$EUROEVAL_BACKEND" == "api" ]]; then
    model_arg="$MODEL_ID"
    if [[ -z "$MODEL_VOCAB_SIZE" && -f "${MODEL_PATH}/config.json" ]]; then
      MODEL_VOCAB_SIZE="$("$LMEVAL_PYTHON" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get("vocab_size") or c.get("text_config",{}).get("vocab_size") or "")' "${MODEL_PATH}/config.json")"
    fi
    if [[ -z "$API_BASE" ]]; then
      local port="${VLLM_PORT:-31080}"
      API_BASE="http://127.0.0.1:${port}/v1"
      local srv_extra=()
      [[ "$LANGUAGE_MODEL_ONLY" == "1" ]] && srv_extra+=(--language-model-only)
      echo "=== [euroeval] Starting temporary local vLLM server on ${API_BASE} ==="
      "$LMEVAL_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" --served-model-name "$MODEL_ID" \
        --host 127.0.0.1 --port "$port" --dtype bfloat16 \
        --tensor-parallel-size "$TP_SIZE" --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --max-model-len "$MAX_MODEL_LEN" --seed "$SEED" \
        "${srv_extra[@]}" > "${out}/vllm-server.log" 2>&1 &
      server_pid=$!
      trap '[[ -n "$server_pid" ]] && kill "$server_pid" 2>/dev/null || true' EXIT
      local ready=0
      for _ in $(seq 1 180); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
          echo "vLLM server exited prematurely; see ${out}/vllm-server.log" >&2
          tail -n 40 "${out}/vllm-server.log" >&2 || true
          exit 1
        fi
        if curl --silent --fail "${API_BASE}/models" >/dev/null; then
          ready=1
          break
        fi
        sleep 3
      done
      if [[ "$ready" != "1" ]]; then
        echo "Timed out waiting for vLLM server at ${API_BASE}" >&2
        exit 1
      fi
    fi
    backend_args=(--api-base "$API_BASE" --api-key "$API_KEY" --device cpu)
    [[ -n "$MODEL_VOCAB_SIZE" ]] && backend_args+=(--vocabulary-size "$MODEL_VOCAB_SIZE")
    [[ -n "$MODEL_PARAMETERS" ]] && backend_args+=(--num-parameters "$MODEL_PARAMETERS")
  fi

  local ee_dataset_args=()
  for ds in $EUROEVAL_DATASETS; do
    ee_dataset_args+=(--dataset "$ds")
  done

  (
    cd "$out"
    "$EUROEVAL_BIN" \
      --model "$model_arg" \
      "${backend_args[@]}" \
      --generative-type base \
      --use-candidate-loglikelihood \
      --few-shot \
      --evaluate-val-split \
      --num-iterations 10 \
      --max-context-length "$MAX_MODEL_LEN" \
      --debug \
      --raise-errors \
      --no-progress-bar \
      --cache-dir "${out}/euroeval-cache" \
      "${ee_dataset_args[@]}"
  )

  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    trap - EXIT
  fi
}

mkdir -p "$OUTPUT_DIR" "${OUTPUT_DIR}/.done"
FAILED_STAGES=()

run_stage_with_retry() {
  local stage="$1"
  local fn="$2"
  local marker="${OUTPUT_DIR}/.done/${stage}.ok"

  if [[ "$SKIP_COMPLETED" == "1" && "$FORCE_RERUN" != "1" && -f "$marker" ]]; then
    echo "=== [${stage}] Already completed (${marker}); skipping (set FORCE_RERUN=1 to re-run) ==="
    return 0
  fi

  local attempt=1
  local rc=0
  while (( attempt <= STAGE_RETRIES )); do
    set +e
    ( "$fn" )
    rc=$?
    set -e
    if (( rc == 0 )); then
      date -u +%FT%TZ > "$marker"
      return 0
    fi
    echo "=== [${stage}] Attempt ${attempt}/${STAGE_RETRIES} failed (exit ${rc}) ===" >&2
    if (( attempt < STAGE_RETRIES )); then
      echo "=== [${stage}] Retrying in ${RETRY_DELAY_SECONDS}s... ===" >&2
      sleep "$RETRY_DELAY_SECONDS"
    fi
    attempt=$((attempt + 1))
  done

  FAILED_STAGES+=("$stage")
  printf '%s\t%s\texit=%s\n' "$(date -u +%FT%TZ)" "$stage" "$rc" >> "${OUTPUT_DIR}/failed_stages.log"
  if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
    exit "$rc"
  fi
  echo "=== [${stage}] Continuing remaining stages (CONTINUE_ON_ERROR=1) ===" >&2
  return 0
}

for stage in $STAGES; do
  case "$stage" in
    public)   run_stage_with_retry "$stage" stage_public ;;
    sib200)   run_stage_with_retry "$stage" stage_sib200 ;;
    gsm)      run_stage_with_retry "$stage" stage_gsm ;;
    flores)   run_stage_with_retry "$stage" stage_flores ;;
    bouquet)  run_stage_with_retry "$stage" stage_bouquet ;;
    bpb)      run_stage_with_retry "$stage" stage_bpb ;;
    euroeval) run_stage_with_retry "$stage" stage_euroeval ;;
    *)
      echo "Unknown stage: $stage (expected subset of: public sib200 gsm flores bouquet bpb euroeval)" >&2
      exit 2
      ;;
  esac
done

"$LMEVAL_PYTHON" "${REPO_ROOT}/scripts/summarize_run.py" \
  --output-dir "$OUTPUT_DIR" \
  --suite "$SUITE_CONFIG" \
  --model-id "$MODEL_ID" \
  --label "${RUN_LABEL:-$(basename "$OUTPUT_DIR")}" \
  ${EXPERIMENT_CONFIG:+--experiment "$EXPERIMENT_CONFIG"} \
  ${HF_UPLOAD_REPO:+--hf-repo "$HF_UPLOAD_REPO"} \
  ${HF_UPLOAD_BRANCH:+--hf-revision "$HF_UPLOAD_BRANCH"}

if (( ${#FAILED_STAGES[@]} > 0 )); then
  echo "" >&2
  echo "WARNING: ${#FAILED_STAGES[@]} stage(s) failed: ${FAILED_STAGES[*]}" >&2
  echo "Partial summary written to ${OUTPUT_DIR}/summary.json" >&2
  echo "Re-run failed stage(s) only with: STAGES=\"${FAILED_STAGES[*]}\" bash scripts/run_pretraining_eval.sh" >&2
  exit 1
fi

if [[ -n "${HF_UPLOAD_REPO:-}" && -n "${HF_UPLOAD_BRANCH:-}" && -d "$MODEL_PATH" ]]; then
  echo "=== [hf-upload] Archiving ${MODEL_PATH} + summary.json -> ${HF_UPLOAD_REPO}@${HF_UPLOAD_BRANCH} ==="
  HF_UP_PY="${HF_UPLOAD_PYTHON:-python3}"
  HF_UP_ARGS=(
    --repo "$HF_UPLOAD_REPO"
    --branch "$HF_UPLOAD_BRANCH"
    --path "$MODEL_PATH"
    --eval-summary "${OUTPUT_DIR}/summary.json"
  )
  [[ "${HF_PROMOTE_MAIN:-0}" == "1" ]] && HF_UP_ARGS+=(--promote-main)
  if ! HF_XET_HIGH_PERFORMANCE=1 env -u HF_HUB_OFFLINE "$HF_UP_PY" "${REPO_ROOT}/scripts/upload_hf_ablation.py" "${HF_UP_ARGS[@]}"; then
    echo "WARNING: Optional Hugging Face archive upload failed; evaluation summary is still saved at ${OUTPUT_DIR}/summary.json" >&2
  fi
fi
