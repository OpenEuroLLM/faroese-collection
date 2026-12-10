#!/usr/bin/env bash
# Fast standardized Faroese proxy-suite runner for small-model (0.4B-1B) data ablations.
#
# Runs only the 9 non-floor signal-bearing metrics defined in
# `configs/small-model-proxy-suite.json` (~6-8 min on 1 GPU for 0.4B-0.8B models):
#   Main 5-task average (`small_proxy_average`):
#     - MultiBLiMP-fo (acc)
#     - Global PIQA non-parallel (UTF-8 byte-norm acc)
#     - SIB-200 7-shot CF (5-prompt native Faroese mean acc)
#     - EuroEval FoSent (MCC x100, candidate log-likelihood)
#     - EuroEval FoQA (F1 %, free generation)
#   Companion translation & language modeling:
#     - FLORES-200 EN->FO & FO->EN (5-shot corpus chrF)
#     - FLORES-200 FO FP32 UTF-8 BPB (primary uncontaminated OOD LM metric)
#     - HPLT4 FO holdout FP32 UTF-8 BPB (optional; pass HOLDOUT_JSONL or RECONSTRUCT_HPLT4=1)
#
# Usage:
#   MODEL_PATH=openeurollm/lli-0.4b-10p-hplt3-fao-30bt \
#   OUTPUT_DIR=./outputs/lli-0.4b-10p-hplt3-fao-30bt \
#   RECONSTRUCT_HPLT4=1 \
#     bash scripts/run_small_model_eval.sh
#
# All `scripts/run_pretraining_eval.sh` overrides (LMEVAL_PYTHON, EUROEVAL_BIN,
# EUROEVAL_BACKEND, HOLDOUT_JSONL, MAX_MODEL_LEN, SKIP_COMPLETED, etc.) work identically.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export STAGES="${STAGES:-public sib200 flores bpb euroeval}"
export PUBLIC_TASKS="${PUBLIC_TASKS:-multiblimp_fao,global_piqa_nonparallel_cloze_fao_latn}"
export SIB200_PROFILE="${SIB200_PROFILE:-sib200-7shot-v2}"
export SIB200_STYLE="${SIB200_STYLE:-cf}"
export EUROEVAL_DATASETS="${EUROEVAL_DATASETS:-foqa fosent}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
export SUITE_CONFIG="${SUITE_CONFIG:-${REPO_ROOT}/configs/small-model-proxy-suite.json}"

exec bash "${REPO_ROOT}/scripts/run_pretraining_eval.sh" "$@"
