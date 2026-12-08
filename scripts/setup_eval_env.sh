#!/usr/bin/env bash
# Bootstrap reproducible Python environment(s) for scripts/run_pretraining_eval.sh.
#
# Installs the exact pinned evaluation frameworks referenced in
# configs/base-cpt-suite-v1.json:
#   - LumiOpen/lm-evaluation-harness @ ae57daf4afdf10aa4f174c87f7d70b02682aae51
#   - jonabur/EuroEval               @ e0d1ebcc7c7ff53fde513492e53f2fe00aa5f2da
# plus sacrebleu, datasets, zstandard, pyyaml, and transformers.
#
# Usage:
#   # Single venv (works on most CUDA hosts; add --install-vllm if vllm/torch aren't preinstalled)
#   bash scripts/setup_eval_env.sh --install-vllm
#
#   # Split venvs (recommended on HPC / ROCm clusters where vLLM lives in a container
#   # and EuroEval runs as a lightweight CPU client against --api-base)
#   bash scripts/setup_eval_env.sh --split-euroeval --system-site-packages
set -euo pipefail

LMEVAL_REPO="https://github.com/LumiOpen/lm-evaluation-harness.git"
LMEVAL_REV="ae57daf4afdf10aa4f174c87f7d70b02682aae51"
EUROEVAL_REPO="https://github.com/jonabur/EuroEval.git"
EUROEVAL_REV="e0d1ebcc7c7ff53fde513492e53f2fe00aa5f2da"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv-eval}"
EUROEVAL_VENV_DIR="${EUROEVAL_VENV_DIR:-.venv-euroeval}"
INSTALL_VLLM=0
SPLIT_EUROEVAL=0
SYSTEM_SITE_PACKAGES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)                 VENV_DIR="$2"; shift 2 ;;
    --euroeval-venv)        EUROEVAL_VENV_DIR="$2"; shift 2 ;;
    --python)               PYTHON_BIN="$2"; shift 2 ;;
    --install-vllm)         INSTALL_VLLM=1; shift ;;
    --split-euroeval)       SPLIT_EUROEVAL=1; shift ;;
    --system-site-packages) SYSTEM_SITE_PACKAGES=1; shift ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

create_venv() {
  local target="$1"
  local flags=()
  [[ "$SYSTEM_SITE_PACKAGES" == "1" ]] && flags+=(--system-site-packages)
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PYTHON_BIN" "${flags[@]}" "$target"
  else
    "$PYTHON_BIN" -m venv "${flags[@]}" "$target"
  fi
}

pip_install() {
  local venv="$1"
  shift
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${venv}/bin/python" "$@"
  else
    "${venv}/bin/python" -m pip install --upgrade "$@"
  fi
}

echo "=== Creating primary eval environment at ${VENV_DIR} ==="
create_venv "$VENV_DIR"

core_pkgs=(
  "git+${LMEVAL_REPO}@${LMEVAL_REV}"
  "datasets>=3.0,<5.0"
  "sacrebleu>=2.4"
  "zstandard>=0.22"
  "pyyaml>=6.0"
  "pyarrow>=15.0"
  "sentencepiece"
  "protobuf"
)

if [[ "$INSTALL_VLLM" == "1" ]]; then
  core_pkgs+=("vllm>=0.8")
fi

if [[ "$SPLIT_EUROEVAL" == "0" ]]; then
  core_pkgs+=("git+${EUROEVAL_REPO}@${EUROEVAL_REV}")
fi

pip_install "$VENV_DIR" "${core_pkgs[@]}"

if [[ "$SPLIT_EUROEVAL" == "1" ]]; then
  echo "=== Creating separate EuroEval client environment at ${EUROEVAL_VENV_DIR} ==="
  create_venv "$EUROEVAL_VENV_DIR"
  pip_install "$EUROEVAL_VENV_DIR" "git+${EUROEVAL_REPO}@${EUROEVAL_REV}"
fi

echo ""
echo "=== Setup complete ==="
echo "Run the full 7-stage Faroese base/CPT evaluation suite with:"
echo ""
if [[ "$SPLIT_EUROEVAL" == "1" ]]; then
  cat <<EOF
  LMEVAL_PYTHON=$(cd "$VENV_DIR" && pwd)/bin/python \\
  EUROEVAL_BIN=$(cd "$EUROEVAL_VENV_DIR" && pwd)/bin/euroeval \\
  EUROEVAL_BACKEND=api \\
  MODEL_PATH=/path/to/hf-checkpoint \\
  OUTPUT_DIR=./outputs/my-model \\
  RECONSTRUCT_HPLT4=1 \\
    bash scripts/run_pretraining_eval.sh
EOF
else
  cat <<EOF
  LMEVAL_PYTHON=$(cd "$VENV_DIR" && pwd)/bin/python \\
  EUROEVAL_BIN=$(cd "$VENV_DIR" && pwd)/bin/euroeval \\
  MODEL_PATH=/path/to/hf-checkpoint \\
  OUTPUT_DIR=./outputs/my-model \\
  RECONSTRUCT_HPLT4=1 \\
    bash scripts/run_pretraining_eval.sh
EOF
fi
