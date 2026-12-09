# Setup & Evaluation Workflow Guide

End-to-end guide for bootstrapping the evaluation environment, reconstructing shared-text BPB holdouts, running the unified base/CPT suite on a checkpoint, and dropping results in so charts, tables, and references update automatically.

---

## 1. Clone & Install the Pinned Evaluation Environment

```bash
git clone https://github.com/OpenEuroLLM/faroese-collection.git
cd faroese-collection
```

Bootstrap the exact pinned frameworks referenced by [`configs/base-cpt-suite-v3.json`](../configs/base-cpt-suite-v3.json) (`LumiOpen/lm-evaluation-harness@ae57daf4`, `jonabur/EuroEval@e0d1ebcc`, `sacrebleu`, `datasets`, `zstandard`, `pyyaml`, `pyarrow`):

```bash
# Option A: Single venv (standard CUDA GPU host; add --install-vllm if vLLM isn't preinstalled)
bash scripts/setup_eval_env.sh --install-vllm

# Option B: Split venvs (HPC / ROCm clusters where vLLM runs in a container and
# EuroEval runs as a lightweight CPU client against --api-base)
bash scripts/setup_eval_env.sh --split-euroeval --system-site-packages
```

**Hugging Face access note:** First-time downloads of gated `facebook/flores` and `facebook/bouquet` require an authenticated `HF_TOKEN` (with dataset access accepted on Hugging Face). Once cached under `HF_HOME`, runs work offline.

---

## 2. Reconstruct Shared-Text BPB Holdouts (Optional Pre-Step)

No raw corpus text is stored or redistributed in this repository. Both shared-text BPB holdouts reconstruct locally from zero-text index manifests in [`configs/bpb-holdouts/`](../configs/bpb-holdouts/) and verify every document's SHA-256 digest:

```bash
# Reconstruct both FLORES (256 sentences) and HPLT4 holdout (3,103 docs) from public sources
python scripts/reconstruct_bpb_holdouts.py --dataset all --output-dir data/bpb-holdouts

# Or reuse existing local HPLT4 clean fao_Latn *.jsonl.zst shards (no network download)
python scripts/reconstruct_bpb_holdouts.py \
  --dataset hplt4 \
  --hplt4-dir /path/to/hplt4/fao_Latn \
  --no-download \
  --output-dir data/bpb-holdouts
```

*(You can skip this manual step if you pass `RECONSTRUCT_HPLT4=1` or `HPLT4_SHARDS_DIR=/path/to/fao_Latn` directly to `scripts/run_pretraining_eval.sh`; FLORES BPB always loads directly from `configs/bpb-holdouts/flores-fo-lm-v1-index.json`.)*

---

## 3. Run the Unified Base/CPT Evaluation Suite

Run all 7 stages (all 16 canonical metrics in `base-cpt-suite-v3`) against any local Hugging Face checkpoint or Hub model ID:

```bash
LMEVAL_PYTHON=.venv-eval/bin/python \
EUROEVAL_BIN=.venv-eval/bin/euroeval \
MODEL_PATH=/path/to/hf-checkpoint \
MODEL_ID=org/my-model \
RUN_LABEL="My Model · 9B" \
OUTPUT_DIR=./outputs/my-model \
RECONSTRUCT_HPLT4=1 \
  bash scripts/run_pretraining_eval.sh
```

When finished, the script automatically invokes `scripts/summarize_run.py` and writes a standardized **`${OUTPUT_DIR}/summary.json`**.

### Common environment overrides

| Variable | Purpose |
|---|---|
| `STAGES="public sib200 gsm flores bouquet bpb euroeval"` | Run or resume any subset of the 7 stages |
| `SKIP_COMPLETED=1`, `FORCE_RERUN=0` | Auto-skip stages marked done in `${OUTPUT_DIR}/.done/` so reruns resume cleanly |
| `CONTINUE_ON_ERROR=1`, `STAGE_RETRIES=2` | Retry transient failures, run remaining stages, and still write partial `summary.json` on error |
| `HOLDOUT_JSONL=/path/to/hplt4-fo-lm-v1/documents.jsonl` | Point directly to an already-reconstructed HPLT4 holdout |
| `HPLT4_SHARDS_DIR=/path/to/fao_Latn` | Reconstruct HPLT4 holdout from local shards without downloading |
| `RECONSTRUCT_HPLT4=1` | Auto-download and reconstruct HPLT4 holdout inside `OUTPUT_DIR` |
| `BOUQUET_DIR=/path/to/bouquet/d94056ea...` | Load BOUQuET parquet files from a local mirror (offline clusters) |
| `LANGUAGE_MODEL_ONLY=1` | Required for multimodal backbones (e.g., Qwen3.5, Gemma 4) |
| `MAX_MODEL_LEN=8192`, `TP_SIZE=1`, `GPU_MEM_UTIL=0.8` | Adjust context limit, tensor parallelism, or vLLM VRAM fraction |
| `EUROEVAL_BACKEND=api` | Auto-spawn a temporary local vLLM server when EuroEval runs in a separate CPU client venv |
| `MODEL_VOCAB_SIZE`, `MODEL_PARAMETERS` | Optional metadata hints for local checkpoints under `EUROEVAL_BACKEND=api` (vocab size is auto-read from `config.json`) |
| `SIB200_INCLUDE_CF=1` | Also run the companion 5-prompt Cloze diagnostic alongside canonical `sib200-7shot-v2` MCF |
| `EXPERIMENT_CONFIG=experiments/<run>.yaml` | Embed a pointer to the training run card in `summary.json` |

### Running inside an Apptainer / Slurm container

If `torch` + `vllm` live inside an HPC container image (`.sif`), point `LMEVAL_PYTHON`, `BOUQUET_PYTHON`, and `BPB_PYTHON` to a tiny executable wrapper script that calls `exec apptainer exec ... "$IMG" python "$@"` (using `exec` so the runner can cleanly stop temporary vLLM servers), and point `EUROEVAL_BIN` to your host CPU client venv with `EUROEVAL_BACKEND=api`.

---

## 4. Install the Local Pre-Commit Hook (Auto-Render on Commit)

Install the lightweight pre-commit hook once per clone:

```bash
bash scripts/install_hooks.sh
```

What the hook does:
- Watches staged changes under `results/`, `configs/results-view.json`, `configs/base-cpt-suite-*.json`, `experiments/*.yaml`, and `scripts/render_results.py`.
- Automatically runs `python scripts/render_results.py --config configs/results-view.json` and stages the refreshed outputs right into your commit:
  - [`figures/faroese-cpt-overview.png`](../figures/faroese-cpt-overview.png)
  - [`docs/results.md`](results.md) (Tables 1 & 2 between `AUTO-GENERATED` markers)
  - [`docs/results-reference.md`](results-reference.md) (expanded secondary diagnostics & experiment cards)
  - [`results/current-view.json`](../results/current-view.json) (consolidated active-view JSON)
- Requires `matplotlib` and `pyyaml` (set `RENDER_PYTHON=/path/to/python` if they live in a custom venv). If `matplotlib` isn't installed locally, the hook skips gracefully and GitHub Actions refreshes the outputs on push to `main`.

---

## 5. Adding New Results & Controlling What Renders

### Standard drop-in workflow

1. Copy your completed `${OUTPUT_DIR}/summary.json` into [`results/runs/<run-id>.json`](../results/runs/README.md).
2. *(Optional)* Add a training run card in `experiments/<run-id>.yaml` copied from [`experiments/_template.yaml`](../experiments/_template.yaml).
3. Commit and push:
   - Locally, the pre-commit hook refreshes and stages all 4 outputs automatically.
   - On GitHub, [`.github/workflows/render-results.yml`](../.github/workflows/render-results.yml) validates `experiments/*.yaml` and result schemas, auto-commits refreshed outputs on pushes to `main` (with `[skip ci]`), and verifies freshness on pull requests.

### Controlling the rendered view (`configs/results-view.json`)

[`configs/results-view.json`](../configs/results-view.json) controls everything rendered into the chart, headline tables, and expanded reference:

- `suite` — canonical metric manifest (currently `configs/base-cpt-suite-v3.json`; enforces **one primary metric per benchmark**).
- `sources` — ordered list of result files and globs (`results/runs/*.json` is included automatically; later entries override earlier ones with the same `label`).
- `exclude_labels` — explicit opt-out list to hide a run from the headline overview without deleting its JSON.
- `highlight_labels` — bolded anchor rows in the overview chart.
- `companion_diagnostics` — optional detailed diagnostic snapshots (e.g., per-prompt SIB-200 `v2` + CF, strict/flexible GSM `v2`) expanded in `docs/results-reference.md`.

### Manual render or CI freshness check

```bash
# Regenerate chart, docs/results.md tables, docs/results-reference.md, and results/current-view.json
python scripts/render_results.py --config configs/results-view.json

# Verify everything is in sync without modifying files (used in PR checks)
python scripts/render_results.py --config configs/results-view.json --check
```

---

## 6. Protocol Hygiene Reminder

- **Never edit a frozen protocol in place:** any change to prompts, demonstrations, tokenization/BOS, stopping, parsing, or scoring requires a new versioned config directory (e.g. `v2` → `v3`), a bumped `configs/base-cpt-suite-vN.json`, and fresh runs across the comparison cohort before comparing that new series.
- **Keep raw text out of git:** commit only configs, zero-text holdout indexes, scripts, and aggregate result JSONs.
