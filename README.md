# OpenEuroLLM Faroese Collection

Concise, shareable working notes on Faroese language-model datasets, base/CPT evaluation design, reproducible task configurations, and baseline/CPT results (snapshot: **December 2026**).

## Contents

- **[Setup & Workflow (`docs/setup.md`)](docs/setup.md)** — Full step-by-step guide for bootstrapping the eval environment, reconstructing BPB holdouts, running checkpoints, installing the local pre-commit hook, and dropping results into the automated rendering pipeline.
- **[Datasets (`docs/datasets.md`)](docs/datasets.md)** — Pretraining (CPT), parallel, and language-ID corpora: sizes with explicit units, provenance, licenses, overlap caveats, and decontamination notes.
- **[Evaluations (`docs/evaluations.md`)](docs/evaluations.md)** — Our selected 16-metric base/CPT evaluation suite, exact framework pins and settings, **which benchmarks we selected vs. deferred/excluded** (and why base-model vs. post-trained evaluation regimes differ).
- **[Results (`docs/results.md`)](docs/results.md)** — Standardized single-metric base/CPT overview chart & tables ([consolidated view JSON](results/current-view.json), [expanded secondary-diagnostics reference](docs/results-reference.md)), driven automatically from [`configs/results-view.json`](configs/results-view.json).
- **[Post-Training / SFT Evaluation Results (`docs/sft-results.md`)](docs/sft-results.md)** — Post-training baselines (`sft-suite-v0`, non-thinking greedy vs. 32K thinking across 7 patched EuroEval chat tasks) and first **Prelude 9B CPT → SFT** results (17/17 monolingual Faroese grid + uniform Silo-SFT EN+FO mixing sweep), overview & thinking-mode figures, format/refusal diagnostics, and [`configs/sft-suite-v0.json`](configs/sft-suite-v0.json).
- **[CPT Experiments (`docs/cpt-experiments.md`)](docs/cpt-experiments.md)** — Human-first log of CPT runs (HPLT4 LR × epoch sweep, `OpenEuroLLM-faroese` merged-corpus comparison, and HPLT4 data-mix sweep) plus our lightweight [`experiments/`](experiments/_template.yaml) YAML run-card convention.
- **[Small-Model Ablations (`docs/small-model-ablations.md`)](docs/small-model-ablations.md)** — Fast 9-metric proxy suite ([`configs/small-model-proxy-suite.json`](configs/small-model-proxy-suite.json), [`scripts/run_small_model_eval.sh`](scripts/run_small_model_eval.sh)) with a **5-task small-model proxy average** + FLORES chrF/BPB for 0.4B/30BT data ablations, linked to Sampo's Roihu training script and pilot results ([`results/small-model-ablations.json`](results/small-model-ablations.json)).
- **[SFT Data & Post-Training Notes (`docs/sft-notes.md`)](docs/sft-notes.md)** — Survey of Faroese instruction datasets, human-answer-first mixing strategy, handling missing `<think>` traces, and post-training evaluation options.
- **[Configs (`configs/`)](configs/)** — Canonical suite manifests (`base-cpt-suite-v3.json`, immutable `v1`/`v2`), exact `lm-evaluation-harness` task YAMLs (`public-harness-v2`, `sib200-7shot-v2`, `gsm-symbolic-cot-8shot-v2`, `flores200-reference-v1`), and zero-text BPB holdout indexes (`bpb-holdouts/`).
- **[Unified Pretraining Eval Runner (`scripts/run_pretraining_eval.sh`)](scripts/run_pretraining_eval.sh)** — Single one-shot script that runs all 7 components of the base/CPT suite (`lm-eval` public/SIB-200/GSM/FLORES, BOUQuET, FP32 UTF-8 BPB, and EuroEval) and writes a consolidated `summary.json` (plus [`scripts/reconstruct_bpb_holdouts.py`](scripts/reconstruct_bpb_holdouts.py) to reconstruct both shared-text BPB holdouts locally from public sources without redistributing corpus text).

## Quickstart: setup & run the full base/CPT suite

Bootstrap the pinned evaluation environment (`LumiOpen/lm-evaluation-harness@ae57daf4`, `jonabur/EuroEval@e0d1ebcc`, `sacrebleu`, `datasets`, `zstandard`, `pyyaml`):

```bash
# Single venv (add --install-vllm if vLLM/PyTorch aren't preinstalled)
bash scripts/setup_eval_env.sh --install-vllm

# Or split venvs (e.g. HPC/ROCm clusters where vLLM runs in a container
# and EuroEval runs as a CPU client against --api-base)
bash scripts/setup_eval_env.sh --split-euroeval --system-site-packages
```

Then run all 7 stages in one command (note: first-time Hub downloads of gated `facebook/flores` and `facebook/bouquet` require an authenticated `HF_TOKEN` with dataset access accepted on Hugging Face):

```bash
MODEL_PATH=/path/to/hf-checkpoint \
OUTPUT_DIR=./outputs/my-model \
RECONSTRUCT_HPLT4=1 \
  bash scripts/run_pretraining_eval.sh
```

Useful environment overrides:
- `STAGES="public sib200 gsm flores bouquet bpb euroeval"` — run any subset of stages
- `HOLDOUT_JSONL=/path/to/documents.jsonl` — score pre-reconstructed `hplt4-fo-lm-v1` holdout BPB (or set `HPLT4_SHARDS_DIR=/path/to/fao_Latn` / `RECONSTRUCT_HPLT4=1` to reconstruct it automatically from [`configs/bpb-holdouts/hplt4-fo-lm-v1-index.json`](configs/bpb-holdouts/hplt4-fo-lm-v1-index.json))
- `LANGUAGE_MODEL_ONLY=1` — for multimodal-backbone models (e.g., Qwen3.5, Gemma 4)
- `EUROEVAL_BACKEND=api` — auto-launches a temporary local vLLM server if EuroEval runs in a separate CPU client venv (default: `vllm` in-process)

### Adding a new model or checkpoint (automated chart & table refresh)

1. Run `scripts/run_pretraining_eval.sh` — it writes a standardized `${OUTPUT_DIR}/summary.json`.
2. Copy `${OUTPUT_DIR}/summary.json` into [`results/runs/<run-id>.json`](results/runs/README.md) and commit/push (every file matching `results/runs/*.json` is included automatically by [`configs/results-view.json`](configs/results-view.json)).
3. **Automatic updates:**
   - **GitHub Actions** ([`.github/workflows/render-results.yml`](.github/workflows/render-results.yml)) automatically validates and regenerates `figures/faroese-cpt-overview.png`, `docs/results.md`, `docs/results-reference.md`, and `results/current-view.json` on every push to `main`.
   - **Optional local pre-commit hook:** run `bash scripts/install_hooks.sh` once to auto-refresh and stage those outputs locally on every commit.

## At a glance: selected base/CPT evaluation suite

| Framework | Tasks | Setting |
|---|---|---|
| **EuroEval** *(with candidate log-likelihood + base prompt stripping)* | `FoQA`, `FoSent`, `Semantic Relations`, `Metaphorical Explanations` | Base mode, 10 bootstrap iterations, validation split; free generation on `FoQA`, full candidate log-likelihood on the 3 classifiers |
| **LumiOpen `lm-evaluation-harness`** (`ae57daf4`) | `MultiBLiMP-fo`, `Global PIQA` (parallel & nonparallel) | 0-shot candidate log-likelihood (`configs/public-harness-v2/`) |
| **LumiOpen `lm-evaluation-harness`** | `SIB-200` (`fao_Latn`) | 7-shot class-balanced native Faroese MCF (1 shuffled demo/topic from `train`, 5-prompt mean `p0`–`p4`), unnormalized candidate log-likelihood (`configs/sib200-7shot-v2/`; CF diagnostic included) |
| **LumiOpen `lm-evaluation-harness`** | `GSM-Symbolic` (`fao`, 100 original + 2,000 synthetic) | 8-shot native-reviewed Faroese CoT, greedy 1,024-token cap, strict-match (`configs/gsm-symbolic-cot-8shot-v2/`) |
| **LumiOpen `lm-evaluation-harness`** | `FLORES-200` (EN→FO & FO→EN, 1,012 devtest) | 5-shot from `dev`, newline stop, 256-token cap, corpus chrF/BLEU/spBLEU/TER (`configs/flores200-reference-v1/`) |
| **BOUQuET** (native publisher eval) | EN→FO `dev` (504 sentences, 120 paragraphs) | 5 fixed FLORES-train demos for base models, native sentence-mean chrF++ |
| **Shared-text BPB** (FP32) | `FLORES` (256 FO sentences) & `HPLT4` holdout (3,103 docs) | Tokenizer-agnostic UTF-8 bits-per-byte (lower is better) |

## Principles & scope

- **Separate base/CPT evaluation from post-training evaluation:** Base models are evaluated with completion-native protocols (native BOS, candidate log-likelihood, few-shot continuation cues, and explicit stop strings). Chat, JSON-schema, tool-use, and instruction-following benchmarks are reserved for post-trained models.
- **No raw corpus or benchmark text is stored in this repository:** Only metadata, configs, scripts, and aggregate metrics are tracked.
- **Never sum overlapping corpus totals** or assume published language tags are independently verified. Preserve per-source licenses and decontaminate before training.
