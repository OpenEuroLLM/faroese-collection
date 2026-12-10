# OpenEuroLLM Faroese Collection

Working notes, reproducible evaluation suites, experiment logs, and standardized results for **Faroese pretraining (CPT), post-training (SFT), and small-model data ablations** (snapshot: **December 2026**).

---

## Current Highlights

- **Best Base / CPT Model (`base-cpt-suite-v3`):** **`Prelude 9B CPT · OpenEuroLLM-faroese · 3 epochs`** (`LR 1e-5`, 30% FO / 70% FLAG) — **72.88** 8-task Avg, **100.0%** MultiBLiMP, **53.8** FLORES EN→FO, **49.6 / 52.3** BOUQuET sent / para, **81.0% / 78.0%** GSM-Symbolic `v2`, **1.271** FLORES BPB, and **0.617** HPLT4 BPB ([overview chart](figures/faroese-cpt-overview.png) · [dataset comparison chart](figures/cpt-dataset-comparison.png) · [**HF weights (`openeurollm/prelude-fo-base`)**](https://huggingface.co/openeurollm/prelude-fo-base)).
- **Best Post-Trained Model (`sft-suite-v0`):** **`Prelude 9B SFT (99.5% EN / 0.5% FO)`** surpasses tested non-thinking open baselines including `Qwen3.5-9B` and `Gemma 4 12B` ([SFT overview](figures/faroese-sft-overview.png) · [mix curve](figures/faroese-sft-en-fo-mix-curve.png) · [**HF weights (`openeurollm/prelude-fo-sft`)**](https://huggingface.co/openeurollm/prelude-fo-sft)).
- **Small-Model Data Ablations (0.4B / 30BT):** Standardized fast **5-task proxy average** + FLORES chrF / BPB runner ([`docs/small-model-ablations.md`](docs/small-model-ablations.md)).

---

## Documentation Map

### Evaluations — Base
| Page | What's inside |
|---|---|
| **[Base Evaluation Results](docs/results.md)** | Standardized single-metric overview heatmap ([`figures/faroese-cpt-overview.png`](figures/faroese-cpt-overview.png)) and Tables 1–2 across Prelude CPT checkpoints, open base models, and translation specialists. |
| **[Base Evaluation Suite Design](docs/evaluations.md)** | Full 16-metric `base-cpt-suite-v3` specification, pinned revisions (`EuroEval@e0d1ebcc`, `lm-eval@ae57daf4`), and why base vs. post-trained protocols are separated. |
| **[Small-Model Proxy Evaluations](docs/small-model-ablations.md)** | Fast 9-metric proxy suite (`small-model-proxy-suite`) with a 5-task average + FLORES chrF/BPB for 0.4B–1B data ablations, linked to Sampo's Roihu training script and 30BT pilot results. |
| **[Secondary Diagnostics Reference](docs/results-reference.md)** | Auto-generated companion reference with per-prompt SIB-200 `v2` (MCF & CF), GSM `v2` strict vs. flexible, secondary metrics, and tracked experiment cards. |

### Evaluations — Post-Trained
| Page | What's inside |
|---|---|
| **[Post-Trained Evaluation Results](docs/sft-results.md)** | `sft-suite-v0` baselines, thinking vs. non-thinking comparison ([chart](figures/faroese-sft-thinking-vs-nonthinking.png)), and Prelude 9B CPT → SFT sweeps ([overview](figures/faroese-sft-overview.png) · [EN/FO mix curve](figures/faroese-sft-en-fo-mix-curve.png)). |
| **[Post-Training Data & Notes](docs/sft-notes.md)** | Survey of Faroese instruction datasets, human-answer-first mixing strategy, handling missing `<think>` traces, and post-training eval considerations. |

### Datasets & Training Experiments
| Page | What's inside |
|---|---|
| **[Datasets & Provenance](docs/datasets.md)** | Faroese pretraining, parallel, and LID corpora with explicit units, licenses, overlap caveats, and decontamination policy. |
| **[CPT Experiments](docs/cpt-experiments.md)** | Experiment log: HPLT4 LR × epoch sweep, controlled `HPLT4` vs. `OpenEuroLLM-faroese` comparison ([chart](figures/cpt-dataset-comparison.png)), and 15%/30%/45% FO data-mix sweep ([YAML cards](experiments/_template.yaml)). |
| **[Setup & Workflow Guide](docs/setup.md)** | Environment bootstrap, HPC/ROCm split-venv setup, BPB holdout reconstruction, local pre-commit hooks, and adding new checkpoints. |

---

## Quickstart

### 1. Bootstrap the pinned eval environment
```bash
# Single venv (add --install-vllm if vLLM/PyTorch aren't preinstalled)
bash scripts/setup_eval_env.sh --install-vllm

# Or split venvs for HPC/ROCm clusters (vLLM in container + CPU EuroEval client)
bash scripts/setup_eval_env.sh --split-euroeval --system-site-packages
```

### 2. Evaluate a base checkpoint
```bash
# Full 16-metric base evaluation suite (~30 min on 1 GPU for 9B)
MODEL_PATH=/path/to/hf-checkpoint OUTPUT_DIR=./outputs/my-model RECONSTRUCT_HPLT4=1 \
  bash scripts/run_pretraining_eval.sh

# Fast 9-metric small-model proxy suite (~6-8 min on 1 GPU for 0.4B-1B)
MODEL_PATH=openeurollm/lli-0.4b-10p-hplt3-fao-30bt OUTPUT_DIR=./outputs/my-0.4b RECONSTRUCT_HPLT4=1 \
  bash scripts/run_small_model_eval.sh
```
*(First-time downloads of gated `facebook/flores` and `facebook/bouquet` require an authenticated `HF_TOKEN`. See [`docs/setup.md`](docs/setup.md) for all environment flags, retries, and `EUROEVAL_BACKEND=api` options.)*

### 3. Add a new base result to the charts & tables
1. Copy `${OUTPUT_DIR}/summary.json` into [`results/runs/<run-id>.json`](results/runs/README.md) and push to `main`.
2. [GitHub Actions](.github/workflows/render-results.yml) automatically validates and refreshes `figures/faroese-cpt-overview.png`, `figures/cpt-dataset-comparison.png`, `docs/results.md`, `docs/results-reference.md`, and `results/current-view.json` from [`configs/results-view.json`](configs/results-view.json). *(Optionally run `bash scripts/install_hooks.sh` to auto-refresh locally on commit.)*

---

## Repository Layout

```text
├── configs/        # Suite manifests (base-cpt-suite-v3, small-model-proxy-suite, sft-suite-v0),
│                   # lm-eval task YAMLs, zero-text BPB holdout indexes, and chart view configs
├── docs/           # Guides, experiment logs, dataset inventory, and auto-rendered result tables
├── experiments/    # Lightweight YAML run cards for CPT sweeps (see _template.yaml)
├── figures/        # Auto-rendered base/CPT & post-trained/SFT charts
├── results/        # Frozen JSON snapshots + drop-in results/runs/*.json records
└── scripts/        # Unified eval runners, BPB reconstruction/scoring, and auto-rendering scripts
```

## Core Principles

- **Separate base from post-trained evaluations:** Base checkpoints use completion-native protocols (native BOS, candidate log-likelihood, few-shot continuation cues, UTF-8 BPB); chat/instruction/tool tasks are reserved for post-trained models.
- **One canonical primary metric per benchmark:** Headline charts and tables report a single code-enforced metric per task; secondary metrics live in `docs/results-reference.md` and JSON.
- **No raw corpus or benchmark text stored here:** Only metadata, configs, zero-text holdout indexes, scripts, and aggregate metrics are tracked. Never sum overlapping corpus totals or treat published language tags as verified LID.
