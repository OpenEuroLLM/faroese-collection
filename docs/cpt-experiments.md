# Continued Pretraining (CPT) Experiments

Human-readable log of our Faroese CPT experiments on **Prelude 9B** (`openeurollm/prelude-base@bc971693`). Individual run cards live in [`experiments/`](../experiments/) using the lightweight schema in [`experiments/_template.yaml`](../experiments/_template.yaml).

---

## 1. Initial LR × Epoch Sweep (HPLT4 30% / FLAG 70%)

**Goal:** Establish a clean single-variable baseline before exploring broader hyperparameters or corpus blends.

**Shared recipe** (see [`experiments/prelude-9b-hplt4-lr-epoch-sweep.yaml`](../experiments/prelude-9b-hplt4-lr-epoch-sweep.yaml)):
- **Base model:** `openeurollm/prelude-base` (9.09B params, BF16)
- **Mix:** 30% Faroese (`HPLT v4.0 clean`, exact-deduplicated + decontaminated, **194.2M Prelude tokens / epoch**) + 70% `FLAG` English-extended (fresh exact-deduplicated documents each epoch)
- **Schedule:** Independent runs from the same base checkpoint and seed (`4242`); WSD schedule (50-step warmup, stable peak LR, final 495-step linear cooldown to 10% of peak LR); batch 262,144 tokens (64 × 4,096); AdamW (`0.9, 0.95`, weight decay `0.1`, grad clip `1.0`, dropout `0.0`).
- **Token budgets:** 1 epoch = 648M tokens (`2,472` steps), 2 epochs = 1.30B tokens, 3 epochs = 1.95B tokens.

### Summary results (snapshot: 2026-12-08)

Full 16-metric tables are in [`docs/results.md`](results.md) and [`results/base-cpt-scores-20261208.json`](../results/base-cpt-scores-20261208.json).

| Run | Peak LR | FO Epochs | Total Tokens | 8-task Avg | FLORES EN→FO | BOUQuET para | GSM orig / synth | FLORES BPB ↓ | HPLT4 BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prelude base (0 CPT) | — | 0 | 0 | 60.72 | 32.2 | 30.3 | 66.0 / 53.5 | 2.533 | 1.606 |
| HPLT4 `1e-5` 1ep | 1e-5 | 1 | 0.65B | 72.59 | 52.1 | 50.6 | 76.0 / 74.6 | 1.302 | 0.712 |
| HPLT4 `1e-5` 2ep | 1e-5 | 2 | 1.30B | 73.68 | 52.9 | 51.3 | 75.0 / 74.0 | 1.293 | 0.673 |
| **HPLT4 `1e-5` 3ep** | **1e-5** | **3** | **1.95B** | **73.41** | **53.4** | **51.2** | **81.0 / 75.8** | **1.293** | **0.655** |
| HPLT4 `3e-5` 1ep | 3e-5 | 1 | 0.65B | 72.41 | 53.2 | 51.6 | 73.0 / 74.1 | 1.270 | 0.665 |
| HPLT4 `3e-5` 2ep | 3e-5 | 2 | 1.30B | 72.90 | 53.6 | 51.7 | 75.0 / 73.2 | 1.277 | 0.630 |
| **HPLT4 `3e-5` 3ep** | **3e-5** | **3** | **1.95B** | **73.75** | **54.0** | **51.8** | **74.0 / 73.0** | **1.290** | **0.619** |
| HPLT4 `1e-4` 1ep | 1e-4 | 1 | 0.65B | 68.34 | 52.9 | 51.4 | 63.0 / 58.2 | 1.237 | 0.641 |
| HPLT4 `1e-4` 2ep | 1e-4 | 2 | 1.30B | 64.19 | 53.3 | 50.0 | 66.0 / 56.9 | 1.267 | 0.612 |
| HPLT4 `1e-4` 3ep | 1e-4 | 3 | 1.95B | 62.55 | 52.6 | 48.8 | 62.0 / 59.2 | 1.297 | 0.609 |
| HPLT4 `3e-4` 1ep | 3e-4 | 1 | 0.65B | 47.45 | 49.1 | 47.3 | 20.0 / 19.0 | 1.279 | 0.680 |

**Early observations:**
- `1e-5` and `3e-5` strongly outperform higher LRs across understanding, translation, and math reasoning; `1e-4` and `3e-4` lower FLORES/HPLT4 BPB early but erode semantic relations, metaphors, SIB-200, and GSM-Symbolic.
- Moving from 1 to 3 Faroese epochs at `1e-5` / `3e-5` gives modest steady gains on translation (+0.8–1.3 chrF) and GSM (+5 pp at `1e-5` 3ep) without hurting language understanding.

---

## 2. Dataset Comparisons: HPLT4 vs. MegaCrawl vs. Merged Pretraining Corpus

**Goal:** Compare our 194M-token HPLT4 baseline against:
- **`faroese-megacrawl` (`train.faroese_text`) at matched token budget (194.2M FO tokens / 0.65B total):** equal-compute comparison of prepared corpora at peak LR `3e-5`.
- **`faroese-megacrawl` (`train.faroese_text`) full 1 epoch (703.5M FO tokens / 2.35B total):** larger-data recipe comparison at peak LR `3e-5` (3.62× HPLT4 FO budget).
- **Planned next:** **`V4ldeLund/OpenEuroLLM-faroese`** (merged & HPLT-MinHash-deduplicated `MegaCrawl hplt_filtered + HPLT4 + FineWeb2`, 538,906 docs / 594M Llama-3 tokens).

*(Document/URL/MinHash grouping protects the frozen 3,103-document HPLT4 holdout so all arms share the same held-out BPB anchor.)*

| Run | Faroese Corpus | FO Tokens | Total Tokens | Peak LR | 8-task Avg | FLORES EN→FO (chrF) | FLORES FO→EN (chrF) | GSM orig / synth | HPLT4 BPB ↓ | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HPLT4 `3e-5` 1ep | HPLT v4.0 clean | 194.2M | 0.65B | 3e-5 | 72.41 | 53.2 | 64.0 | 73.0 / 74.1 | 0.665 | complete |
| HPLT4 `3e-5` 3ep | HPLT v4.0 clean (×3) | 194.2M | 1.95B | 3e-5 | 73.75 | 54.0 | 63.5 | 74.0 / 73.0 | 0.619 | complete |
| **MegaCrawl matched `3e-5`** | `faroese-megacrawl` (`train.faroese_text`) | 194.2M | 0.65B | 3e-5 | *pending* | 52.2 | 63.4 | 72.0 / 73.0 | 0.788 | evals finishing |
| **MegaCrawl full `3e-5` 1ep** | `faroese-megacrawl` (`train.faroese_text`) | **703.5M** | **2.35B** | 3e-5 | *pending* | **53.8** | **64.2** | 72.0 / 68.2 | 0.749 | evals finishing |
| **OpenEuroLLM-faroese (merged)** | `V4ldeLund/OpenEuroLLM-faroese` | *TBD* | *TBD* | *TBD* | — | — | — | — | — | planned |

See [`experiments/prelude-9b-megacrawl-pub-lr3e5-1ep.yaml`](../experiments/prelude-9b-megacrawl-pub-lr3e5-1ep.yaml) for the active MegaCrawl run card.

---

## 3. Recording Future CPT Experiments

To keep this repo human-first while still making future hyperparameter sweeps easy to compare and plot:

1. **Add one short YAML card per run (or tightly coupled sweep)** in `experiments/<run-id>.yaml`, copied from [`experiments/_template.yaml`](../experiments/_template.yaml). Capture five things:
   - `base_model` (model ID + pinned revision)
   - `data_mix` (exact corpora, splits, revisions, token counts, and ratios)
   - `training` (LR, schedule, batch size, context length, epochs/updates, seed)
   - `eval_suite` (protocol IDs — e.g. `euroeval-fork-v5-rstrip`, `sib200-7shot-v1`, `gsm-symbolic-cot-8shot-v1`, `flores200-reference-v1`)
   - `results` (key summary metrics + pointer to the full snapshot JSON in `results/`)
2. **Add a row to the relevant table in this file** (`docs/cpt-experiments.md`) and update `docs/results.md` / `results/` when evaluations complete.
3. **Never mix evaluation protocols silently:** if an eval protocol changes, bump its version ID in `eval_suite` rather than overwriting earlier numbers.
