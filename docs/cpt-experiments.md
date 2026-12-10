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

Full 16-metric tables are in [`docs/results.md`](results.md) and [`results/base-cpt-scores-v3-20261208.json`](../results/base-cpt-scores-v3-20261208.json) (using `base-cpt-suite-v3`: native Faroese 5-prompt `sib200-7shot-v2` MCF and native-reviewed `gsm-symbolic-cot-8shot-v2`).

- **Archived Hugging Face weights:** [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) (branches `hplt4-lr{1e5,3e5,1e4}-{1,2,3}ep`, `hplt4-lr3e4-1ep`, `hplt4-precontext-lr1e4-1ep`).

| Run | HF Branch | Peak LR | FO Epochs | Total Tokens | 8-task Avg | FLORES EN→FO | BOUQuET para | GSM orig / synth (v2) | FLORES BPB ↓ | HPLT4 BPB ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prelude base (0 CPT) | [`prelude-base`](https://huggingface.co/openeurollm/prelude-base) | — | 0 | 0 | 60.69 | 32.2 | 30.3 | 67.0 / 54.2 | 2.533 | 1.606 |
| HPLT4 `1e-5` 1ep | [`hplt4-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-1ep) | 1e-5 | 1 | 0.65B | 71.93 | 52.1 | 50.6 | 76.0 / 74.4 | 1.302 | 0.712 |
| HPLT4 `1e-5` 2ep | [`hplt4-lr1e5-2ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-2ep) | 1e-5 | 2 | 1.30B | 72.40 | 52.9 | 51.3 | 73.0 / 74.1 | 1.293 | 0.673 |
| **HPLT4 `1e-5` 3ep** | [`hplt4-lr1e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-3ep) | **1e-5** | **3** | **1.95B** | **72.32** | **53.4** | **51.2** | **80.0 / 75.3** | **1.293** | **0.655** |
| HPLT4 `3e-5` 1ep | [`hplt4-lr3e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e5-1ep) | 3e-5 | 1 | 0.65B | 71.55 | 53.2 | 51.6 | 74.0 / 74.2 | 1.270 | 0.665 |
| HPLT4 `3e-5` 2ep | [`hplt4-lr3e5-2ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e5-2ep) | 3e-5 | 2 | 1.30B | 72.41 | 53.6 | 51.7 | 71.0 / 72.2 | 1.277 | 0.630 |
| **HPLT4 `3e-5` 3ep** | [`hplt4-lr3e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e5-3ep) | **3e-5** | **3** | **1.95B** | **71.99** | **54.0** | **51.8** | **75.0 / 72.6** | **1.290** | **0.619** |
| HPLT4 `1e-4` 1ep | [`hplt4-lr1e4-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e4-1ep) | 1e-4 | 1 | 0.65B | 68.25 | 52.9 | 51.4 | 65.0 / 59.4 | 1.237 | 0.641 |
| HPLT4 `1e-4` 2ep | [`hplt4-lr1e4-2ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e4-2ep) | 1e-4 | 2 | 1.30B | 63.49 | 53.3 | 50.0 | 68.0 / 55.2 | 1.267 | 0.612 |
| HPLT4 `1e-4` 3ep | [`hplt4-lr1e4-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e4-3ep) | 1e-4 | 3 | 1.95B | 62.87 | 52.6 | 48.8 | 63.0 / 58.9 | 1.297 | 0.609 |
| HPLT4 `3e-4` 1ep | [`hplt4-lr3e4-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e4-1ep) | 3e-4 | 1 | 0.65B | 46.50 | 49.1 | 47.3 | 20.0 / 19.2 | 1.279 | 0.680 |

**Early observations:**
- `1e-5` and `3e-5` strongly outperform higher LRs across understanding, translation, and math reasoning; `1e-4` and `3e-4` lower FLORES/HPLT4 BPB early but erode semantic relations, metaphors, SIB-200, and GSM-Symbolic.
- Moving from 1 to 3 Faroese epochs at `1e-5` / `3e-5` gives modest steady gains on translation (+0.8–1.3 chrF) and GSM (+5 pp at `1e-5` 3ep) without hurting language understanding.

---

## 2. Dataset Comparison: HPLT4 vs. `OpenEuroLLM-faroese` (Merged Pretraining Corpus)

![Controlled CPT Dataset Comparison](../figures/cpt-dataset-comparison.png)

*(Auto-rendered from [`configs/dataset-comparison-view.json`](../configs/dataset-comparison-view.json) using our standard 3-arm controlled dataset protocol: token-matched vs. HPLT4 1ep, 1 full epoch, and 3 epochs at peak LR `1e-5`.)*

**Goal:** Compare our 194.2M-token HPLT4 baseline against the new merged, HPLT-MinHash-deduplicated Faroese web corpus [**`V4ldeLund/OpenEuroLLM-faroese`**](https://huggingface.co/datasets/V4ldeLund/OpenEuroLLM-faroese) (`MegaCrawl hplt_filtered + HPLT v4.0 clean + FineWeb2 fao_Latn`, **492.6M eligible Prelude tokens/epoch** = **2.54×** HPLT4), at peak LR **`1e-5` → `1e-6`** (30% Faroese / 70% FLAG, WSD 2% warmup / 20% linear cooldown). Both the original frozen 3,103-document HPLT4 holdout and a new 5,502-document joint holdout are excluded from training.

| Run | HF Branch | Faroese Corpus | FO Tokens | Total Tokens | Updates | Peak LR | 8-task Avg | FLORES EN→FO (chrF) | BOUQuET para | GSM orig / synth (v2) | FLORES BPB ↓ | HPLT4 BPB ↓ | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HPLT4 `1e-5` 1ep *(control)* | [`hplt4-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-1ep) | HPLT v4.0 clean | 194.2M | 0.65B | 2,472 | 1e-5 | 71.93 | 52.1 | 50.6 | 76.0 / 74.4 | 1.302 | 0.712 | complete |
| HPLT4 `1e-5` 3ep *(control)* | [`hplt4-lr1e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-3ep) | HPLT v4.0 clean (×3) | 194.2M | 1.95B | 7,441 | 1e-5 | 72.32 | 53.4 | 51.2 | 80.0 / 75.3 | 1.293 | 0.655 | complete |
| **`OpenEuroLLM-faroese` matched** | [`openeurollm-faroese-lr1e5-matched`](https://huggingface.co/openeurollm/prelude-fo-base/tree/openeurollm-faroese-lr1e5-matched) | `V4ldeLund/OpenEuroLLM-faroese` | 194.3M | 0.65B | 2,472 | 1e-5 | 71.76 | 51.8 | 50.0 | 76.0 / 72.2 | 1.283 | 0.727 | complete |
| **`OpenEuroLLM-faroese` 1 epoch** | [`openeurollm-faroese-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/openeurollm-faroese-lr1e5-1ep) | `V4ldeLund/OpenEuroLLM-faroese` | **492.6M** | **1.64B** | 6,265 | 1e-5 | 72.78 | 53.0 | 51.0 | 78.0 / 75.8 | 1.272 | 0.679 | complete |
| **`OpenEuroLLM-faroese` 3 epochs** | [`openeurollm-faroese-lr1e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/openeurollm-faroese-lr1e5-3ep) (`main`) | `V4ldeLund/OpenEuroLLM-faroese` (×3) | **492.6M** | **~4.93B** | 18,798 | 1e-5 | **72.88** | **53.8** | **52.3** | **81.0** / **78.0** | **1.271** | **0.617** | complete |

**Key findings (`base-cpt-suite-v3`):**
- At matched tokens (`0.65B`), `OpenEuroLLM-faroese` tracks the HPLT4 1-epoch baseline closely (`71.76` vs `71.93` 8-task Avg; stronger `FoSent` `58.9` vs `52.3`, `FoQA` `76.5` vs `75.1`, `SIB-200 v2` `81.1` vs `80.5`, and `FLORES BPB` `1.283` vs `1.302`; slightly behind on in-domain `HPLT4 BPB` `0.727` vs `0.712`).
- At **1 full epoch (`1.64B` total / `492.6M` unique FO tokens)**, `OpenEuroLLM-faroese` already surpasses every HPLT4 run (`72.78` 8-task Avg vs HPLT4 `1e-5` 3ep at `72.32`), all in a single epoch over unique data without repeating Faroese documents.
- At **3 epochs (`~4.93B` total tokens)**, **`OpenEuroLLM-faroese` sets a decisive new #1 across the entire 9B–12B suite**: **72.88** 8-task Avg, **100.0%** MultiBLiMP (232/232), **84.2** SemRel, **53.8** FLORES EN→FO (ahead of adapted NLLB 1.3B at `53.6`), **49.6 / 52.3** BOUQuET sent / para (best across all models including DeepSeek V4.1 Flash and NLLB), **81.0% / 78.0%** GSM `v2` orig / synth (+2.7 pp synth over HPLT4 `1e-5` 3ep), **1.271** FLORES BPB, and **0.617** HPLT4 BPB (beating even HPLT4's own `1e-5` and `3e-5` 3-epoch runs on the HPLT4 holdout!).

See [`experiments/prelude-9b-openeurollm-faroese-v1.yaml`](../experiments/prelude-9b-openeurollm-faroese-v1.yaml) and [Issue #8](https://github.com/OpenEuroLLM/faroese-collection/issues/8) for live tracking.

---

## 3. Data-Mix Sweep: 15% / 30% / 45% Faroese (1 Epoch HPLT4, Peak LR `1e-5`)

**Goal:** Isolate the effect of the Faroese-to-English replay ratio while holding the Faroese corpus fixed at **1 epoch of HPLT v4.0 clean (`194.3M` FO tokens)** and peak LR **`1e-5` → `1e-6`** (WSD 2% warmup / 20% linear cooldown, batch 262,144 tokens, seed `4242`). Depending on whether **15%** or **45%** outperforms our **30%** baseline, we will either extend outward or fill in intermediate ratios.

| Run | HF Branch | FO Share | FO Tokens | FLAG Tokens | Total Tokens | Updates | Peak LR | 8-task Avg | FLORES EN→FO (chrF) | BOUQuET para | GSM orig / synth (v2) | FLORES BPB ↓ | HPLT4 BPB ↓ | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **HPLT4 `1e-5` · 15% FO · 1 epoch** | `hplt4-mix15-lr1e5-1ep` *(planned)* | 15.0% | 194.3M | 1,101.3M | **1.30B** | 4,942 | 1e-5 | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | paused (`iter_0002000`) |
| HPLT4 `1e-5` · 30% FO · 1 epoch *(control)* | [`hplt4-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-1ep) | 30.0% | 194.3M | 453.8M | **0.65B** | 2,472 | 1e-5 | **71.93** | **52.1** | 50.6 | 76.0 / **74.3** | 1.302 | **0.712** | complete |
| **HPLT4 `1e-5` · 45% FO · 1 epoch** | [`hplt4-mix45-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-mix45-lr1e5-1ep) | 44.9% | 194.3M | 238.0M | **0.43B** | 1,649 | 1e-5 | 71.56 | 51.8 | **50.7** | **80.0** / 74.1 | **1.286** | 0.713 | complete |

**Early observations (`45% FO` vs. `30% FO`):**
- At **45% FO** (`0.43B` total tokens — **33% less total CPT compute** than 30% FO), Prelude 9B improves on **FLORES BPB** (`1.286` vs `1.302`), **FoQA** (`76.6` vs `75.1`), **FoSent** (`54.1` vs `52.3`), **Metaphor** (`79.1` vs `77.1`), **GSM orig** (`80.0` vs `76.0`), and **BOUQuET para** (`50.7` vs `50.6`), while matching HPLT4 BPB (`0.713` vs `0.712`) and MultiBLiMP (`97.8%`).
- The slight `-0.37` dip on 8-task Avg (`71.56` vs `71.93`) comes from PIQA (`30.1`/`77.0` vs `33.0`/`79.0`) and SemRel (`77.6` vs `80.6`), suggesting lower English replay slightly softens commonsense/relational transfer even as Faroese fluency and QA improve. `15% FO` is paused cleanly at `iter_0002000` (40.5%) to prioritize other cluster evals and will resume from checkpoint once the queue clears.

See [`experiments/prelude-9b-hplt4-mix-sweep.yaml`](../experiments/prelude-9b-hplt4-mix-sweep.yaml) for full recipe details.

---

## 4. Recording Future CPT Experiments

To keep this repo human-first while still making future hyperparameter sweeps easy to compare and plot:

1. **Add one short YAML card per run (or tightly coupled sweep)** in `experiments/<run-id>.yaml`, copied from [`experiments/_template.yaml`](../experiments/_template.yaml). Capture five things:
   - `base_model` (model ID + pinned revision)
   - `data_mix` (exact corpora, splits, revisions, token counts, and ratios)
   - `training` (LR, schedule, batch size, context length, epochs/updates, seed)
   - `eval_suite` (protocol IDs — e.g. `euroeval-fork-v5-rstrip`, `sib200-7shot-v2`, `gsm-symbolic-cot-8shot-v2`, `flores200-reference-v1`)
   - `results` (key summary metrics + pointer to the full snapshot JSON in `results/`)
2. **Add a row to the relevant table in this file** (`docs/cpt-experiments.md`) and update `docs/results.md` / `results/` when evaluations complete.
3. **Never mix evaluation protocols silently:** if an eval protocol changes, bump its version ID in `eval_suite` rather than overwriting earlier numbers.
