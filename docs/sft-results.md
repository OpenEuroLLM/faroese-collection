# Faroese Post-Training (SFT) Evaluation Results (`sft-suite-v0`, Snapshot: 2026-12-08)

![Faroese post-training overview](../figures/faroese-sft-overview.png)

This page documents our post-training (SFT / instruct) evaluation baselines, our first **Prelude 9B CPT → SFT** results (17-arm monolingual Faroese hyperparameter/data grid + uniform `LumiOpen/Silo-SFT-v1` EN + `fo-standard-v1` mixing sweep), and our provisional screening suite ([`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json)), developed for [Issue #4](https://github.com/OpenEuroLLM/faroese-collection/issues/4). All runs use 0-shot chat prompts, 10 bootstrap iterations, and our patched EuroEval fork (`faroese/sft-scorer-fixes@ecb90d5f4`) correcting four upstream scorer bugs.

- **Structured overview data (baselines + Prelude SFT highlights):** [`results/sft-v0-baselines-20261208.json`](../results/sft-v0-baselines-20261208.json)
- **Complete unfiltered Prelude SFT sweep data (17 mono + 8 EN+FO mix + base-regression):** [`results/sft-v0-prelude-sweeps-20261208.json`](../results/sft-v0-prelude-sweeps-20261208.json)
- **Provisional `v0` suite manifest:** [`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json)
- **Step 1 broad sweep config:** [`configs/sft-sweep-v1.json`](../configs/sft-sweep-v1.json)
- **Chart & table tools:** [`scripts/render_sft_results.py`](../scripts/render_sft_results.py), [`scripts/summarize_sft_v0.py`](../scripts/summarize_sft_v0.py), [`scripts/analyze_sft_sweep.py`](../scripts/analyze_sft_sweep.py)

---

## Key Takeaways

1. **First Prelude 9B EN+FO SFT mixes beat Apertus 8B Instruct across the board and match Qwen3.5-9B on FoQA (non-thinking greedy):**
   - Starting from **Prelude CPT · LR 1e-5 · 3 passes** (step 7441), monolingual Faroese SFT (`fo-std-lr1e5-ep3-gbs8-lin`) establishes a clean Faroese baseline (**`40.7`** Core v0 Avg: IFEval `20.6%`, BFCL `57.3%`, FoQA `44.2`, RAGTruth `12.40%`, FoNE `38.8%`) while preserving all base-regression scores (`MultiBLiMP 97.8%`, `PIQA 33.0% / 83.0%`, `SIB-200 86.8%`).
   - Mixing uniform `LumiOpen/Silo-SFT-v1` English (`<think>` stripped, decontaminated) with 2× `fo-standard-v1` at `lr=1e-5` (linear decay) produces a **+20.2 pt** Core v0 Avg jump from `40.7` (100% FO) → `54.7` (50/50) → `59.4` (75/25) → **`60.9`** (90% EN / 10% FO):
     - **`mix-en90-fo10-lr1e5`** reaches **`45.2%`** MultiIFEval Prompt-Strict (`+3.4` over Apertus 8B Instruct), **`61.4%`** MultiBFCL Fixed AST (`+29.1` over Apertus), **`76.0 / 59.8`** FoQA F1 / EM (virtually tied with Qwen3.5-9B `76.4` F1 and `+5.2` pts higher EM), and **`3.12%`** RAGTruth hallucination (beating both Apertus `3.86%` and Gemma 4 12B IT `5.18%`, with `0.0%` empty answers and `97.7%` Faroese diacritics).
   - Completion-mode Faroese regression remains intact through 10% FO (`MultiBLiMP 98.71%`, `PIQA nonp 83.0%`), with a modest dip on `SIB-200 7-shot` (`87.75%` CPT → `86.27%` → `85.29%` → `84.31%`). Lower-FO arms (`5%`, `2.5%`, `1.25%`, `0.5%`, and `0%` EN-only control) are currently finishing training/evaluation to locate the exact Faroese degradation knee.
2. **Monolingual SFT hyperparameter lessons (`17/17` complete):**
   - **`lr=1e-5` with linear decay to 10%** is the clear sweet spot on `fo-standard-v1`. Higher LRs (`3e-5`, `1e-4`) and constant schedules degrade IFEval, RAGTruth, and SIB-200 (`1e-4` collapses to `7.6%` IFEval / `34.3%` RAGTruth).
   - `fo-human-core-v1` alone (12 bins / 5 steps) barely leaves CPT and fails `<|im_end|>` stopping on short Faroese chat probes; `fo-extended-v1` degrades IFEval (`14.7%`), FoQA (`16.0`), and RAGTruth (`29.0%`).
3. **Fast `v0` core tasks separate instruct models cleanly in ~12–15 min/checkpoint (non-thinking greedy), while 32K thinking transforms Zebra logic and IFEval:**
   - On `zebra-puzzles-easy-fo`, whole-puzzle accuracy jumps from `0.7% → 87.2%` (`Qwen3.5-9B`) and `18.2% → 90.4%` (`Gemma 4 12B IT`); on `multi-ifeval-fo` Prompt-Strict, `+24.1` pts (`Qwen3.5-9B`) and `+19.5` pts (`Gemma 4 12B IT`). We keep non-thinking greedy for fast sweep screening and reserve 32K thinking + Zebra for finalists.
4. **Diagnostic pairing caught a real caveat on `ragtruth-fo`:**
   - Pairing `ragtruth-fo` with `empty%` and `avgWords` caught that `Gemma 4 12B IT` (32K thinking) had **10.2% empty answers** (vs. `0.0%` across all Prelude SFT and non-thinking baselines). All Prelude EN+FO mixes maintain `0.0%` empty rate and `97.3%–99.6%` Faroese diacritics rate.

![Thinking vs Non-Thinking comparison](../figures/faroese-sft-thinking-vs-nonthinking.png)

---

## 1. Overview Results (`sft-suite-v0`, Baselines + First Prelude SFT Checkpoints)

| Model & Mode | Core v0 Avg ↑ | `multi-ifeval-fo` (Prompt-S / Inst-S / Prompt-L ↑) | `multi-bfcl-fo` (Fixed AST ↑) | `FoQA` (F1 / EM ↑) | `ragtruth-fo` (↓) | `FoNE` (Micro-F1 no-misc ↑) | `zebra-easy` (Puzzle / Cell ↑) | `zebra-hard` (Puzzle / Cell ↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B · 32K thinking** | **73.8** | 84.4 / 86.6 / 86.8 | 70.0% | 67.0 / 49.3 | 1.57% | 60.7% | 87.2% / 89.7% | 28.1% / 53.2% |
| **Gemma 4 12B IT · 32K thinking** | **73.5** | 74.3 / 79.5 / 77.5 | 72.3% | 74.0 / 52.1 | **0.78%**\* | 59.2% | 90.4% / 98.0% | 35.3% / 74.8% |
| **Qwen3.5-9B · no-think (greedy)** | **68.1** | 60.3 / 70.8 / 66.7 | 67.5% | 76.4 / 54.6 | 1.55% | 29.3% | 0.7% / 15.0% | 0.0% / 24.0% |
| **Gemma 4 12B IT · no-think (greedy)** | **65.4** | 54.8 / 66.4 / 61.4 | 70.9% | 70.4 / 44.0 | 5.18% | 46.4% | 18.2% / 45.0% | 0.0% / 31.2% |
| **Apertus 8B Instruct (greedy)** | **47.6** | 41.8 / 52.9 / 44.3 | 32.3% | 68.9 / 45.5 | 3.86% | 32.3% | 0.0% / 0.0% | 0.0% / 0.0% |
| **Llama-3.2-3B Faroese Instruct (exploratory)** | **22.7** | 16.8 / 27.7 / 18.3 | 23.1% | 28.3 / 5.2 | 6.96% | 26.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| **Prelude 9B SFT · 90% EN / 10% FO (lr 1e-5)** | **60.9** | 45.2 / 56.7 / 47.9 | 61.4% | 76.0 / 59.8 | 3.12% | 32.8% | — | — |
| **Prelude 9B SFT · 75% EN / 25% FO (lr 1e-5)** | **59.4** | 44.8 / 56.0 / 46.8 | 58.3% | 75.1 / 58.6 | 4.17% | 29.1% | — | — |
| **Prelude 9B SFT · 50% EN / 50% FO (lr 1e-5)** | **54.7** | 40.4 / 51.2 / 42.5 | 57.9% | 66.0 / 44.7 | 5.83% | 33.9% | — | — |
| **Prelude 9B SFT · Mono fo-std (lr 1e-5, 3 ep)** | **40.7** | 20.6 / 31.8 / 21.1 | 57.3% | 44.2 / 17.8 | 12.40% | 38.8% | — | — |
| **Prelude 9B SFT · Mono fo-std (lr 1e-5, 2 ep)** | **33.8** | 21.7 / 33.3 / 22.7 | 56.6% | 23.1 / 1.9 | 10.92% | 41.5% | — | — |
| **Prelude 9B SFT · Mono fo-std (lr 3e-6, 3 ep)** | **35.1** | 24.1 / 36.8 / 25.3 | 55.4% | 25.8 / 6.9 | 10.59% | 36.8% | — | — |
| **Prelude 9B SFT · Mono fo-human (lr 1e-5, 3 ep)** | **35.3** | 24.6 / 36.3 / 27.0 | 56.8% | 24.4 / 0.9 | 8.04% | 40.4% | — | — |
| **Prelude 9B SFT · Mono fo-ext (lr 1e-5, 3 ep)** | **29.4** | 14.7 / 26.1 / 15.4 | 57.4% | 16.0 / 1.2 | 29.01% | 34.4% | — | — |

*Notes:*
- **Core v0 Avg** = unweighted mean of `multi-ifeval-fo` Prompt-Strict, `multi-bfcl-fo` Fixed AST, and `FoQA` F1.
- `*` `Gemma 4 12B IT` (32K thinking) had `10.2%` empty answers on `ragtruth-fo` (see Table 2).
- `—` on Zebra for Prelude SFT rows denotes `not_run` (Zebra puzzles are deferred to finalist checks in `sft-suite-v0`).
- `Llama-3.2-3B Faroese Instruct` (`OpenGenerativeAI/Llama-3.2-3B-Faroese-Instruct-16bit`) has undisclosed training-data and benchmark-overlap provenance; retained only as an exploratory Faroese-adapted reference.

---

## 2. Format, JSON-Validity, Length & Refusal Diagnostics

| Model & Mode | `multi-bfcl-fo` JSON (Raw / Fenced) | `FoNE` Raw JSON | `FoQA` Preamble / Avg Words | `ragtruth-fo` Empty / Avg Words | `ragtruth-fo` FO Diacritics |
|---|---:|---:|---:|---:|---:|
| **Qwen3.5-9B · 32K thinking** | 79.3% / 97.7% | 99.2% | — | 1.2% / 113.8 w | — |
| **Gemma 4 12B IT · 32K thinking** | 0.0% / 99.6% | 0.0% *(fenced)* | — | 10.2% / 88.1 w | — |
| **Qwen3.5-9B · no-think (greedy)** | 99.6% / 99.6% | 79.7% | 0.0% / 2.7 w | 0.0% / 115.7 w | 100.0% |
| **Gemma 4 12B IT · no-think (greedy)** | 100.0% / 100.0% | 96.5% | 0.8% / 3.1 w | 0.0% / 99.2 w | 96.9% |
| **Apertus 8B Instruct (greedy)** | 99.6% / 99.6% | 98.4% | 0.0% / 3.0 w | 3.1% / 117.6 w | 96.9% |
| **Llama-3.2-3B Faroese Instruct (exploratory)** | 99.2% / 99.2% | 91.0% | 21.1% / 7.3 w | 0.0% / 49.2 w | 98.8% |
| **Prelude 9B SFT · 90% EN / 10% FO (lr 1e-5)** | 99.6% / 99.6% | 82.8% | 0.0% / 2.5 w | 0.0% / 61.9 w | 97.7% |
| **Prelude 9B SFT · 75% EN / 25% FO (lr 1e-5)** | 99.6% / 99.6% | 79.7% | 0.0% / 2.3 w | 0.0% / 54.5 w | 97.3% |
| **Prelude 9B SFT · 50% EN / 50% FO (lr 1e-5)** | 99.6% / 99.6% | 87.9% | 0.0% / 4.5 w | 0.0% / 86.1 w | 99.6% |
| **Prelude 9B SFT · Mono fo-std (lr 1e-5, 3 ep)** | 99.2% / 99.2% | 99.6% | 0.0% / 8.4 w | 0.0% / 160.9 w | 99.6% |
| **Prelude 9B SFT · Mono fo-std (lr 1e-5, 2 ep)** | 98.4% / 98.4% | 99.6% | 0.0% / 13.7 w | 0.0% / 222.0 w | 100.0% |
| **Prelude 9B SFT · Mono fo-std (lr 3e-6, 3 ep)** | 98.8% / 98.8% | 95.7% | 0.0% / 12.6 w | 0.0% / 215.5 w | 98.8% |
| **Prelude 9B SFT · Mono fo-human (lr 1e-5, 3 ep)** | 98.8% / 98.8% | 96.1% | 0.0% / 14.0 w | 0.0% / 138.9 w | 99.2% |
| **Prelude 9B SFT · Mono fo-ext (lr 1e-5, 3 ep)** | 98.8% / 98.8% | 89.8% | 0.0% / 12.0 w | 0.0% / 125.4 w | 99.6% |

---

## 3. Prelude 9B SFT Sweep Results & Base-Regression Checks

All Prelude SFT checkpoints start from **Prelude CPT · LR 1e-5 · 3 passes** (step 7441; `qwen3p5-tools-nothink`, `seq_len=4096`, `seed=4242`). Completion-mode base-regression anchors (`public-harness-v2` + `sib200-7shot-v1`, no chat template):

- **Prelude base · 9B:** `MultiBLiMP 81.47%` · `PIQA par / nonp 25.24% / 67.00%` · `SIB-200 7-shot 86.27%`
- **Prelude CPT · LR 1e-5 · 3 passes (SFT parent):** `MultiBLiMP 97.41%` · `PIQA par / nonp 33.01% / 83.00%` · `SIB-200 7-shot 87.75%`

### 3a. Uniform `LumiOpen/Silo-SFT-v1` EN + 2× `fo-standard-v1` Mixing Sweep (`prelude-sft-en-fo-mix-v1`)

Fixed `lr=1e-5`, linear decay to 10%, 1 epoch over each mix (`<think>` stripped, decontaminated against `cpt-prelude-megacrawl-v1/exclusion`). `PEND` marks arms currently training or evaluating on TensorWave.

| Arm | Target Mix | Status | Core v0 Avg ↑ | IFEval (P-S / I-S / P-L) ↑ | BFCL AST ↑ | FoQA (F1 / EM) ↑ | RAGTruth ↓ (avgW / empty%) | FoNE F1 ↑ (JSON%) | MultiBLiMP ↑ | PIQA par / nonp ↑ | SIB-200 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mix-en50-fo50-lr1e5` | 50% EN / 50% FO | Complete | 54.7 | 40.44 / 51.22 / 42.45 | 57.85% | 65.95 / 44.67 | 5.83% (86.1w / 0.0%) | 33.89% (87.9%) | 98.71% | 29.13% / 81.00% | 86.27% |
| `mix-en75-fo25-lr1e5` | 75% EN / 25% FO | Complete | 59.4 | 44.78 / 55.97 / 46.81 | 58.32% | 75.09 / 58.62 | 4.17% (54.5w / 0.0%) | 29.11% (79.7%) | 98.71% | 32.04% / 84.00% | 85.29% |
| `mix-en90-fo10-lr1e5` | 90% EN / 10% FO | Complete | 60.9 | 45.18 / 56.72 / 47.90 | 61.41% | 76.04 / 59.79 | 3.12% (61.9w / 0.0%) | 32.78% (82.8%) | 98.71% | 32.04% / 83.00% | 84.31% |
| `mix-en95-fo05-lr1e5` | 95% EN / 5% FO | Evals running | PEND | PEND | 61.64% | PEND | PEND | PEND | 98.28% | 32.04% / 84.00% | 84.80% |
| `mix-en97p5-fo2p5-lr1e5` | 97.5% EN / 2.5% FO | Evals running | PEND | PEND | PEND | PEND | PEND | PEND | PEND | PEND | PEND |
| `mix-en98p75-fo1p25-lr1e5` | 98.75% EN / 1.25% FO | Training | PEND | PEND | PEND | PEND | PEND | PEND | PEND | PEND | PEND |
| `mix-en99p5-fo0p5-lr1e5` | 99.5% EN / 0.5% FO | Training | PEND | PEND | PEND | PEND | PEND | PEND | PEND | PEND | PEND |
| `mix-en100-ctrl-lr1e5` | 100% EN / 0% FO (ctrl) | Evals running | PEND | PEND | 61.84% | PEND | PEND | PEND | 97.84% | 30.10% / 82.00% | PEND |

### 3b. Complete Monolingual Faroese SFT Grid (`prelude-sft-fo-mono-grid-v1`, 17/17 Complete)

| Arm | Dataset | LR / Ep / GBS / Decay | Val loss ↓ | Core v0 Avg ↑ | IFEval (P-S / I-S / P-L) ↑ | BFCL AST ↑ | FoQA (F1 / EM) ↑ | RAGTruth ↓ (avgW / empty%) | FoNE F1 ↑ (JSON%) | MultiBLiMP ↑ | PIQA par / nonp ↑ | SIB-200 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fo-std-lr1e5-ep3-gbs8-lin` | `fo-standard-v1` | 1e-05 / 3 / 8 / linear | 1.551 | 40.7 | 20.61 / 31.83 / 21.11 | 57.34% | 44.21 / 17.81 | 12.40% (160.9w / 0.0%) | 38.76% (99.6%) | 97.84% | 33.01% / 83.00% | 86.76% |
| `fo-std-lr1e5-ep2-gbs8-lin` | `fo-standard-v1` | 1e-05 / 2 / 8 / linear | 1.434 | 33.8 | 21.74 / 33.29 / 22.73 | 56.60% | 23.05 / 1.95 | 10.92% (222.0w / 0.0%) | 41.52% (99.6%) | 98.71% | 30.10% / 81.00% | 87.25% |
| `fo-std-lr1e5-ep1-gbs8-lin` | `fo-standard-v1` | 1e-05 / 1 / 8 / linear | 1.487 | 33.9 | 21.78 / 33.69 / 23.19 | 56.21% | 23.80 / 1.18 | 12.71% (233.6w / 0.0%) | 40.00% (99.6%) | 98.28% | 32.04% / 82.00% | 87.25% |
| `fo-std-lr1e5-ep5-gbs8-lin` | `fo-standard-v1` | 1e-05 / 5 / 8 / linear | 1.911 | 39.3 | 22.79 / 32.78 / 23.84 | 55.62% | 39.44 / 11.53 | 17.96% (149.1w / 0.0%) | 40.23% (96.9%) | 95.26% | 31.07% / 80.00% | 84.31% |
| `fo-std-lr3e6-ep3-gbs8-lin` | `fo-standard-v1` | 3e-06 / 3 / 8 / linear | 1.493 | 35.1 | 24.09 / 36.83 / 25.30 | 55.43% | 25.83 / 6.93 | 10.59% (215.5w / 0.0%) | 36.82% (95.7%) | 97.84% | 32.04% / 84.00% | 87.75% |
| `fo-std-lr3e5-ep1-gbs8-lin` | `fo-standard-v1` | 3e-05 / 1 / 8 / linear | 1.480 | 34.3 | 16.56 / 26.58 / 17.21 | 55.16% | 31.20 / 2.91 | 19.18% (234.8w / 0.0%) | 34.56% (97.7%) | 98.71% | 31.07% / 82.00% | 87.75% |
| `fo-std-lr3e5-ep2-gbs8-lin` | `fo-standard-v1` | 3e-05 / 2 / 8 / linear | 1.456 | 35.7 | 13.29 / 24.14 / 13.54 | 55.23% | 38.48 / 8.65 | 13.24% (147.7w / 0.0%) | 37.38% (98.8%) | 98.71% | 38.83% / 81.00% | 85.78% |
| `fo-std-lr3e5-ep3-gbs8-lin` | `fo-standard-v1` | 3e-05 / 3 / 8 / linear | 1.828 | 37.5 | 12.75 / 21.55 / 13.54 | 56.72% | 42.96 / 16.27 | 27.04% (99.4w / 0.0%) | 33.01% (99.6%) | 97.84% | 37.86% / 79.00% | 83.82% |
| `fo-std-lr1e4-ep3-gbs8-lin` | `fo-standard-v1` | 1e-04 / 3 / 8 / linear | 2.168 | 22.4 | 7.55 / 14.76 / 8.11 | 35.08% | 24.65 / 1.05 | 34.34% (92.6w / 0.0%) | 21.45% (87.9%) | 93.97% | 33.01% / 75.00% | 83.33% |
| `fo-std-lr1e5-ep3-gbs16-lin` | `fo-standard-v1` | 1e-05 / 3 / 16 / linear | 1.531 | 34.3 | 20.13 / 32.27 / 21.19 | 56.68% | 25.96 / 1.18 | 12.28% (214.9w / 0.0%) | 39.79% (98.8%) | 98.28% | 33.01% / 83.00% | 86.76% |
| `fo-std-lr1e5-ep3-gbs32-lin` | `fo-standard-v1` | 1e-05 / 3 / 32 / linear | 1.508 | 34.6 | 20.82 / 34.16 / 21.64 | 56.56% | 26.33 / 2.09 | 12.72% (233.1w / 0.0%) | 39.23% (96.9%) | 97.84% | 33.01% / 84.00% | 87.75% |
| `fo-std-lr1e5-ep3-gbs8-const` | `fo-standard-v1` | 1e-05 / 3 / 8 / constant | 1.711 | 37.7 | 20.69 / 30.57 / 20.84 | 55.04% | 37.35 / 11.27 | 17.73% (135.3w / 0.0%) | 39.26% (98.8%) | 97.41% | 33.01% / 80.00% | 84.31% |
| `fo-std-lr3e5-ep3-gbs8-const` | `fo-standard-v1` | 3e-05 / 3 / 8 / constant | 2.068 | 36.8 | 13.46 / 22.16 / 13.92 | 57.62% | 39.29 / 10.87 | 31.28% (109.5w / 0.0%) | 36.22% (99.6%) | 95.69% | 37.86% / 76.00% | 82.84% |
| `fo-human-lr1e5-ep3-gbs8-lin` | `fo-human-core-v1` | 1e-05 / 3 / 8 / linear | 1.416 | 35.3 | 24.65 / 36.33 / 27.04 | 56.80% | 24.37 / 0.92 | 8.04% (138.9w / 0.0%) | 40.43% (96.1%) | 97.41% | 33.98% / 82.00% | 85.78% |
| `fo-human-lr3e5-ep3-gbs8-lin` | `fo-human-core-v1` | 3e-05 / 3 / 8 / linear | 1.485 | 35.2 | 23.35 / 37.64 / 25.77 | 56.64% | 25.52 / 0.00 | 9.19% (226.1w / 0.0%) | 36.61% (100.0%) | 97.41% | 32.04% / 81.00% | 86.76% |
| `fo-ext-lr1e5-ep3-gbs8-lin` | `fo-extended-v1` | 1e-05 / 3 / 8 / linear | 1.334 | 29.4 | 14.74 / 26.12 / 15.39 | 57.38% | 16.01 / 1.18 | 29.01% (125.4w / 0.0%) | 34.37% (89.8%) | 96.98% | 34.95% / 80.00% | 87.25% |
| `fo-ext-lr3e5-ep3-gbs8-lin` | `fo-extended-v1` | 3e-05 / 3 / 8 / linear | 1.529 | 31.7 | 12.94 / 21.37 / 14.80 | 53.20% | 28.94 / 1.18 | 33.26% (108.3w / 0.0%) | 38.53% (95.7%) | 96.98% | 43.69% / 75.00% | 84.31% |

---

## 4. Upstream EuroEval Scorer Fixes Applied (`faroese/sft-scorer-fixes@ecb90d5f4`)

Before locking baselines, we fixed four bugs in our local EuroEval fork (all unit-tested and candidates for upstream PRs):

1. **`multi-bfcl-fo` metadata alignment + strict AST validation + markdown-fence stripping:**
   - Aligned `scoring_dataset` order with fresh-then-cached predictions (`generation.py`).
   - Enforced official BFCL AST semantics (`tool_calling.py`): reject unexpected/invented arguments, validate all supplied optional arguments, and apply case-insensitive string normalization (dropping `Qwen3.5-9B` no-think from `72.46%` native to `67.46%` strict).
   - Stripped markdown code fences (```` ```json ... ``` ````) before `json.loads()` — required for reasoning models where EuroEval disables structured decoding (`Gemma 4 12B IT` thinking jumped from `0.00%` to `72.30%`; `Qwen3.5-9B` thinking from `55.39%` to `70.00%`).
2. **`multi-ifeval-fo` canonical 4-metric parity:**
   - Switched word counting from `nltk.word_tokenize` (which counted punctuation, affecting 50/711 constraints) to `RegexpTokenizer(r"\w+")` matching Google IFEval / `lm-eval`, and emitted all 4 canonical metrics (`instruction_accuracy`, `prompt_strict_accuracy`, `instruction_loose_accuracy`, `prompt_loose_accuracy`).
3. **`zebra-puzzles-easy/hard-fo` exact house-key matching, overcomplete-set penalty & nested-list safety:**
   - Required exact house-key matching instead of sorting values blindly, penalized overcomplete attribute lists (eliminating the bug where listing all attributes in every house scored 100% cell accuracy; `Qwen3.5-9B` no-think cell accuracy dropped from `34.90%` to `14.96%`), and coerced malformed nested JSON lists safely instead of crashing.
4. **Reasoning-mode budget & sampling overrides:**
   - Added `EUROEVAL_REASONING_MAX_TOKENS` (default `8,192`; set to `32,768` for thinking sweeps) and `EUROEVAL_TEMPERATURE` / `EUROEVAL_TOP_P`, paired with vLLM `--reasoning-parser qwen3` / `gemma4` and `--generative-type reasoning` so `<think>` blocks do not leak into downstream scorers like `ragtruth-fo`.

---

## 5. Next Steps Toward `sft-suite-v1`

- Complete the remaining 5 low-FO arms (`5%`, `2.5%`, `1.25%`, `0.5%`, and `0%` EN-only control) of `prelude-sft-en-fo-mix-v1` to map the full EN+FO capability vs. Faroese retention Pareto frontier.
- Test adding `fo-extended-v1` on top of the optimal EN+FO mix ratio, and run finalist evaluations (including `sib200-7shot-v2`, chat-mode `GSM-Symbolic` / `BOUQuET` / `FLORES-200`, and 32K thinking + Zebra for thinking-trained variants).
