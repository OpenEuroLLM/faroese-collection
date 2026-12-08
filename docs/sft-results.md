# Faroese Post-Training (SFT) Evaluation Results (`sft-suite-v0`, Snapshot: 2026-12-08)

![Faroese post-training overview](../figures/faroese-sft-overview.png)

![Prelude 9B SFT EN+FO Mixing Curve](../figures/faroese-sft-en-fo-mix-curve.png)

This page documents our post-training (SFT / instruct) evaluation baselines, our **Prelude 9B CPT → SFT** sweeps (17/17 monolingual Faroese hyperparameter/data grid + complete 8/8 uniform `LumiOpen/Silo-SFT-v1` EN + 2× `fo-standard-v1` mixing sweep, with FLORES & HPLT4 UTF-8 BPB checks across all 25 checkpoints), and our provisional screening suite ([`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json)), developed for [Issue #4](https://github.com/OpenEuroLLM/faroese-collection/issues/4). All chat runs use 0-shot prompts, 10 bootstrap iterations, and our patched EuroEval fork (`faroese/sft-scorer-fixes@ecb90d5f4`).

- **Structured overview data (baselines + Prelude SFT highlights):** [`results/sft-v0-baselines-20261208.json`](../results/sft-v0-baselines-20261208.json)
- **Complete unfiltered Prelude SFT sweep data (17 mono + 8 EN+FO mix + base-regression + BPB):** [`results/sft-v0-prelude-sweeps-20261208.json`](../results/sft-v0-prelude-sweeps-20261208.json)
- **Provisional `v0` suite manifest:** [`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json)
- **Chart & table tools:** [`scripts/render_sft_results.py`](../scripts/render_sft_results.py), [`scripts/summarize_sft_v0.py`](../scripts/summarize_sft_v0.py), [`scripts/analyze_sft_sweep.py`](../scripts/analyze_sft_sweep.py)

---

## Key Takeaways

1. **Prelude 9B SFT at 99.5% EN / 0.5% FO (`mix-en99p5-fo0p5-lr1e5`) surpasses every tested non-thinking baseline — including `Qwen/Qwen3.5-9B` (`68.3` vs `68.1` Core v0 Avg) and `google/gemma-4-12b-it` (`65.4`):**
   - Starting from **Prelude CPT · LR 1e-5 · 3 passes** (step 7441), monolingual Faroese SFT (`fo-std-lr1e5-ep3-gbs8-lin`) scores **`40.7`** Core v0 Avg (`20.6%` IFEval, `57.3%` BFCL, `44.2` FoQA, `12.40%` RAGTruth).
   - Holding Faroese fixed at **2× `fo-standard-v1`** (`8,742` rows) and expanding the uniform, no-repeat `LumiOpen/Silo-SFT-v1` English sample (`<think>` stripped, decontaminated) at `lr=1e-5` (linear decay) drives a **+27.6 pt** Core v0 Avg climb: `40.7` (100% FO) → `54.7` (50% FO) → `59.4` (25% FO) → `60.9` (10% FO) → `62.3` (5% FO) → `65.7` (2.5% FO) → `65.8` (1.25% FO) → **`68.3`** (0.5% FO, 380k EN):
     - **`mix-en99p5-fo0p5-lr1e5`** achieves **`55.5%`** MultiIFEval Prompt-Strict (beating Gemma 4 12B IT `54.8%` and Apertus 8B IT `41.8%`), **`68.5%`** MultiBFCL Fixed AST (beating Qwen3.5-9B `67.5%`, `99.6%` raw JSON), **`80.9 / 62.9`** FoQA F1 / EM (beating every baseline including Qwen3.5-9B `76.4 / 54.6` and both 32K thinking models), **`1.91%`** RAGTruth hallucination (`0.0%` empty, `98.4%` Faroese diacritics), and **`35.7%`** FoNE Micro-F1 (beating Qwen3.5-9B `29.3%` and Apertus `32.3%`).
   - **Design note (EN-extended, not token-matched):** Each EN+FO mix keeps 2× `fo-standard-v1` (`8,742` rows) and scales EN volume (`1.9k` at 50/50 up to `380k` at 99.5/0.5). The `100% EN / 0% FO` control (`mix-en100-ctrl-lr1e5`, Core v0 Avg **`64.1`**) uses the exact `17,100` EN rows from `90/10` (so it is EN-volume-matched to `90/10`, not to `99.5/0.5`); removing Faroese drops FoNE (`32.8% → 26.7%`, `74.6%` JSON) and PIQA nonp (`83.0% → 82.0%`).
2. **FLORES & HPLT4 UTF-8 BPB (`50/50` complete) gives a razor-sharp overfitting / drift signal:**
   - **Monolingual SFT overfitting detector:** Relative to Parent CPT (`FLORES 1.2932` / `HPLT4 0.6553`), gentle monolingual SFT (`1e-5 × 1–2 ep`, `3e-6 × 3 ep`) actually *lowers* FLORES BPB to **`1.2673–1.2846`** (`HPLT4 0.662–0.672`), whereas overfitting spikes BPB immediately: `1e-5 × 5 ep` jumps to `1.4733 / 0.8282`, `constant` LR jumps to `1.4148 / 0.7677` (`1e-5`) and `1.5969 / 0.9576` (`3e-5`), `3e-5 × 3 ep` jumps to `1.4626 / 0.8466`, and `1e-4 × 3 ep` collapses to **`1.7046 / 1.0840`**.
   - **EN+FO mixing preserves Faroese LM fluency all the way to 0.5% FO (380k EN):** Across the entire EN+FO sweep (`50%` → `0.5%` FO), FLORES BPB stays flat at **`1.2835–1.3083`** (`+0.015` at 380k EN) and HPLT4 BPB stays at **`0.6753–0.6838`** (`+0.027` at 380k EN) — **lower drift than 3-epoch monolingual `fo-standard-v1` (`1.3217 / 0.7025`)**, showing that broad English SFT regularizes against narrow Faroese template overfitting while keeping MultiBLiMP (`98.28%`) and Global PIQA (`35.0% / 84.0%`) above the CPT parent.
3. **Monolingual SFT hyperparameter ablations (`17/17` complete):**
   - **`lr=1e-5` with linear decay to 10%** is the clear optimum on `fo-standard-v1`; `3e-5`, `1e-4`, and constant LR schedules all degrade IFEval, RAGTruth, SIB-200, and BPB.
   - `fo-human-core-v1` alone (`1.2818 / 0.6558` BPB) barely leaves CPT and fails `<|im_end|>` stopping on short Faroese probes; `fo-extended-v1` alone hurts IFEval (`14.7%`), FoQA (`16.0`), RAGTruth (`29.0%`), and BPB (`1.3324 / 0.7174`).
4. **32K thinking mode vs. fast non-thinking screening:**
   - On `Qwen3.5-9B` and `Gemma 4 12B IT`, 32K thinking unlocks `zebra-puzzles-easy-fo` (`0.7% → 87.2%` and `18.2% → 90.4%`) and adds `+20–24` pts on `multi-ifeval-fo`. We keep non-thinking greedy for fast sweep screening and reserve 32K thinking + Zebra for finalists.

![Prelude 9B Monolingual SFT Grid Ablations](../figures/faroese-sft-mono-grid.png)

![Thinking vs Non-Thinking comparison](../figures/faroese-sft-thinking-vs-nonthinking.png)

---

## 1. Overview Results (`sft-suite-v0`, Baselines + Complete Prelude SFT Sweeps)

| Model & Mode | Core v0 Avg ↑ | `multi-ifeval-fo` (Prompt-S / Inst-S / Prompt-L ↑) | `multi-bfcl-fo` (Fixed AST ↑) | `FoQA` (F1 / EM ↑) | `ragtruth-fo` (↓) | `FoNE` (Micro-F1 no-misc ↑) | `zebra-easy` (Puzzle / Cell ↑) | `zebra-hard` (Puzzle / Cell ↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B · 32K thinking** | **73.8** | 84.4 / 86.6 / 86.8 | 70.0% | 67.0 / 49.3 | 1.57% | 60.7% | 87.2% / 89.7% | 28.1% / 53.2% |
| **Gemma 4 12B IT · 32K thinking** | **73.5** | 74.3 / 79.5 / 77.5 | 72.3% | 74.0 / 52.1 | **0.78%**\* | 59.2% | 90.4% / 98.0% | 35.3% / 74.8% |
| **Qwen3.5-9B · no-think (greedy)** | **68.1** | 60.3 / 70.8 / 66.7 | 67.5% | 76.4 / 54.6 | 1.55% | 29.3% | 0.7% / 15.0% | 0.0% / 24.0% |
| **Gemma 4 12B IT · no-think (greedy)** | **65.4** | 54.8 / 66.4 / 61.4 | 70.9% | 70.4 / 44.0 | 5.18% | 46.4% | 18.2% / 45.0% | 0.0% / 31.2% |
| **Apertus 8B Instruct (greedy)** | **47.6** | 41.8 / 52.9 / 44.3 | 32.3% | 68.9 / 45.5 | 3.86% | 32.3% | 0.0% / 0.0% | 0.0% / 0.0% |
| **Llama-3.2-3B Faroese Instruct (exploratory)** | **22.7** | 16.8 / 27.7 / 18.3 | 23.1% | 28.3 / 5.2 | 6.96% | 26.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| **Prelude 9B SFT · 100% EN / 0% FO (17.1k ctrl)** | **64.0** | 51.8 / 62.0 / 53.6 | 61.8% | 78.5 / 61.0 | 2.21% | 26.7% | — | — |
| **Prelude 9B SFT · 99.5% EN / 0.5% FO** | **68.3** | 55.5 / 65.7 / 58.1 | 68.5% | 80.9 / 62.9 | 1.91% | 35.7% | — | — |
| **Prelude 9B SFT · 98.75% EN / 1.25% FO** | **65.8** | 50.4 / 61.1 / 52.8 | 65.5% | 81.4 / 58.9 | 2.35% | 33.1% | — | — |
| **Prelude 9B SFT · 97.5% EN / 2.5% FO** | **65.7** | 51.4 / 61.8 / 53.2 | 64.9% | 80.9 / 63.2 | 2.38% | 33.0% | — | — |
| **Prelude 9B SFT · 95% EN / 5% FO** | **62.3** | 49.1 / 61.2 / 51.2 | 61.6% | 76.1 / 57.0 | 2.03% | 30.5% | — | — |
| **Prelude 9B SFT · 90% EN / 10% FO** | **60.9** | 45.2 / 56.7 / 47.9 | 61.4% | 76.0 / 59.8 | 3.12% | 32.8% | — | — |
| **Prelude 9B SFT · 75% EN / 25% FO** | **59.4** | 44.8 / 56.0 / 46.8 | 58.3% | 75.1 / 58.6 | 4.17% | 29.1% | — | — |
| **Prelude 9B SFT · 50% EN / 50% FO** | **54.7** | 40.4 / 51.2 / 42.5 | 57.9% | 66.0 / 44.7 | 5.83% | 33.9% | — | — |
| **Prelude 9B SFT · Mono fo-std (1e-5, 3ep)** | **40.7** | 20.6 / 31.8 / 21.1 | 57.3% | 44.2 / 17.8 | 12.40% | 38.8% | — | — |
| **Prelude 9B SFT · Mono fo-std (1e-5, 2ep)** | **33.8** | 21.7 / 33.3 / 22.7 | 56.6% | 23.1 / 1.9 | 10.92% | 41.5% | — | — |
| **Prelude 9B SFT · Mono fo-std (3e-6, 3ep)** | **35.1** | 24.1 / 36.8 / 25.3 | 55.4% | 25.8 / 6.9 | 10.59% | 36.8% | — | — |
| **Prelude 9B SFT · Mono fo-human (1e-5, 3ep)** | **35.3** | 24.6 / 36.3 / 27.0 | 56.8% | 24.4 / 0.9 | 8.04% | 40.4% | — | — |
| **Prelude 9B SFT · Mono fo-ext (1e-5, 3ep)** | **29.4** | 14.7 / 26.1 / 15.4 | 57.4% | 16.0 / 1.2 | 29.01% | 34.4% | — | — |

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
| **Prelude 9B SFT · 100% EN / 0% FO (17.1k ctrl)** | 99.6% / 99.6% | 74.6% | 0.0% / 2.5 w | 0.0% / 77.8 w | 98.8% |
| **Prelude 9B SFT · 99.5% EN / 0.5% FO** | 99.6% / 99.6% | 89.5% | 0.0% / 2.7 w | 0.0% / 69.8 w | 98.4% |
| **Prelude 9B SFT · 98.75% EN / 1.25% FO** | 100.0% / 100.0% | 94.5% | 0.0% / 2.9 w | 0.0% / 68.3 w | 96.5% |
| **Prelude 9B SFT · 97.5% EN / 2.5% FO** | 100.0% / 100.0% | 93.4% | 0.0% / 2.5 w | 0.0% / 72.8 w | 97.3% |
| **Prelude 9B SFT · 95% EN / 5% FO** | 99.6% / 99.6% | 85.5% | 0.0% / 2.8 w | 0.0% / 57.9 w | 98.4% |
| **Prelude 9B SFT · 90% EN / 10% FO** | 99.6% / 99.6% | 82.8% | 0.0% / 2.5 w | 0.0% / 61.9 w | 97.7% |
| **Prelude 9B SFT · 75% EN / 25% FO** | 99.6% / 99.6% | 79.7% | 0.0% / 2.3 w | 0.0% / 54.5 w | 97.3% |
| **Prelude 9B SFT · 50% EN / 50% FO** | 99.6% / 99.6% | 87.9% | 0.0% / 4.5 w | 0.0% / 86.1 w | 99.6% |
| **Prelude 9B SFT · Mono fo-std (1e-5, 3ep)** | 99.2% / 99.2% | 99.6% | 0.0% / 8.4 w | 0.0% / 160.9 w | 99.6% |
| **Prelude 9B SFT · Mono fo-std (1e-5, 2ep)** | 98.4% / 98.4% | 99.6% | 0.0% / 13.7 w | 0.0% / 222.0 w | 100.0% |
| **Prelude 9B SFT · Mono fo-std (3e-6, 3ep)** | 98.8% / 98.8% | 95.7% | 0.0% / 12.6 w | 0.0% / 215.5 w | 98.8% |
| **Prelude 9B SFT · Mono fo-human (1e-5, 3ep)** | 98.8% / 98.8% | 96.1% | 0.0% / 14.0 w | 0.0% / 138.9 w | 99.2% |
| **Prelude 9B SFT · Mono fo-ext (1e-5, 3ep)** | 98.8% / 98.8% | 89.8% | 0.0% / 12.0 w | 0.0% / 125.4 w | 99.6% |

---

## 3. Prelude 9B SFT Sweep Results, Base-Regression & Faroese BPB Checks

All Prelude SFT checkpoints start from **Prelude CPT · LR 1e-5 · 3 passes** (step 7441; `qwen3p5-tools-nothink`, `seq_len=4096`, `seed=4242`). Completion-mode base-regression (`public-harness-v2` + `sib200-7shot-v1`) and FP32 UTF-8 BPB (`flores-fo-lm-v1` + `hplt4-fo-lm-v1`, context 2048, stride 256, `bos_token_id=1`) anchors:

- **Prelude base · 9B:** `MultiBLiMP 81.47%` · `PIQA par / nonp 25.24% / 67.00%` · `SIB-200 7-shot 86.27%` · `FLORES BPB 2.5328` · `HPLT4 BPB 1.6062`
- **Prelude CPT · LR 1e-5 · 3 passes (SFT parent):** `MultiBLiMP 97.41%` · `PIQA par / nonp 33.01% / 83.00%` · `SIB-200 7-shot 87.75%` · `FLORES BPB 1.2932` · `HPLT4 BPB 0.6553`

### 3a. Uniform `LumiOpen/Silo-SFT-v1` EN + 2× `fo-standard-v1` Mixing Sweep (`prelude-sft-en-fo-mix-v1`, 8/8 Complete)

Fixed `lr=1e-5`, linear decay to 10%, 1 epoch over each EN-extended mix (2× `fo-standard-v1` = `8,742` rows + uniform no-repeat EN sample from `LumiOpen/Silo-SFT-v1`, `<think>` stripped, decontaminated against `cpt-prelude-megacrawl-v1/exclusion`).

| Arm | Target Mix | Core v0 Avg ↑ | IFEval (P-S / I-S / P-L) ↑ | BFCL AST ↑ | FoQA (F1 / EM) ↑ | RAGTruth ↓ (avgW / empty%) | FoNE F1 ↑ (JSON%) | MultiBLiMP ↑ | PIQA par / nonp ↑ | SIB-200 ↑ | FLORES BPB ↓ | HPLT4 BPB ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mix-en50-fo50-lr1e5` | 50% EN / 50% FO (1.9k EN) | 54.7 | 40.44 / 51.22 / 42.45 | 57.85% | 65.95 / 44.67 | 5.83% (86.1w / 0.0%) | 33.89% (87.9%) | 98.71% | 29.13% / 81.00% | 86.27% | 1.2835 | 0.6760 |
| `mix-en75-fo25-lr1e5` | 75% EN / 25% FO (5.7k EN) | 59.4 | 44.78 / 55.97 / 46.81 | 58.32% | 75.09 / 58.62 | 4.17% (54.5w / 0.0%) | 29.11% (79.7%) | 98.71% | 32.04% / 84.00% | 85.29% | 1.2906 | 0.6801 |
| `mix-en90-fo10-lr1e5` | 90% EN / 10% FO (17.1k EN) | 60.9 | 45.18 / 56.72 / 47.90 | 61.41% | 76.04 / 59.79 | 3.12% (61.9w / 0.0%) | 32.78% (82.8%) | 98.71% | 32.04% / 83.00% | 84.31% | 1.3034 | 0.6838 |
| `mix-en95-fo05-lr1e5` | 95% EN / 5% FO (36.2k EN) | 62.3 | 49.08 / 61.18 / 51.22 | 61.64% | 76.14 / 57.02 | 2.03% (57.9w / 0.0%) | 30.52% (85.5%) | 98.28% | 32.04% / 84.00% | 84.80% | 1.3005 | 0.6778 |
| `mix-en97p5-fo2p5-lr1e5` | 97.5% EN / 2.5% FO (74.4k EN) | 65.7 | 51.36 / 61.77 / 53.17 | 64.88% | 80.91 / 63.17 | 2.38% (72.8w / 0.0%) | 33.00% (93.4%) | 97.84% | 36.89% / 85.00% | 83.82% | 1.3023 | 0.6804 |
| `mix-en98p75-fo1p25-lr1e5` | 98.75% EN / 1.25% FO (150.8k EN) | 65.8 | 50.44 / 61.10 / 52.75 | 65.55% | 81.36 / 58.92 | 2.35% (68.3w / 0.0%) | 33.14% (94.5%) | 98.28% | 35.92% / 82.00% | 83.33% | 1.3055 | 0.6753 |
| `mix-en99p5-fo0p5-lr1e5` | 99.5% EN / 0.5% FO (380k EN) | 68.3 | 55.45 / 65.74 / 58.09 | 68.52% | 80.90 / 62.89 | 1.91% (69.8w / 0.0%) | 35.67% (89.5%) | 98.28% | 34.95% / 84.00% | 83.33% | 1.3083 | 0.6819 |
| `mix-en100-ctrl-lr1e5` | 100% EN / 0% FO (17.1k EN ctrl) | 64.0 | 51.82 / 61.98 / 53.65 | 61.84% | 78.49 / 61.02 | 2.21% (77.8w / 0.0%) | 26.74% (74.6%) | 97.84% | 30.10% / 82.00% | 84.31% | 1.2884 | 0.6611 |

### 3b. Complete Monolingual Faroese SFT Grid (`prelude-sft-fo-mono-grid-v1`, 17/17 Complete)

| Arm | Dataset | LR / Ep / GBS / Decay | Val loss ↓ | Core v0 Avg ↑ | IFEval (P-S / I-S / P-L) ↑ | BFCL AST ↑ | FoQA (F1 / EM) ↑ | RAGTruth ↓ (avgW / empty%) | FoNE F1 ↑ (JSON%) | MultiBLiMP ↑ | PIQA par / nonp ↑ | SIB-200 ↑ | FLORES BPB ↓ | HPLT4 BPB ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fo-std-lr1e5-ep3-gbs8-lin` | `fo-standard-v1` | 1e-05 / 3 / 8 / linear | 1.551 | 40.7 | 20.61 / 31.83 / 21.11 | 57.34% | 44.21 / 17.81 | 12.40% (160.9w / 0.0%) | 38.76% (99.6%) | 97.84% | 33.01% / 83.00% | 86.76% | 1.3217 | 0.7025 |
| `fo-std-lr1e5-ep2-gbs8-lin` | `fo-standard-v1` | 1e-05 / 2 / 8 / linear | 1.434 | 33.8 | 21.74 / 33.29 / 22.73 | 56.60% | 23.05 / 1.95 | 10.92% (222.0w / 0.0%) | 41.52% (99.6%) | 98.71% | 30.10% / 81.00% | 87.25% | 1.2673 | 0.6721 |
| `fo-std-lr1e5-ep1-gbs8-lin` | `fo-standard-v1` | 1e-05 / 1 / 8 / linear | 1.487 | 33.9 | 21.78 / 33.69 / 23.19 | 56.21% | 23.80 / 1.18 | 12.71% (233.6w / 0.0%) | 40.00% (99.6%) | 98.28% | 32.04% / 82.00% | 87.25% | 1.2693 | 0.6674 |
| `fo-std-lr1e5-ep5-gbs8-lin` | `fo-standard-v1` | 1e-05 / 5 / 8 / linear | 1.911 | 39.3 | 22.79 / 32.78 / 23.84 | 55.62% | 39.44 / 11.53 | 17.96% (149.1w / 0.0%) | 40.23% (96.9%) | 95.26% | 31.07% / 80.00% | 84.31% | 1.4733 | 0.8282 |
| `fo-std-lr3e6-ep3-gbs8-lin` | `fo-standard-v1` | 3e-06 / 3 / 8 / linear | 1.493 | 35.1 | 24.09 / 36.83 / 25.30 | 55.43% | 25.83 / 6.93 | 10.59% (215.5w / 0.0%) | 36.82% (95.7%) | 97.84% | 32.04% / 84.00% | 87.75% | 1.2846 | 0.6620 |
| `fo-std-lr3e5-ep1-gbs8-lin` | `fo-standard-v1` | 3e-05 / 1 / 8 / linear | 1.480 | 34.3 | 16.56 / 26.58 / 17.21 | 55.16% | 31.20 / 2.91 | 19.18% (234.8w / 0.0%) | 34.56% (97.7%) | 98.71% | 31.07% / 82.00% | 87.75% | 1.2717 | 0.7104 |
| `fo-std-lr3e5-ep2-gbs8-lin` | `fo-standard-v1` | 3e-05 / 2 / 8 / linear | 1.456 | 35.7 | 13.29 / 24.14 / 13.54 | 55.23% | 38.48 / 8.65 | 13.24% (147.7w / 0.0%) | 37.38% (98.8%) | 98.71% | 38.83% / 81.00% | 85.78% | 1.2737 | 0.7166 |
| `fo-std-lr3e5-ep3-gbs8-lin` | `fo-standard-v1` | 3e-05 / 3 / 8 / linear | 1.828 | 37.5 | 12.75 / 21.55 / 13.54 | 56.72% | 42.96 / 16.27 | 27.04% (99.4w / 0.0%) | 33.01% (99.6%) | 97.84% | 37.86% / 79.00% | 83.82% | 1.4626 | 0.8466 |
| `fo-std-lr1e4-ep3-gbs8-lin` | `fo-standard-v1` | 1e-04 / 3 / 8 / linear | 2.168 | 22.4 | 7.55 / 14.76 / 8.11 | 35.08% | 24.65 / 1.05 | 34.34% (92.6w / 0.0%) | 21.45% (87.9%) | 93.97% | 33.01% / 75.00% | 83.33% | 1.7046 | 1.0840 |
| `fo-std-lr1e5-ep3-gbs16-lin` | `fo-standard-v1` | 1e-05 / 3 / 16 / linear | 1.531 | 34.3 | 20.13 / 32.27 / 21.19 | 56.68% | 25.96 / 1.18 | 12.28% (214.9w / 0.0%) | 39.79% (98.8%) | 98.28% | 33.01% / 83.00% | 86.76% | 1.3026 | 0.6878 |
| `fo-std-lr1e5-ep3-gbs32-lin` | `fo-standard-v1` | 1e-05 / 3 / 32 / linear | 1.508 | 34.6 | 20.82 / 34.16 / 21.64 | 56.56% | 26.33 / 2.09 | 12.72% (233.1w / 0.0%) | 39.23% (96.9%) | 97.84% | 33.01% / 84.00% | 87.75% | 1.2817 | 0.6734 |
| `fo-std-lr1e5-ep3-gbs8-const` | `fo-standard-v1` | 1e-05 / 3 / 8 / constant | 1.711 | 37.7 | 20.69 / 30.57 / 20.84 | 55.04% | 37.35 / 11.27 | 17.73% (135.3w / 0.0%) | 39.26% (98.8%) | 97.41% | 33.01% / 80.00% | 84.31% | 1.4148 | 0.7677 |
| `fo-std-lr3e5-ep3-gbs8-const` | `fo-standard-v1` | 3e-05 / 3 / 8 / constant | 2.068 | 36.8 | 13.46 / 22.16 / 13.92 | 57.62% | 39.29 / 10.87 | 31.28% (109.5w / 0.0%) | 36.22% (99.6%) | 95.69% | 37.86% / 76.00% | 82.84% | 1.5969 | 0.9576 |
| `fo-human-lr1e5-ep3-gbs8-lin` | `fo-human-core-v1` | 1e-05 / 3 / 8 / linear | 1.416 | 35.3 | 24.65 / 36.33 / 27.04 | 56.80% | 24.37 / 0.92 | 8.04% (138.9w / 0.0%) | 40.43% (96.1%) | 97.41% | 33.98% / 82.00% | 85.78% | 1.2818 | 0.6558 |
| `fo-human-lr3e5-ep3-gbs8-lin` | `fo-human-core-v1` | 3e-05 / 3 / 8 / linear | 1.485 | 35.2 | 23.35 / 37.64 / 25.77 | 56.64% | 25.52 / 0.00 | 9.19% (226.1w / 0.0%) | 36.61% (100.0%) | 97.41% | 32.04% / 81.00% | 86.76% | 1.2897 | 0.6972 |
| `fo-ext-lr1e5-ep3-gbs8-lin` | `fo-extended-v1` | 1e-05 / 3 / 8 / linear | 1.334 | 29.4 | 14.74 / 26.12 / 15.39 | 57.38% | 16.01 / 1.18 | 29.01% (125.4w / 0.0%) | 34.37% (89.8%) | 96.98% | 34.95% / 80.00% | 87.25% | 1.3324 | 0.7174 |
| `fo-ext-lr3e5-ep3-gbs8-lin` | `fo-extended-v1` | 3e-05 / 3 / 8 / linear | 1.529 | 31.7 | 12.94 / 21.37 / 14.80 | 53.20% | 28.94 / 1.18 | 33.26% (108.3w / 0.0%) | 38.53% (95.7%) | 96.98% | 43.69% / 75.00% | 84.31% | 1.4372 | 0.8397 |

---

## 4. Upstream EuroEval Scorer Fixes Applied (`faroese/sft-scorer-fixes@ecb90d5f4`)

1. **`multi-bfcl-fo`:** Aligned `scoring_dataset` order, enforced official BFCL strict AST optional/extra-arg validation, and stripped markdown fences for reasoning models.
2. **`multi-ifeval-fo`:** Switched word counting to `RegexpTokenizer(r"\w+")` and emitted all 4 canonical IFEval metrics.
3. **`zebra-puzzles-easy/hard-fo`:** Required exact house-key matching, penalized overcomplete attribute sets, and handled nested JSON lists safely.
4. **Reasoning-mode overrides:** Added `EUROEVAL_REASONING_MAX_TOKENS`, `EUROEVAL_TEMPERATURE`, and `EUROEVAL_TOP_P` paired with vLLM `--reasoning-parser`.

---

## 5. Next Steps Toward `sft-suite-v1`

- Run a `380k` EN-only control (matched to `99.5/0.5`) and test pushing English scale further (or adding `fo-extended-v1` alongside `fo-standard-v1` at the ~0.5%–2.5% FO sweet spot).
- Run finalist evaluations on top checkpoints (chat-mode `GSM-Symbolic` / `BOUQuET` / `FLORES-200`, `sib200-7shot-v2`, English capability retention checks, and 32K thinking + Zebra for thinking-trained variants).
