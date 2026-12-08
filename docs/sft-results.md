# Faroese Post-Training (SFT) Evaluation Results (`sft-suite-v0`, Snapshot: 2026-12-08)

![Faroese post-training overview](../figures/faroese-sft-overview.png)

This page documents our initial post-training (SFT / instruct) evaluation baselines and provisional screening suite ([`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json)), developed for [Issue #4](https://github.com/OpenEuroLLM/faroese-collection/issues/4). All six baseline runs use 0-shot chat prompts, 10 bootstrap iterations, and our patched EuroEval fork (`faroese/sft-scorer-fixes@ecb90d5f4`) correcting four upstream scorer bugs discovered during audit and Step 1 error analysis.

- **Structured baseline data:** [`results/sft-v0-baselines-20261208.json`](../results/sft-v0-baselines-20261208.json)
- **Provisional `v0` suite manifest:** [`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json)
- **Step 1 broad sweep config:** [`configs/sft-sweep-v1.json`](../configs/sft-sweep-v1.json)
- **Chart & table tools:** [`scripts/render_sft_results.py`](../scripts/render_sft_results.py), [`scripts/summarize_sft_v0.py`](../scripts/summarize_sft_v0.py), [`scripts/analyze_sft_sweep.py`](../scripts/analyze_sft_sweep.py)

---

## Key Takeaways

1. **Fast `v0` core tasks separate instruct models cleanly in ~12–15 min/checkpoint (non-thinking greedy):**
   - **`multi-ifeval-fo`** (Prompt-Strict `60.3%` Qwen3.5 → `54.8%` Gemma 4 → `41.8%` Apertus → `16.8%` Llama-3.2-3B-FO), **`multi-bfcl-fo`** (Fixed AST `70.9%` → `67.5%` → `32.3%` → `23.1%`), and **`FoQA`** (`76.4` → `70.4` → `68.9` → `28.3` F1) show strong, monotonic discrimination.
2. **32K thinking mode dramatically transforms logical reasoning, instruction following, and NER:**
   - On **`zebra-puzzles-easy-fo`**, whole-puzzle accuracy jumps from **`0.7% → 87.2%`** (`Qwen3.5-9B`) and **`18.2% → 90.4%`** (`Gemma 4 12B IT`); on **`zebra-puzzles-hard-fo`**, from **`0.0% → 28.1%`** and **`0.0% → 35.3%`**.
   - On **`multi-ifeval-fo`**, Prompt-Strict accuracy jumps **`+24.1` pts** on `Qwen3.5-9B` (`60.3% → 84.4%`) and **`+19.5` pts** on `Gemma 4 12B IT` (`54.8% → 74.3%`).
   - On **`FoNE`** (0-shot chat JSON), micro-F1 (no-misc) jumps **`+31.4` pts** on `Qwen3.5-9B` (`29.3% → 60.7%`) and **`+12.9` pts** on `Gemma 4 12B IT` (`46.4% → 59.2%`).
   - Because 32K thinking takes ~1.5–4 hours/model, we keep **`sft-suite-v0` non-thinking greedy** (~12–15 min/checkpoint) for fast SFT grid screening and reserve **32K thinking + Zebra puzzles** for top finalists.
3. **Diagnostic pairing caught a real caveat on `ragtruth-fo`:**
   - Token-level hallucination rates are compressed (`0.8%–7.0%`) because the denominator counts all answer tokens across ~100-word answers. A synthetic sensitivity probe on the cached `mmBERT-small-...-ragtruth-fo` detector confirmed it is genuinely sensitive (**4.8%** flagged on grounded Faroese paraphrase vs. **65.5%** on contradicted facts vs. **90.9%** on unrelated text).
   - Pairing `ragtruth-fo` with `empty%` and `avgWords` caught that `Gemma 4 12B IT` (32K thinking) had **10.2% empty answers** (compared to `0.0%` non-thinking and `1.2%` on Qwen3.5 thinking), explaining part of its low `0.78%` rate.

![Thinking vs Non-Thinking comparison](../figures/faroese-sft-thinking-vs-nonthinking.png)

---

## 1. Complete Baseline Results (`sft-suite-v0`, Fixed Scorers)

| Model & Mode | Core v0 Avg ↑ | `multi-ifeval-fo` (Prompt-S / Inst-S / Prompt-L ↑) | `multi-bfcl-fo` (Fixed AST ↑) | `FoQA` (F1 / EM ↑) | `ragtruth-fo` (↓) | `FoNE` (Micro-F1 no-misc ↑) | `zebra-easy` (Puzzle / Cell ↑) | `zebra-hard` (Puzzle / Cell ↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B · 32K thinking** | **73.8** | **84.4 / 86.6 / 86.8** | 70.0% | 67.0 / 49.3 | 1.57% | **60.7%** | 87.2% / 89.7% | 28.1% / 53.2% |
| **Gemma 4 12B IT · 32K thinking** | **73.5** | 74.3 / 79.5 / 77.5 | **72.3%** | 74.0 / 52.1 | **0.78%*** | 59.2% | **90.4% / 98.0%** | **35.3% / 74.8%** |
| **Qwen3.5-9B · no-think (greedy)** | **68.1** | 60.3 / 70.8 / 66.7 | 67.5% | **76.4 / 54.6** | 1.55% | 29.3% | 0.7% / 15.0% | 0.0% / 24.0% |
| **Gemma 4 12B IT · no-think (greedy)** | **65.4** | 54.8 / 66.4 / 61.4 | 70.9% | 70.4 / 44.0 | 5.18% | 46.4% | 18.2% / 45.0% | 0.0% / 31.2% |
| **Apertus 8B Instruct (greedy)** | **47.6** | 41.8 / 52.9 / 44.3 | 32.3% | 68.9 / 45.5 | 3.86% | 32.3% | 0.0% / 0.0% | 0.0% / 0.0% |
| **Llama-3.2-3B Faroese Instruct** *(exploratory)* | **22.7** | 16.8 / 27.7 / 18.3 | 23.1% | 28.3 / 5.3 | 6.96% | 26.0% | 0.0% / 0.0% | 0.0% / 0.0% |

*Notes:*
- **Core v0 Avg** = unweighted mean of `multi-ifeval-fo` Prompt-Strict, `multi-bfcl-fo` Fixed AST, and `FoQA` F1.
- `*` `Gemma 4 12B IT` (32K thinking) had `10.2%` empty answers on `ragtruth-fo` (see Table 2).
- `Llama-3.2-3B Faroese Instruct` (`OpenGenerativeAI/Llama-3.2-3B-Faroese-Instruct-16bit`) has undisclosed training-data and benchmark-overlap provenance; retained only as an exploratory Faroese-adapted reference.

---

## 2. Format, JSON-Validity, Length & Refusal Diagnostics

| Model & Mode | `multi-bfcl-fo` JSON (Raw / Fenced) | `FoNE` Raw JSON | `FoQA` Preamble / Avg Words | `ragtruth-fo` Empty / Avg Words | `ragtruth-fo` FO Diacritics |
|---|---:|---:|---:|---:|---:|
| **Qwen3.5-9B · 32K thinking** | 79.3% / 97.7% | 99.2% | — | 1.2% / 113.8 w | — |
| **Gemma 4 12B IT · 32K thinking** | 0.0% / 99.6% | 0.0% *(fenced)* | — | **10.2%** / 88.1 w | — |
| **Qwen3.5-9B · no-think (greedy)** | 99.6% / 99.6% | **79.7%** | 0.0% / 2.7 w | 0.0% / 115.7 w | 100.0% |
| **Gemma 4 12B IT · no-think (greedy)** | 100.0% / 100.0% | 96.5% | 0.8% / 3.1 w | 0.0% / 99.2 w | 96.9% |
| **Apertus 8B Instruct (greedy)** | 99.6% / 99.6% | 98.4% | 0.0% / 3.0 w | 3.1% / 117.6 w | 96.9% |
| **Llama-3.2-3B Faroese Instruct** | 99.2% / 99.2% | 91.0% | **21.1%** / 7.3 w | 0.0% / 49.2 w | 98.8% |

---

## 3. Upstream EuroEval Scorer Fixes Applied (`faroese/sft-scorer-fixes@ecb90d5f4`)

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

## 4. Next Steps Toward `sft-suite-v1`

- Screen our Prelude SFT hyperparameter/data grids using fast **`sft-suite-v0`** (`multi-ifeval-fo`, `multi-bfcl-fo`, `FoQA`, `ragtruth-fo`, `FoNE`, non-thinking greedy) plus optional ~3-min completion-mode regression checks (`MultiBLiMP-fo`, `Global PIQA`, `SIB-200 7-shot`).
- Run the remaining Step 1 sweep probes (`SIB-200` and `Global PIQA` 0-shot chat vs. completion, chat-mode `GSM-Symbolic` / `BOUQuET` / `FLORES-200`, and thinking-token budget cutoff curves from 2K–32K) before pruning to the final `configs/sft-suite-v1.json`.
