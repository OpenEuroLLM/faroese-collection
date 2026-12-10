# Faroese Post-Training (SFT) Evaluation Results (`sft-suite-v0` + Generative Suite, Snapshot: 2026-12-10)

![Faroese post-training overview](../figures/faroese-sft-overview.png)

This page tracks our post-training (SFT / instruct) evaluation results across our **Prelude 9B CPT + SFT English/Faroese mix ladder** and open instruct baselines ([Issue #4](https://github.com/OpenEuroLLM/faroese-collection/issues/4)). It combines:

1. **Chat Instruction, Tool-Use, QA & Grounding (`sft-suite-v0`):** Patched EuroEval (`faroese/sft-scorer-fixes@ecb90d5f4`, 0-shot chat, 10 bootstrap iterations) covering `multi-ifeval-fo` (4 canonical metrics), `multi-bfcl-fo` (strict AST + markdown-fence stripping), `FoQA`, `ragtruth-fo`, `FoNE`, and finalist `zebra-puzzles-easy/hard-fo`.
2. **Generative Faroese Translation & Math (`sft-gen-chat-0shot-v1`):** Chat 0-shot `BOUQuET` EN→FO (`504` sentences + `120` paragraphs, native `chrF++`), `FLORES-200` EN→FO (`1,012` `devtest`, corpus `chrF`), and `GSM-Symbolic` (`fao`, `100` original + `2,000` synthetic, strict EM) via [`scripts/run_sft_generative.py`](../scripts/run_sft_generative.py).
3. **GlotLID Language-Compliance & Drift Diagnostics:** Pinned `cis-lmu/glotlid@e9592e0` (`fao_Latn%`, `eng_Latn%`, `dan_Latn%` / `isl_Latn%`) via [`scripts/score_lid_drift.py`](../scripts/score_lid_drift.py).
4. **Permanent Pretraining-Holdout BPB:** Tokenizer-agnostic FP32 UTF-8 bits-per-byte on `flores-fo-lm-v1` (`256` sentences) and `hplt4-fo-lm-v1` (`3,103` docs, explicitly held out from both our HPLT4 and `OpenEuroLLM-faroese` CPT mixes).

- **Archived Hugging Face weights:** [`openeurollm/prelude-fo-sft`](https://huggingface.co/openeurollm/prelude-fo-sft) (`main` = [`mix-en99p5-fo0p5-lr1e5`](https://huggingface.co/openeurollm/prelude-fo-sft/tree/mix-en99p5-fo0p5-lr1e5); all 9 EN/FO mix ladder runs on branches `mix-*` and all 17 monolingual grid runs on branches `fo-*`; parent CPT checkpoint at [`openeurollm/prelude-fo-base@hplt4-lr1e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-3ep)).
- **Structured results JSON:** [`results/sft-v0-scores-20261209.json`](../results/sft-v0-scores-20261209.json) (initial baseline-only snapshot retained in [`results/sft-v0-baselines-20261208.json`](../results/sft-v0-baselines-20261208.json))
- **Suite manifests & scripts:** [`configs/sft-suite-v0.json`](../configs/sft-suite-v0.json), [`scripts/render_sft_results.py`](../scripts/render_sft_results.py), [`scripts/run_sft_generative.py`](../scripts/run_sft_generative.py), [`scripts/score_lid_drift.py`](../scripts/score_lid_drift.py), [`scripts/summarize_sft_v0.py`](../scripts/summarize_sft_v0.py)

---

## Key Takeaways

1. **Heavy English SFT at conservative LR (`1e-5`) strongly improves instruction/tool following without damaging generative Faroese — continuing up to `99.75% EN / 0.25% FO`:**
   - Across the Prelude 9B EN/FO SFT mix ladder (`50%` → `99.75%` English, keeping 2× `fo-standard-v1` fixed and extending English `Silo-SFT-v1` up to `760.2k` examples), Core v0 Avg climbs monotonically **`54.7 → 68.7`** (passing `Qwen3.5-9B` no-think `68.1` and `Gemma 4 12B IT` no-think `65.4`): `multi-ifeval-fo` Prompt-Strict rises **`40.4% → 57.0%`**, `multi-bfcl-fo` rises **`57.9% → 68.5%`**, `FoQA` rises **`66.0 → 80.7` F1** (new high **`64.1` EM**), and `ragtruth-fo` drops **`5.83% → 2.03%`** (`1.91%` at `99.5%` EN).
   - On pure EN→FO generative translation (zero Faroese in the prompt), `mix-en99p5` (`46.1 / 49.7` BOUQuET chrF++, `52.3` FLORES chrF) and `mix-en100-ctrl` (`46.0 / 49.4` BOUQuET, `52.9` FLORES) hold **+10 to +20 points above open instruct baselines** (`Qwen3.5-9B`, `Apertus 8B IT`, `Gemma 4 12B IT`), while permanent `HPLT4 BPB` stays steady at **`0.661–0.694`** (`0.694` at `99.75%` EN, up `+0.012` vs. `99.5%` EN) and `GSM-Symbolic` Faroese CoT remains **`99.2%–100.0%` Faroese** (`73–78%` synthetic EM). Generative translation/GSM for `99.75%` EN is pending; two further halvings (`0.125%` and `0.0625%` FO) are paused cleanly at resumable checkpoints (`iter_0005000/5963` and `iter_0008000/11922`).
2. **Unprompted English drift on open-ended Faroese instructions (`multi-ifeval-fo`) peaked at `5.5%–5.9%` around `97.5%–99.5%` EN and actually eased at `99.75%` EN (`3.4%`):**
   - GlotLID English drift climbed from **`1.9%–2.1%`** (at `25%–50%` FO) to **`5.5%–5.9%`** (at `0.5%–2.5%` FO and `100%` EN control), then dropped back to **`3.4%`** (`90.2%` `fao_Latn`) at `99.75%` EN / `0.25%` FO, while Nordic (`da`/`is`) drift stayed **`0.0%–0.8%`** across every Prelude SFT arm (versus **`5.9%–7.1%`** on `Gemma 4 12B IT`). This provides a crisp, deterministic reward target for RL.
3. **32K thinking mode transforms logical reasoning, instruction following, and NER:**
   - On `Qwen3.5-9B` and `Gemma 4 12B IT`, enabling 32K thinking with `--generative-type reasoning` and vLLM reasoning parsers lifts `zebra-easy` puzzle accuracy from **`0.7% → 87.2%`** and **`18.2% → 90.4%`**, `zebra-hard` from **`0.0% → 28.1% / 35.3%`**, `multi-ifeval-fo` Prompt-Strict by **`+19.5` to `+24.1` pts**, and `FoNE` by **`+12.9` to `+31.4` pts**.

![Prelude SFT EN/FO mix trade-off](../figures/faroese-sft-en-fo-mix-tradeoff.png)

---

## 1. Chat Instruction, Tool-Use, QA, Grounding & GlotLID Drift

| Model / SFT Mix | Core v0 Avg ↑ | `multi-ifeval-fo` (P-S / I-S / P-L ↑) | `multi-bfcl-fo` (Fixed AST ↑) | `FoQA` (F1 / EM ↑) | `ragtruth-fo` (↓) | `FoNE` (Micro-F1 no-misc ↑) | IFEval Drift ↓ (Non-FO / EN / DA+IS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Prelude SFT · 50% EN / 50% FO** | **54.7** | 40.4 / 51.2 / 42.5 | 57.9% | 66.0 / 44.7 | 5.83% | 33.9% | **6.1%** / 2.1% / 0.2% |
| **Prelude SFT · 75% EN / 25% FO** | **59.4** | 44.8 / 56.0 / 46.8 | 58.3% | 75.1 / 58.6 | 4.17% | 29.1% | 7.5% / **1.9%** / 0.2% |
| **Prelude SFT · 90% EN / 10% FO** | **60.9** | 45.2 / 56.7 / 47.4 | 61.4% | 76.0 / 59.8 | 3.12% | 32.8% | 10.3% / 3.8% / 0.4% |
| **Prelude SFT · 95% EN / 5% FO** | **62.3** | 49.1 / 59.8 / 51.4 | 61.6% | 76.1 / 60.0 | 2.03% | 32.4% | 10.9% / 4.2% / 0.8% |
| **Prelude SFT · 97.5% EN / 2.5% FO** | **65.7** | 51.4 / 61.8 / 54.0 | 64.9% | 80.9 / 61.2 | 2.38% | 33.1% | 11.1% / 5.7% / **0.0%** |
| **Prelude SFT · 98.75% EN / 1.25% FO** | **65.8** | 50.4 / 60.6 / 52.8 | 65.5% | **81.4 / 63.0** | 2.35% | 34.4% | 12.8% / 5.7% / 0.6% |
| **Prelude SFT · 99.5% EN / 0.5% FO** | **68.3** | 55.5 / 65.7 / 58.1 | **68.5%** | 80.9 / 62.9 | **1.91%** | **35.7%** | 12.6% / 5.5% / 0.8% |
| **Prelude SFT · 99.75% EN / 0.25% FO** | **68.7** | **57.0 / 67.0 / 59.1** | **68.5%** | 80.7 / **64.1** | 2.03% | 35.3% | 9.9% / 3.4% / 0.8% |
| **Prelude SFT · 100% EN control** | **64.0** | 51.8 / 62.0 / 53.7 | 61.8% | 78.5 / 61.0 | 2.21% | 26.7% | 11.3% / 5.9% / **0.0%** |
| **Qwen3.5-9B · 32K thinking** | **73.8** | **84.4 / 86.6 / 86.8** | 70.0% | 67.0 / 49.3 | 1.57% | **60.7%** | 13.2% / 0.8% / 3.6% |
| **Gemma 4 12B IT · 32K thinking** | **73.5** | 74.3 / 79.5 / 77.5 | **72.3%** | 74.0 / 52.1 | **0.78%*** | 59.2% | 25.6% / 1.1% / 5.9% |
| **Qwen3.5-9B · no-think (greedy)** | **68.1** | 60.3 / 70.8 / 66.7 | 67.5% | 76.4 / 54.6 | 1.55% | 29.3% | 9.8% / 1.7% / 1.7% |
| **Gemma 4 12B IT · no-think (greedy)** | **65.4** | 54.8 / 66.4 / 61.4 | 70.9% | 70.4 / 44.0 | 5.18% | 46.4% | 26.4% / 1.1% / 7.1% |
| **Apertus 8B Instruct (greedy)** | **47.6** | 41.8 / 52.9 / 44.3 | 32.3% | 68.9 / 45.5 | 3.86% | 32.3% | 8.0% / 1.7% / 1.5% |
| **Llama-3.2-3B Faroese Instruct** *(exploratory)* | **22.7** | 16.8 / 27.7 / 18.3 | 23.1% | 28.3 / 5.3 | 6.96% | 26.0% | 6.3% / 0.8% / 0.8% |
| **DeepSeek V4.1 Flash 1017 · no-think** *(possible synthesis model)* | — | — | — | **84.0** / — | — | — | — |

*Notes:* **Core v0 Avg** = unweighted mean of `multi-ifeval-fo` Prompt-Strict, `multi-bfcl-fo` Fixed AST, and `FoQA` F1. `*` `Gemma 4 12B IT` (32K thinking) had `10.2%` empty answers on `ragtruth-fo` (vs. `0.0%` non-thinking and `1.2%` on Qwen3.5 thinking).

---

## 2. Generative Faroese Translation, Math & Permanent Holdout BPB

All models run 0-shot chat prompts (`sft-gen-chat-0shot-v1`, `enable_thinking=false`, greedy `temp=0`). Chatty preamble rate on `BOUQuET` and `FLORES-200` is **0.0%** across all 12 evaluated models.

| Model / SFT Mix | `BOUQuET sent` (chrF++ ↑) | `BOUQuET para` (chrF++ ↑) | `FLORES-200` EN→FO (chrF ↑) | `GSM-Sym` orig / synth (strict EM ↑) | GSM CoT GlotLID (FO% / EN%) | `FLORES` BPB ↓ | `HPLT4` BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Prelude SFT · 50% EN / 50% FO** | 45.1 | 48.4 | 51.9 | **84.0** / 77.0 | 99.8% / 0.0% | **1.283** | 0.676 |
| **Prelude SFT · 75% EN / 25% FO** | 44.7 | 47.4 | 51.3 | 80.0 / 75.7 | 99.4% / 0.0% | 1.291 | 0.680 |
| **Prelude SFT · 90% EN / 10% FO** | 45.0 | 48.6 | 52.0 | 80.0 / 73.2 | **100.0%** / 0.0% | 1.303 | 0.684 |
| **Prelude SFT · 95% EN / 5% FO** | 45.7 | 48.9 | 52.4 | 82.0 / 73.8 | 99.9% / 0.0% | 1.300 | 0.678 |
| **Prelude SFT · 97.5% EN / 2.5% FO** | 45.8 | 49.0 | 51.9 | 78.0 / 75.8 | 99.8% / 0.0% | 1.302 | 0.680 |
| **Prelude SFT · 98.75% EN / 1.25% FO** | 45.6 | 48.8 | 52.2 | 78.0 / **77.8** | 99.5% / 0.0% | 1.306 | 0.675 |
| **Prelude SFT · 99.5% EN / 0.5% FO** | **46.1** | **49.7** | 52.3 | 76.0 / 74.7 | 99.2% / 0.0% | 1.308 | 0.682 |
| **Prelude SFT · 99.75% EN / 0.25% FO** | — *(pending)* | — *(pending)* | — *(pending)* | — *(pending)* | — *(pending)* | 1.327 | 0.694 |
| **Prelude SFT · 100% EN control** | 46.0 | 49.4 | **52.9** | 80.0 / 75.5 | 99.3% / 0.0% | 1.288 | **0.661** |
| **Qwen3.5-9B · 32K thinking** *(8K gen cap†)* | 23.8 | 20.4 | 22.9 | 89.0 / 62.6 | 65.2% / 0.0% | 1.807 | 1.148 |
| **Gemma 4 12B IT · 32K thinking** *(8K gen cap†)* | 29.5 | 29.9 | 34.1 | **90.0 / 86.3** | 89.4% / 0.0% | —* | —* |
| **Qwen3.5-9B · no-think (greedy)** | 35.1 | 39.0 | 40.4 | 85.0 / 80.0 | 99.8% / 0.0% | 1.807 | 1.148 |
| **Gemma 4 12B IT · no-think (greedy)** | 32.7 | 36.3 | 33.0 | 77.0 / 72.8 | 97.0% / 0.0% | —* | —* |
| **Apertus 8B Instruct (greedy)** | 34.8 | 39.0 | 40.1 | 40.0 / 41.3 | 99.7% / 0.0% | 1.749 | 1.107 |
| **Llama-3.2-3B Faroese Instruct** *(exploratory)* | 24.9 | 23.3 | 28.9 | 0.0 / 0.0 | 93.5% / 0.0% | 2.126 | 1.662 |
| **DeepSeek V4.1 Flash 1017 · no-think** *(possible synthesis model‡)* | 45.2 | 48.8 | 50.5 | 87.0 / 83.8 | — | —* | —* |
| **NLLB EN→FO adapted · 1.3B** *(translation specialist)* | **47.5** | **49.7** | **53.6** | — | — | — | — |
| **GPT-SW3 Faroese translation · 6.7B** *(translation specialist)* | 45.5 | 35.3 | 52.3 | — | — | — | — |
| **Tower-Plus · 9B** *(translation specialist)* | 42.7 | 46.5 | 47.5 | — | — | — | — |

*\*`Gemma 4 12B IT` BPB is withheld pending BOS/dtype audit (`Gemma4Unified` instruct returned anomalous `5.393 / 4.344` in `score_bpb.py`, vs. `1.851 / 1.173` on Gemma 4 12B base). `†`At an 8,192-token generation cap in thinking mode, `Qwen3.5-9B` failed to close `</think>` on `34.1%` of BOUQuET sentences, `47.5%` of BOUQuET paragraphs, `48.1%` of FLORES-200 sentences, and `31.7%` of GSM synthetic items (`Gemma 4 12B IT`: `6.2%–17.5%` on translation, `6.0%–7.0%` on GSM), depressing raw translation chrF/chrF++ relative to non-thinking mode while `Gemma 4 12B IT` thinking achieved the highest GSM-Symbolic score (`90.0% / 86.3%`). `‡` `DeepSeek V4.1 Flash 1017 · no-think` ran in **non-thinking mode** (`--default-chat-template-kwargs '{"thinking":false}'`, `--reasoning-parser deepseek_v41`) on the 2026-12-07 TP8 local serving run (EuroEval chat `FoQA`, `BOUQuET`/`FLORES` translation, and 8-shot CoT `GSM-Symbolic`); its SFT-specific tasks (`multi-ifeval-fo`, `multi-bfcl-fo`, `ragtruth-fo`, `fone`, GlotLID drift) remain pending (`—`) and its BPB is withheld due to an FP8/FP4 decode vs. prompt-logprob serving discrepancy.*

---

## 3. Dual-Mode Thinking vs. Non-Thinking Comparison

![Thinking vs Non-Thinking comparison](../figures/faroese-sft-thinking-vs-nonthinking.png)

| Model & Mode | `zebra-easy` (Puzzle / Cell ↑) | `zebra-hard` (Puzzle / Cell ↑) | `multi-ifeval-fo` (Prompt-S ↑) | `multi-bfcl-fo` (Fixed AST ↑) | `FoNE` (Micro-F1 no-misc ↑) | `ragtruth-fo` (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B · no-think (greedy)** | 0.7% / 15.0% | 0.0% / 24.0% | 60.3% | 67.5% | 29.3% | 1.55% |
| **Qwen3.5-9B · 32K thinking** | **87.2% / 89.7%** | **28.1% / 53.2%** | **84.4%** | **70.0%** | **60.7%** | 1.57% |
| **Gemma 4 12B IT · no-think (greedy)** | 18.2% / 45.0% | 0.0% / 31.2% | 54.8% | 70.9% | 46.4% | 5.18% |
| **Gemma 4 12B IT · 32K thinking** | **90.4% / 98.0%** | **35.3% / 74.8%** | **74.3%** | **72.3%** | **59.2%** | **0.78%*** |

---

## 4. Upstream EuroEval Scorer Fixes Applied (`faroese/sft-scorer-fixes@ecb90d5f4`)

1. **`multi-bfcl-fo` metadata alignment + strict AST validation + markdown-fence stripping:**
   - Aligned `scoring_dataset` order with fresh-then-cached predictions (`generation.py`), enforced official BFCL AST semantics (`tool_calling.py`: reject unexpected args, validate optionals, normalize strings; `Qwen3.5-9B` no-think `72.46% → 67.46%`), and stripped ```` ```json ```` fences for reasoning models (`Gemma 4 12B IT` thinking `0.00% → 72.30%`, `Qwen3.5-9B` thinking `55.39% → 70.00%`).
2. **`multi-ifeval-fo` canonical 4-metric parity:**
   - Switched word counting from `nltk.word_tokenize` (affecting 50/711 constraints) to `RegexpTokenizer(r"\w+")` and emitted all 4 canonical metrics (`instruction_accuracy`, `prompt_strict_accuracy`, `instruction_loose_accuracy`, `prompt_loose_accuracy`).
3. **`zebra-puzzles-easy/hard-fo` exact house-key matching, overcomplete-set penalty & nested-list safety:**
   - Required exact house-key matching, penalized overcomplete attribute sets (`Qwen3.5-9B` no-think cell acc `34.90% → 14.96%`), and coerced malformed nested JSON lists safely.
4. **Reasoning-mode budget & sampling overrides:**
   - Added `EUROEVAL_REASONING_MAX_TOKENS` (set to `32,768`) and `EUROEVAL_TEMPERATURE` / `EUROEVAL_TOP_P`, paired with vLLM `--reasoning-parser qwen3` / `gemma4` and `--generative-type reasoning`.
