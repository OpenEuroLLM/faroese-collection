# Faroese Evaluation Reference & Secondary Diagnostics

> **Auto-generated** from [`configs/results-view.json`](../configs/results-view.json) and [`configs/base-cpt-suite-v3.json`](../configs/base-cpt-suite-v3.json) via `python scripts/render_results.py`. Do not edit by hand.

While [`docs/results.md`](results.md) and [`figures/faroese-cpt-overview.png`](../figures/faroese-cpt-overview.png) standardize on **one canonical primary metric per benchmark**, this companion reference collects protocol definitions, secondary diagnostics, per-prompt breakdowns, and linked experiment configs.

## 1. Active View Configuration & Sources

- **Suite ID:** `base-cpt-suite-v3`
- **Models in view:** `26`
- **Excluded labels:** `0`
- **Included source files:** `results/base-cpt-scores-v3-20261208.json`, `results/runs/prelude-hplt4-mix45-1ep-lr-1e-5.json`, `results/runs/prelude-openeurollm-1ep-lr-1e-5.json`, `results/runs/prelude-openeurollm-3ep-lr-1e-5.json`, `results/runs/prelude-openeurollm-matched-lr-1e-5.json`

## 2. Canonical Suite Metrics (`base-cpt-suite-v3`)

| Task Key | Label | Protocol | Primary Metric | Secondary Diagnostics | 8-Task Avg? |
|---|---|---|---|---|:---:|
| `fosent` | FoSent | `euroeval-base-api-fork-v5-rstrip` | `test_mcc` (MCC x100) | `test_macro_f1` | Yes |
| `foqa` | FoQA | `euroeval-base-api-fork-v5-rstrip` | `test_f1` (F1 %) | `test_em` | Yes |
| `faroese-semantic-relations` | Semantic relations | `euroeval-base-api-fork-v5-rstrip` | `test_mcc` (MCC x100) | `test_accuracy` | Yes |
| `faroese-metaphorical-explanations` | Metaphor explanations | `euroeval-base-api-fork-v5-rstrip` | `test_mcc` (MCC x100) | `test_accuracy` | Yes |
| `multiblimp_fao` | MultiBLiMP | `faroese-public-harness-v2` | `acc,none` (Accuracy % (raw)) | `acc_norm,none` | Yes |
| `global_piqa_parallel_cloze_fao_latn` | PIQA parallel | `faroese-public-harness-v2` | `acc_bytes,none` (Accuracy % (UTF-8 byte-norm)) | `acc,none`, `acc_norm,none` | Yes |
| `global_piqa_nonparallel_cloze_fao_latn` | PIQA nonparallel | `faroese-public-harness-v2` | `acc_bytes,none` (Accuracy % (UTF-8 byte-norm)) | `acc,none`, `acc_norm,none` | Yes |
| `sib200_fao_Latn_7shot_mcf` | SIB-200 7-shot MCF (5p) | `sib200-7shot-v2` | `acc,none` (Accuracy % (5-prompt mean, unnormalized)) | `macro_f1,none`, `weighted_f1,none` | Yes |
| `reference_flores200_eng_Latn_fao_Latn` | FLORES-200 EN->FO | `flores200-reference-v1` | `chrf,none` (Corpus chrF (word_order=0, beta=2)) | `bleu,none`, `spbleu,none`, `ter,none` | No |
| `reference_flores200_fao_Latn_eng_Latn` | FLORES-200 FO->EN | `flores200-reference-v1` | `chrf,none` (Corpus chrF (word_order=0, beta=2)) | `bleu,none`, `spbleu,none`, `ter,none` | No |
| `bouquet-sentence` | BOUQuET sentence | `bouquet-base-five-shot-en-fo-v1` | `sentence_mean_chrfpp` (Sentence-mean chrF++ (native)) | `corpus_chrf`, `corpus_chrfpp` | No |
| `bouquet-paragraph` | BOUQuET paragraph | `bouquet-base-five-shot-en-fo-v1` | `sentence_mean_chrfpp` (Sentence-mean chrF++ (native)) | `corpus_chrf`, `corpus_chrfpp` | No |
| `gsm_symbolic_fao_orig_cot` | GSM 8-shot original | `gsm-symbolic-cot-8shot-v2` | `exact_match,strict-match` (Strict-match exact match %) | `exact_match,flexible-extract` | No |
| `gsm_symbolic_fao_synth_cot` | GSM 8-shot synthetic | `gsm-symbolic-cot-8shot-v2` | `exact_match,strict-match` (Strict-match exact match %) | `exact_match,flexible-extract` | No |
| `lm-bpb` | FLORES FO BPB | `flores-fo-lm-v1` | `utf8_bpb` (UTF-8 bits per byte) | `token_perplexity` | No |
| `holdout-hplt4-bpb` | HPLT4 FO holdout BPB | `hplt4-fo-lm-v1` | `utf8_bpb` (UTF-8 bits per byte) | `token_perplexity` | No |

## 3. SIB-200 `v2` Expanded Breakdown (MCF 5-Prompt Mean, Per-Prompt `p0`–`p4`, Companion CF, and `v1` Delta)

| Model | MCF Acc | MCF Macro F1 | `p0` | `p1` | `p2` | `p3` | `p4` | CF Acc | CF Macro F1 | `v1` Acc | Δ MCF vs `v1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 · 12B | **86.67** | 84.97 | 86.8 | 83.8 | 87.7 | 87.3 | 87.7 | 84.22 | 81.00 | 85.3 | +1.4 |
| Qwen3.5 Base · 9B | **84.71** | 82.59 | 87.3 | 85.3 | 81.4 | 84.8 | 84.8 | 84.22 | 82.72 | 87.3 | -2.5 |
| Prelude CPT · LR 1e-5 · 50/50 blend | **83.82** | 82.32 | 82.8 | 83.8 | 83.3 | 83.3 | 85.8 | 80.29 | 78.66 | — | — |
| Prelude CPT · LR 3e-5 · 50/50 blend | **82.55** | 81.22 | 80.4 | 82.4 | 83.8 | 83.3 | 82.8 | 79.22 | 77.95 | — | — |
| Apertus · 8B | **81.18** | 79.15 | 87.7 | 66.2 | 83.3 | 84.8 | 83.8 | 82.65 | 81.04 | 79.4 | +1.8 |
| Prelude CPT · LR 3e-5 · 3 epochs | **80.78** | 79.20 | 80.4 | 77.9 | 81.9 | 82.8 | 80.9 | 76.47 | 74.99 | 87.3 | -6.5 |
| Prelude CPT · LR 3e-5 · 2 epochs | **80.59** | 79.29 | 80.9 | 75.5 | 81.4 | 83.8 | 81.4 | 74.61 | 73.83 | 80.4 | +0.2 |
| Prelude CPT · LR 1e-5 · 1 epoch | **80.49** | 79.05 | 80.4 | 76.0 | 80.4 | 82.4 | 83.3 | 80.00 | 79.00 | 85.8 | -5.3 |
| Prelude pre-context base · 9B | **80.39** | 77.68 | 78.9 | 81.9 | 79.4 | 78.4 | 83.3 | 71.37 | 67.95 | 85.3 | -4.9 |
| Prelude CPT · LR 1e-5 · 3 epochs | **80.29** | 78.79 | 79.9 | 75.0 | 84.3 | 83.3 | 78.9 | 77.65 | 76.52 | 87.7 | -7.5 |
| Prelude CPT · LR 1e-5 · 2 epochs | **79.90** | 78.25 | 80.4 | 77.9 | 80.9 | 81.9 | 78.4 | 78.24 | 77.45 | 85.8 | -5.9 |
| Prelude CPT · LR 3e-5 · 1 epoch | **78.92** | 77.28 | 78.9 | 72.5 | 80.4 | 82.8 | 79.9 | 78.53 | 77.69 | 85.8 | -6.9 |
| Prelude base · 9B | **78.24** | 75.25 | 77.5 | 73.5 | 77.9 | 77.0 | 85.3 | 74.61 | 72.05 | 86.3 | -8.0 |
| Prelude CPT · LR 1e-4 · pre-context parent | **77.55** | 75.98 | 79.9 | 67.6 | 80.9 | 80.9 | 78.4 | 76.08 | 74.96 | 83.3 | -5.8 |
| Prelude CPT · LR 1e-4 · 1 epoch | **75.20** | 73.94 | 75.0 | 65.7 | 81.4 | 79.4 | 74.5 | 74.61 | 73.18 | 80.9 | -5.7 |
| Prelude CPT · LR 1e-4 · 3 epochs | **72.35** | 71.52 | 74.5 | 59.3 | 76.5 | 77.0 | 74.5 | 69.12 | 68.39 | 70.6 | +1.8 |
| Prelude CPT · LR 1e-4 · 2 epochs | **71.96** | 70.36 | 73.0 | 62.7 | 76.0 | 74.0 | 74.0 | 71.57 | 70.81 | 74.5 | -2.5 |
| Prelude CPT · LR 3e-4 · 1 epoch | **64.71** | 64.55 | 65.7 | 64.7 | 69.6 | 55.4 | 68.1 | 70.10 | 69.95 | 70.6 | -5.9 |
| EuroLLM · 9B | **48.33** | 41.19 | 42.6 | 45.6 | 50.0 | 42.6 | 60.8 | 58.24 | 56.62 | 75.0 | -26.7 |
| GPT-SW3 Faroese CPT LoRA · 1.3B | **15.10** | 9.77 | 19.1 | 12.3 | 13.2 | 17.2 | 13.7 | 32.94 | 19.17 | 7.4 | +7.7 |

## 4. GSM-Symbolic `v2` Expanded Breakdown (Strict vs. Flexible Extract & `v1` Delta)

| Model | Orig Strict | Orig Flex | `v1` Orig | Δ Orig | Synth Strict | Synth Flex | `v1` Synth | Δ Synth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash 1017 · chat | **87.0** | 87.0 | 87.0 | +0.0 | **83.75** | 83.75 | 82.5 | +1.2 |
| Prelude CPT · LR 1e-5 · 3 epochs | **80.0** | 80.0 | 81.0 | -1.0 | **75.30** | 75.40 | 75.8 | -0.5 |
| Prelude CPT · LR 1e-5 · 1 epoch | **76.0** | 77.0 | 76.0 | +0.0 | **74.35** | 74.55 | 74.6 | -0.2 |
| Prelude CPT · LR 3e-5 · 1 epoch | **74.0** | 75.0 | 73.0 | +1.0 | **74.15** | 74.30 | 74.1 | +0.1 |
| Prelude CPT · LR 1e-5 · 2 epochs | **73.0** | 74.0 | 75.0 | -2.0 | **74.10** | 74.40 | 74.0 | +0.1 |
| Prelude CPT · LR 3e-5 · 3 epochs | **75.0** | 75.0 | 74.0 | +1.0 | **72.60** | 72.60 | 73.0 | -0.5 |
| Prelude CPT · LR 3e-5 · 2 epochs | **71.0** | 72.0 | 75.0 | -4.0 | **72.20** | 72.60 | 73.2 | -1.1 |
| Prelude CPT · LR 3e-5 · 50/50 blend | **70.0** | 70.0 | — | — | **70.10** | 70.35 | — | — |
| Qwen3.5 Base · 9B | **75.0** | 75.0 | 74.0 | +1.0 | **69.90** | 69.95 | 69.5 | +0.5 |
| Prelude CPT · LR 1e-5 · 50/50 blend | **71.0** | 72.0 | — | — | **69.15** | 69.50 | — | — |
| Gemma 4 · 12B | **68.0** | 68.0 | 64.0 | +4.0 | **62.90** | 63.05 | 63.0 | -0.1 |
| Prelude CPT · LR 1e-4 · 1 epoch | **65.0** | 69.0 | 63.0 | +2.0 | **59.40** | 60.80 | 58.2 | +1.2 |
| Prelude CPT · LR 1e-4 · pre-context parent | **68.0** | 68.0 | 65.0 | +3.0 | **59.20** | 60.90 | 59.2 | +0.0 |
| Prelude CPT · LR 1e-4 · 3 epochs | **63.0** | 63.0 | 62.0 | +1.0 | **58.85** | 59.40 | 59.2 | -0.3 |
| Prelude pre-context base · 9B | **65.0** | 68.0 | 67.0 | -2.0 | **57.90** | 58.80 | 58.9 | -1.0 |
| Prelude CPT · LR 1e-4 · 2 epochs | **68.0** | 69.0 | 66.0 | +2.0 | **55.25** | 57.10 | 56.9 | -1.6 |
| Prelude base · 9B | **67.0** | 67.0 | 66.0 | +1.0 | **54.20** | 54.70 | 53.5 | +0.7 |
| Apertus · 8B | **42.0** | 43.0 | 41.0 | +1.0 | **36.90** | 37.05 | 36.5 | +0.3 |
| Prelude CPT · LR 3e-4 · 1 epoch | **20.0** | 28.0 | 20.0 | +0.0 | **19.15** | 25.90 | 19.0 | +0.1 |
| EuroLLM · 9B | **24.0** | 24.0 | 24.0 | +0.0 | **16.50** | 16.75 | 17.1 | -0.7 |

## 5. Individual Drop-In Runs (`results/runs/*.json`)

| Label | Source File | Experiment Card | 8-Task Avg | Secondary Diagnostics Logged |
|---|---|---|---:|---|
| Prelude CPT · HPLT4 · 45% FO · 1 epoch | `results/runs/prelude-hplt4-mix45-1ep-lr-1e-5.json` | `experiments/prelude-9b-hplt4-mix-sweep.yaml` | 71.56 | 16 tasks |
| Prelude CPT · OpenEuroLLM-faroese · 1 epoch | `results/runs/prelude-openeurollm-1ep-lr-1e-5.json` | `experiments/prelude-9b-openeurollm-faroese-v1.yaml` | 72.78 | 16 tasks |
| Prelude CPT · OpenEuroLLM-faroese · 3 epochs | `results/runs/prelude-openeurollm-3ep-lr-1e-5.json` | `experiments/prelude-9b-openeurollm-faroese-v1.yaml` | 72.88 | 16 tasks |
| Prelude CPT · OpenEuroLLM-faroese · matched | `results/runs/prelude-openeurollm-matched-lr-1e-5.json` | `experiments/prelude-9b-openeurollm-faroese-v1.yaml` | 71.76 | 16 tasks |

## 6. Archived Hugging Face Checkpoints

| Model | Repository | Branch / Revision |
|---|---|---|
| Prelude base · 9B | [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) | [`bc971693b7c3a0928d88aaac758aa56f9ff20b72`](https://huggingface.co/openeurollm/prelude-base/tree/bc971693b7c3a0928d88aaac758aa56f9ff20b72) |
| Prelude CPT · LR 1e-5 · 1 epoch | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-1ep) |
| Prelude CPT · LR 1e-5 · 2 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr1e5-2ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-2ep) |
| Prelude CPT · LR 1e-5 · 3 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr1e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e5-3ep) |
| Prelude CPT · LR 3e-5 · 1 epoch | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr3e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e5-1ep) |
| Prelude CPT · LR 3e-5 · 2 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr3e5-2ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e5-2ep) |
| Prelude CPT · LR 3e-5 · 3 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr3e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e5-3ep) |
| Prelude CPT · LR 1e-4 · 1 epoch | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr1e4-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e4-1ep) |
| Prelude CPT · LR 1e-4 · 2 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr1e4-2ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e4-2ep) |
| Prelude CPT · LR 1e-4 · 3 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr1e4-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr1e4-3ep) |
| Prelude CPT · LR 3e-4 · 1 epoch | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-lr3e4-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-lr3e4-1ep) |
| Prelude CPT · LR 1e-4 · pre-context parent | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-precontext-lr1e4-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-precontext-lr1e4-1ep) |
| Prelude CPT · HPLT4 · 45% FO · 1 epoch | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`hplt4-mix45-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/hplt4-mix45-lr1e5-1ep) |
| Prelude CPT · OpenEuroLLM-faroese · 1 epoch | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`openeurollm-faroese-lr1e5-1ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/openeurollm-faroese-lr1e5-1ep) |
| Prelude CPT · OpenEuroLLM-faroese · 3 epochs | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`openeurollm-faroese-lr1e5-3ep`](https://huggingface.co/openeurollm/prelude-fo-base/tree/openeurollm-faroese-lr1e5-3ep) |
| Prelude CPT · OpenEuroLLM-faroese · matched | [`openeurollm/prelude-fo-base`](https://huggingface.co/openeurollm/prelude-fo-base) | [`openeurollm-faroese-lr1e5-matched`](https://huggingface.co/openeurollm/prelude-fo-base/tree/openeurollm-faroese-lr1e5-matched) |

## 7. Tracked Experiment Cards (`experiments/*.yaml`)

| Card | Status | Base Model | Eval Suite | Purpose |
|---|---|---|---|---|
| [`experiments/prelude-9b-hplt4-lr-epoch-sweep.yaml`](../experiments/prelude-9b-hplt4-lr-epoch-sweep.yaml) | `complete` | `openeurollm/prelude-base` | `base-cpt-suite-v1` | Baseline peak-LR (1e-5, 3e-5, 1e-4, 3e-4) and duration (1, 2, 3 Faroese epochs) sweep on HPLT v4.0 clean (30% FO / 70% FLAG). |
| [`experiments/prelude-9b-hplt4-mix-sweep.yaml`](../experiments/prelude-9b-hplt4-mix-sweep.yaml) | `partial` | `openeurollm/prelude-base` | `base-cpt-suite-v3` | Controlled single-epoch HPLT v4.0 clean Faroese/FLAG data-mix sweep (15% FO / 85% FLAG and 45% FO / 55% FLAG vs. 30% FO / 70% FLAG baseline) on Prelude 9B at peak LR 1e-5. |
| [`experiments/prelude-9b-openeurollm-faroese-v1.yaml`](../experiments/prelude-9b-openeurollm-faroese-v1.yaml) | `complete` | `openeurollm/prelude-base` | `base-cpt-suite-v3` | Compare the merged Faroese pretraining corpus (V4ldeLund/OpenEuroLLM-faroese: MegaCrawl hplt_filtered + HPLT4 + FineWeb2, HPLT-MinHash deduplicated) against the HPLT4 baseline across three compute/epoch arms (token-matched, 1 epoch, 3 epochs) at peak LR 1e-5 (30% FO / 70% FLAG). |
