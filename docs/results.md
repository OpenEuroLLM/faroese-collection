# Faroese Base & CPT Evaluation Results (Snapshot: 2026-12-08)

![Faroese CPT overview](../figures/faroese-cpt-overview.png)

This snapshot summarizes our current base-model and continued-pretraining (CPT) evaluation suite (`base-cpt-suite-v3`, using native-Faroese 5-prompt `sib200-7shot-v2` MCF and native-speaker-reviewed 8-shot `gsm-symbolic-cot-8shot-v2`) across open base models, Prelude 9B HPLT4 CPT runs, translation specialists, and one large instruction-tuned reference model. Every table and chart enforces **one canonical primary metric per benchmark**, driven automatically from [`configs/results-view.json`](../configs/results-view.json) via `python scripts/render_results.py` (auto-run on push via GitHub Actions and locally via `scripts/install_hooks.sh`). Full secondary diagnostics, per-prompt breakdowns, and linked experiment cards are auto-generated in [`docs/results-reference.md`](results-reference.md) and [`results/current-view.json`](../results/current-view.json).

## Key takeaways

- **Conservative LRs (`1e-5` and `3e-5`, 1–3 Faroese epochs) deliver the strongest overall balance** on Prelude 9B: the 8-task language-understanding average rises from **60.7** (base) to **71.6–72.4**, FLORES EN→FO **chrF** rises from **32.2** to **52.1–54.0** (matching or slightly edging adapted NLLB 1.3B at 53.6), BOUQuET paragraph chrF++ rises from **30.3** to **50.6–51.8**, and native-reviewed 8-shot Faroese GSM-Symbolic (`v2`) improves from **67.0% / 54.2%** to **80.0% / 75.3%** (`1e-5`, 3 epochs).
- **Higher LRs (`1e-4`, `3e-4`) show classic CPT tradeoffs:** Faroese BPB and MultiBLiMP still improve sharply, but semantic relations, metaphors, SIB-200, and GSM-Symbolic degrade relative to `1e-5` / `3e-5`.
- **Merged corpus (`V4ldeLund/OpenEuroLLM-faroese`) sets a new overall #1:** At peak LR `1e-5`, 1 epoch (`1.64B` tokens) reaches **72.78** 8-task Avg, and **3 epochs (`4.93B` tokens)** reaches **72.88** 8-task Avg, **100.0%** MultiBLiMP, **53.8** FLORES EN→FO, **49.6 / 52.3** BOUQuET sent / para, **81.0% / 78.0%** GSM `v2`, **1.271** FLORES BPB, and **0.617** HPLT4 BPB — surpassing every HPLT4 run and every 9B–12B open baseline; see [`docs/cpt-experiments.md`](cpt-experiments.md).
- **All point estimates should be interpreted cautiously:** several public Faroese benchmarks are small (FoSent 40, Metaphors 35, PIQA 100–103, SIB-200 204, GSM original 100), and training runs use a single seed (`4242`).

## 1. Language understanding & reasoning (8-task average)

The descriptive **8-task average** is an unweighted mean of: FoSent (MCC×100), FoQA (F1), Semantic Relations (MCC×100), Metaphors (MCC×100), MultiBLiMP (raw acc %), PIQA parallel (byte-norm acc %), PIQA nonparallel (byte-norm acc %), and SIB-200 7-shot MCF (`sib200-7shot-v2`, 5-prompt mean unnormalized acc %). It requires all 8 scores.

<!-- AUTO-GENERATED:TABLE1:START -->
| Model | 8-task Avg | FoSent (MCC) | FoQA (F1) | SemRel (MCC) | Metaphor (MCC) | MultiBLiMP | PIQA par | PIQA nonpar | SIB-200 7-shot (v2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prelude pre-context base · 9B | **60.11** | 40.0 | 75.1 | 50.4 | 63.5 | 80.2 | 24.3 | 67.0 | 80.4 |
| Prelude base · 9B | **60.69** | 49.7 | 74.2 | 47.6 | 62.1 | 81.5 | 25.2 | 67.0 | 78.2 |
| Prelude CPT · LR 1e-5 · 1 epoch | **71.93** | 52.3 | 75.1 | 80.6 | 77.1 | 97.8 | 33.0 | 79.0 | 80.5 |
| Prelude CPT · LR 1e-5 · 2 epochs | **72.40** | 51.7 | 75.2 | 78.9 | 81.3 | 98.3 | 33.0 | 81.0 | 79.9 |
| Prelude CPT · LR 1e-5 · 3 epochs | **72.32** | 52.5 | 76.9 | 76.4 | 79.1 | 97.4 | 33.0 | 83.0 | 80.3 |
| Prelude CPT · LR 3e-5 · 1 epoch | **71.55** | 52.9 | 76.1 | 83.2 | 70.2 | 99.1 | 34.0 | 78.0 | 78.9 |
| Prelude CPT · LR 3e-5 · 2 epochs | **72.41** | 51.5 | 75.1 | 84.2 | 77.3 | 99.6 | 32.0 | 79.0 | 80.6 |
| Prelude CPT · LR 3e-5 · 3 epochs | **71.99** | 49.4 | 75.2 | 82.6 | 74.4 | 99.6 | 33.0 | 81.0 | 80.8 |
| Prelude CPT · LR 1e-4 · 1 epoch | **68.25** | 56.3 | 74.3 | 67.7 | 57.5 | 100.0 | 35.9 | 79.0 | 75.2 |
| Prelude CPT · LR 1e-4 · 2 epochs | **63.49** | 49.4 | 67.9 | 59.1 | 51.9 | 99.6 | 30.1 | 78.0 | 72.0 |
| Prelude CPT · LR 1e-4 · 3 epochs | **62.87** | 46.6 | 68.1 | 58.5 | 54.0 | 97.4 | 31.1 | 75.0 | 72.4 |
| Prelude CPT · LR 3e-4 · 1 epoch | **46.50** | 33.3 | 64.1 | 10.0 | 6.3 | 98.3 | 26.2 | 69.0 | 64.7 |
| Prelude CPT · LR 1e-4 · pre-context parent | **67.32** | 50.0 | 72.7 | 67.3 | 61.9 | 99.1 | 33.0 | 77.0 | 77.5 |
| Prelude CPT · HPLT4 · 45% FO · 1 epoch | **71.56** | 54.1 | 76.6 | 77.6 | 79.1 | 97.8 | 30.1 | 77.0 | 80.1 |
| Prelude CPT · OpenEuroLLM-faroese · 1 epoch | **72.78** | 56.0 | 75.7 | 82.6 | 73.1 | 99.6 | 32.0 | 82.0 | 81.3 |
| Prelude CPT · OpenEuroLLM-faroese · 3 epochs | **72.88** | 54.8 | 75.9 | 84.2 | 77.8 | 100.0 | 34.0 | 77.0 | 79.3 |
| Prelude CPT · OpenEuroLLM-faroese · matched | **71.76** | 58.9 | 76.5 | 78.3 | 71.5 | 97.8 | 33.0 | 77.0 | 81.1 |
| Apertus · 8B | **57.55** | 50.8 | 75.3 | 18.5 | 51.3 | 87.1 | 26.2 | 70.0 | 81.2 |
| EuroLLM · 9B | **42.75** | 25.2 | 69.3 | 18.6 | 15.1 | 74.1 | 23.3 | 68.0 | 48.3 |
| Gemma 4 · 12B | **69.06** | 58.7 | 79.4 | 65.6 | 61.1 | 90.1 | 37.9 | 73.0 | 86.7 |
| Qwen3.5 Base · 9B | **62.47** | 47.7 | 80.3 | 45.2 | 61.6 | 79.3 | 35.9 | 65.0 | 84.7 |
| DeepSeek V4.1 Flash 1017 · chat | — | 81.9 | 84.0 | 76.3 | 92.0 | — | — | — | — |
| GPT-SW3 Faroese CPT LoRA · 1.3B | **29.22** | 24.2 | 13.2 | -0.9 | -2.3 | 99.1 | 24.3 | 61.0 | 15.1 |
<!-- AUTO-GENERATED:TABLE1:END -->

## 2. Translation, math reasoning & language modeling (BPB ↓)

- **FLORES-200:** corpus **chrF** (`beta=2`, `word_order=0`, no word n-grams) over all 1,012 devtest pairs.
- **BOUQuET:** native publisher sentence-mean **chrF++** (`word_order=2`, 504 dev sentences / 120 paragraphs, EN→FO).
- **GSM-Symbolic (`v2`):** strict-match accuracy (%) under the native-speaker-reviewed 8-shot Faroese CoT protocol (`gsm-symbolic-cot-8shot-v2`, 100 original / 2,000 synthetic; mean delta vs. draft `v1` across all 18 models is `+0.44` pp original / `-0.09` pp synthetic, preserving every ranking).
- **BPB (lower is better):** FP32 UTF-8 bits-per-byte — directly comparable across different models and tokenizers.

<!-- AUTO-GENERATED:TABLE2:START -->
| Model | FLORES EN→FO (chrF) | FLORES FO→EN (chrF) | BOUQuET sent (chrF++) | BOUQuET para (chrF++) | GSM orig (v2) | GSM synth (v2) | FLORES BPB ↓ | HPLT4 BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prelude pre-context base · 9B | 32.8 | 54.5 | 29.4 | 30.0 | 65.0 | 57.9 | 2.495 | 1.583 |
| Prelude base · 9B | 32.2 | 53.6 | 28.6 | 30.3 | 67.0 | 54.2 | 2.533 | 1.606 |
| Prelude CPT · LR 1e-5 · 1 epoch | 52.1 | 63.9 | 47.9 | 50.6 | 76.0 | 74.3 | 1.302 | 0.712 |
| Prelude CPT · LR 1e-5 · 2 epochs | 52.9 | 64.1 | 48.2 | 51.3 | 73.0 | 74.1 | 1.293 | 0.673 |
| Prelude CPT · LR 1e-5 · 3 epochs | 53.4 | 64.0 | 48.3 | 51.2 | 80.0 | 75.3 | 1.293 | 0.655 |
| Prelude CPT · LR 3e-5 · 1 epoch | 53.2 | 64.0 | 48.2 | 51.6 | 74.0 | 74.2 | 1.270 | 0.665 |
| Prelude CPT · LR 3e-5 · 2 epochs | 53.6 | 63.9 | 48.3 | 51.7 | 71.0 | 72.2 | 1.277 | 0.630 |
| Prelude CPT · LR 3e-5 · 3 epochs | 54.0 | 63.5 | 49.4 | 51.8 | 75.0 | 72.6 | 1.290 | 0.619 |
| Prelude CPT · LR 1e-4 · 1 epoch | 52.9 | 62.0 | 48.6 | 51.4 | 65.0 | 59.4 | 1.237 | 0.641 |
| Prelude CPT · LR 1e-4 · 2 epochs | 53.3 | 61.8 | 47.5 | 50.0 | 68.0 | 55.2 | 1.267 | 0.612 |
| Prelude CPT · LR 1e-4 · 3 epochs | 52.6 | 61.0 | 46.7 | 48.8 | 63.0 | 58.9 | 1.297 | 0.609 |
| Prelude CPT · LR 3e-4 · 1 epoch | 49.1 | 56.9 | 43.6 | 47.3 | 20.0 | 19.1 | 1.279 | 0.680 |
| Prelude CPT · LR 1e-4 · pre-context parent | 53.2 | 62.6 | 47.6 | 51.6 | 68.0 | 59.2 | 1.243 | 0.641 |
| Prelude CPT · HPLT4 · 45% FO · 1 epoch | 51.8 | 64.0 | 47.5 | 50.7 | 80.0 | 74.0 | 1.286 | 0.713 |
| Prelude CPT · OpenEuroLLM-faroese · 1 epoch | 53.0 | 64.5 | 48.3 | 51.0 | 78.0 | 75.8 | 1.272 | 0.679 |
| Prelude CPT · OpenEuroLLM-faroese · 3 epochs | 53.8 | 64.1 | 49.6 | 52.3 | 81.0 | 78.0 | 1.271 | 0.617 |
| Prelude CPT · OpenEuroLLM-faroese · matched | 51.8 | 64.2 | 47.5 | 50.0 | 76.0 | 72.2 | 1.283 | 0.727 |
| Apertus · 8B | 44.7 | 62.2 | 40.9 | 43.4 | 42.0 | 36.9 | 1.616 | 0.984 |
| EuroLLM · 9B | 25.5 | 49.1 | 22.5 | 21.5 | 24.0 | 16.5 | 2.646 | 1.847 |
| Gemma 4 · 12B | 43.9 | 63.7 | 39.3 | 41.5 | 68.0 | 62.9 | 1.851 | 1.173 |
| Qwen3.5 Base · 9B | 40.3 | 61.2 | 37.4 | 40.1 | 75.0 | 69.9 | 2.577 | 1.279 |
| DeepSeek V4.1 Flash 1017 · chat | 50.5 | 65.7 | 45.2 | 48.8 | 87.0 | 83.8 | — | — |
| GPT-SW3 Faroese CPT LoRA · 1.3B | 37.5 | 53.6 | 32.9 | 20.9 | CTX | CTX | 1.430 | 1.100 |
| GPT-SW3 Faroese translation · 6.7B | 52.3 | — | 45.5 | 35.3 | — | — | — | — |
| NLLB EN→FO adapted · 1.3B | 53.6 | — | 47.5 | 49.7 | — | — | — | — |
| Tower-Plus · 9B | 47.5 | — | 42.7 | 46.5 | — | — | — | — |
<!-- AUTO-GENERATED:TABLE2:END -->

## Protocol notes & caveats

- **UTF-8 BPB comparability:** Because BPB normalizes total negative log-likelihood (in bits) by the exact UTF-8 byte count of the same text, it **is** directly comparable across models with different tokenizers (unlike token perplexity). Note that the HPLT4 holdout split was held out from our CPT runs, though external pretraining models are not guaranteed to have excluded those web documents.
- **Why DeepSeek V4.1 Flash 1017 · chat has blank likelihood/BPB cells:** It was served locally from native mixed FP8/FP4 weights on vLLM TP8, and our preflight parity check observed a 0.15-nat discrepancy between decode logprobs and teacher-forced prompt logprobs (`-0.169` vs. `-0.319`). Until that serving discrepancy is resolved, its raw-likelihood and BPB tasks (`PIQA`, `MultiBLiMP`, `SIB-200`, `BPB`) are intentionally withheld rather than reported. Its generation-based tasks (`EuroEval` chat, `FLORES`, `BOUQuET` chat, `GSM` 8-shot) are reported.
- **GPT-SW3 1.3B (`CTX` on GSM):** Native 2,048-token context cannot fit the 8-shot GSM prompt plus its 1,024-token generation budget (audited max ~2,213–2,356 tokens); marked `CTX` rather than substituting a shortened protocol.
- **Translation specialists** (adapted NLLB 1.3B, GPT-SW3 translation 6.7B, Tower-Plus 9B) use their native zero-shot interfaces on the exact same 1,012 FLORES EN→FO devtest pairs and corpus chrF scorer.
