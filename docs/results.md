# Faroese Base & CPT Evaluation Results (Snapshot: 2026-12-08)

![Faroese CPT overview](../figures/faroese-cpt-overview.png)

This snapshot summarizes our current base-model and continued-pretraining (CPT) evaluation suite across open base models, Prelude 9B CPT runs (HPLT4 sweep + active MegaCrawl comparison), translation specialists, and one large instruction-tuned reference model. Machine-readable aggregate scores are in [`results/base-cpt-scores-20261208.json`](../results/base-cpt-scores-20261208.json).

## Key takeaways

- **Conservative LRs (`1e-5` and `3e-5`, 1–3 Faroese epochs) deliver the strongest overall balance** on Prelude 9B: the 8-task language-understanding average rises from **60.7** (base) to **72.4–73.8**, FLORES EN→FO **chrF** rises from **32.2** to **52.1–54.0** (matching or slightly edging adapted NLLB 1.3B at 53.6), BOUQuET paragraph chrF++ rises from **30.3** to **50.6–51.8**, and 8-shot Faroese GSM-Symbolic improves from **66.0% / 53.5%** to **81.0% / 75.8%** (`1e-5`, 3 epochs).
- **Higher LRs (`1e-4`, `3e-4`) show classic CPT tradeoffs:** Faroese BPB and MultiBLiMP still improve sharply, but semantic relations, metaphors, SIB-200, and GSM-Symbolic degrade relative to `1e-5` / `3e-5`.
- **Early MegaCrawl (`LR 3e-5`) readouts:** Full publisher-selected MegaCrawl (703.5M FO tokens) reaches **53.8** FLORES EN→FO chrF and **64.2** FO→EN chrF, while EuroEval/BOUQuET/FLORES BPB cells are still finishing; see [`docs/cpt-experiments.md`](cpt-experiments.md).
- **All point estimates should be interpreted cautiously:** several public Faroese benchmarks are small (FoSent 40, Metaphors 35, PIQA 100–103, SIB-200 204, GSM original 100), and training runs use a single seed (`4242`).

## 1. Language understanding & reasoning (8-task average)

The descriptive **8-task average** is an unweighted mean of: FoSent (MCC×100), FoQA (F1), Semantic Relations (MCC×100), Metaphors (MCC×100), MultiBLiMP (raw acc %), PIQA parallel (byte-norm acc %), PIQA nonparallel (byte-norm acc %), and SIB-200 7-shot (raw acc %). It requires all 8 scores.

| Model | 8-task Avg | FoSent (MCC) | FoQA (F1) | SemRel (MCC) | Metaphor (MCC) | MultiBLiMP | PIQA par | PIQA nonpar | SIB-200 7-shot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prelude pre-context base · 9B | **60.72** | 40.0 | 75.1 | 50.4 | 63.5 | 80.2 | 21.4 | 65.0 | 85.3 |
| Prelude base · 9B | **61.69** | 49.7 | 74.2 | 47.6 | 62.1 | 81.5 | 20.4 | 64.0 | 86.3 |
| Prelude CPT · LR 1e-5 | **72.59** | 52.3 | 75.1 | 80.6 | 77.1 | 97.8 | 26.2 | 77.0 | 85.8 |
| Prelude CPT · LR 1e-5 · 2 passes | **73.13** | 51.7 | 75.2 | 78.9 | 81.3 | 98.3 | 28.2 | 80.0 | 85.8 |
| Prelude CPT · LR 1e-5 · 3 passes | **73.25** | 52.5 | 76.9 | 76.4 | 79.1 | 97.4 | 29.1 | 78.0 | 87.7 |
| Prelude CPT · LR 3e-5 | **72.41** | 52.9 | 76.1 | 83.2 | 70.2 | 99.1 | 31.1 | 78.0 | 85.8 |
| Prelude CPT · MegaCrawl publisher FO · LR 3e-5 | — | pending | pending | pending | pending | 99.6 | 31.1 | 80.0 | 79.9 |
| Prelude CPT · MegaCrawl matched tokens · LR 3e-5 | — | pending | pending | pending | pending | 99.6 | 29.1 | 78.0 | 78.4 |
| Prelude CPT · LR 3e-5 · 2 passes | **72.39** | 51.5 | 75.1 | 84.2 | 77.3 | 99.6 | 30.1 | 79.0 | 80.4 |
| Prelude CPT · LR 3e-5 · 3 passes | **72.80** | 49.4 | 75.2 | 82.6 | 74.4 | 99.6 | 31.1 | 81.0 | 87.3 |
| Prelude CPT · LR 1e-4 | **68.96** | 56.3 | 74.3 | 67.7 | 57.5 | 100.0 | 30.1 | 80.0 | 80.9 |
| Prelude CPT · LR 1e-4 · 2 passes | **63.81** | 49.4 | 67.9 | 59.1 | 51.9 | 99.6 | 30.1 | 81.0 | 74.5 |
| Prelude CPT · LR 1e-4 · 3 passes | **62.65** | 46.6 | 68.1 | 58.5 | 54.0 | 97.4 | 27.2 | 77.0 | 70.6 |
| Prelude CPT · LR 3e-4 | **47.23** | 33.3 | 64.1 | 10.0 | 6.3 | 98.3 | 24.3 | 73.0 | 70.6 |
| Prelude CPT · LR 1e-4 · pre-context parent | **68.04** | 50.0 | 72.7 | 67.3 | 61.9 | 99.1 | 31.1 | 73.0 | 83.3 |
| Apertus · 8B | **57.33** | 50.8 | 75.3 | 18.5 | 51.3 | 87.1 | 21.4 | 67.0 | 79.4 |
| EuroLLM · 9B | **46.08** | 25.2 | 69.3 | 18.6 | 15.1 | 74.1 | 26.2 | 65.0 | 75.0 |
| Gemma 4 · 12B | **68.89** | 58.7 | 79.4 | 65.6 | 61.1 | 90.1 | 31.1 | 75.0 | 85.3 |
| Qwen3.5 Base · 9B | **62.79** | 47.7 | 80.3 | 45.2 | 61.6 | 79.3 | 25.2 | 64.0 | 87.3 |
| DeepSeek V4.1 Flash 1017 · chat | — | 81.9 | 84.0 | 76.3 | 92.0 | — | — | — | — |
| GPT-SW3 Faroese CPT LoRA · 1.3B | **28.25** | 24.2 | 13.2 | -0.9 | -2.3 | 99.1 | 21.4 | 61.0 | 7.4 |

## 2. Translation, math reasoning & language modeling (BPB ↓)

- **FLORES-200:** corpus **chrF** (`beta=2`, `word_order=0`, no word n-grams) over all 1,012 devtest pairs.
- **BOUQuET:** native publisher sentence-mean **chrF++** (`word_order=2`, 504 dev sentences / 120 paragraphs, EN→FO).
- **GSM-Symbolic:** strict-match accuracy (%) under the 8-shot Faroese CoT protocol (100 original / 2,000 synthetic).
- **BPB (lower is better):** FP32 UTF-8 bits-per-byte — directly comparable across different models and tokenizers.

| Model | FLORES EN→FO (chrF) | FLORES FO→EN (chrF) | BOUQuET sent (chrF++) | BOUQuET para (chrF++) | GSM orig | GSM synth | FLORES BPB ↓ | HPLT4 BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prelude pre-context base · 9B | 32.8 | 54.5 | 29.4 | 30.0 | 67.0 | 58.9 | 2.495 | 1.583 |
| Prelude base · 9B | 32.2 | 53.6 | 28.6 | 30.3 | 66.0 | 53.5 | 2.533 | 1.606 |
| Prelude CPT · LR 1e-5 | 52.1 | 63.9 | 47.9 | 50.6 | 76.0 | 74.6 | 1.302 | 0.712 |
| Prelude CPT · LR 1e-5 · 2 passes | 52.9 | 64.1 | 48.2 | 51.3 | 75.0 | 74.0 | 1.293 | 0.673 |
| Prelude CPT · LR 1e-5 · 3 passes | 53.4 | 64.0 | 48.3 | 51.2 | 81.0 | 75.8 | 1.293 | 0.655 |
| Prelude CPT · LR 3e-5 | 53.2 | 64.0 | 48.2 | 51.6 | 73.0 | 74.1 | 1.270 | 0.665 |
| Prelude CPT · MegaCrawl publisher FO · LR 3e-5 | 53.8 | 64.2 | pending | pending | 72.0 | 68.2 | pending | 0.749 |
| Prelude CPT · MegaCrawl matched tokens · LR 3e-5 | 52.2 | 63.4 | pending | pending | 72.0 | 73.0 | pending | 0.788 |
| Prelude CPT · LR 3e-5 · 2 passes | 53.6 | 63.9 | 48.3 | 51.7 | 75.0 | 73.2 | 1.277 | 0.630 |
| Prelude CPT · LR 3e-5 · 3 passes | 54.0 | 63.5 | 49.4 | 51.8 | 74.0 | 73.0 | 1.290 | 0.619 |
| Prelude CPT · LR 1e-4 | 52.9 | 62.0 | 48.6 | 51.4 | 63.0 | 58.2 | 1.237 | 0.641 |
| Prelude CPT · LR 1e-4 · 2 passes | 53.3 | 61.8 | 47.5 | 50.0 | 66.0 | 56.9 | 1.267 | 0.612 |
| Prelude CPT · LR 1e-4 · 3 passes | 52.6 | 61.0 | 46.7 | 48.8 | 62.0 | 59.2 | 1.297 | 0.609 |
| Prelude CPT · LR 3e-4 | 49.1 | 56.9 | 43.6 | 47.3 | 20.0 | 19.0 | 1.279 | 0.680 |
| Prelude CPT · LR 1e-4 · pre-context parent | 53.2 | 62.6 | 47.6 | 51.6 | 65.0 | 59.2 | 1.243 | 0.641 |
| Apertus · 8B | 44.7 | 62.2 | 40.9 | 43.4 | 41.0 | 36.5 | 1.616 | 0.984 |
| EuroLLM · 9B | 25.5 | 49.1 | 22.5 | 21.5 | 24.0 | 17.1 | 2.646 | 1.847 |
| Gemma 4 · 12B | 43.9 | 63.7 | 39.3 | 41.5 | 64.0 | 63.0 | 1.851 | 1.173 |
| Qwen3.5 Base · 9B | 40.3 | 61.2 | 37.4 | 40.1 | 74.0 | 69.5 | 2.577 | 1.279 |
| DeepSeek V4.1 Flash 1017 · chat | 50.5 | 65.7 | 45.2 | 48.8 | 87.0 | 82.5 | — | — |
| GPT-SW3 Faroese CPT LoRA · 1.3B | 37.5 | 53.6 | 32.9 | 20.9 | CTX | CTX | 1.430 | 1.100 |
| GPT-SW3 Faroese translation · 6.7B | 52.3 | — | 45.5 | 35.3 | — | — | — | — |
| NLLB EN→FO adapted · 1.3B | 53.6 | — | 47.5 | 49.7 | — | — | — | — |
| Tower-Plus · 9B | 47.5 | — | 42.7 | 46.5 | — | — | — | — |

## Protocol notes & caveats

- **UTF-8 BPB comparability:** Because BPB normalizes total negative log-likelihood (in bits) by the exact UTF-8 byte count of the same text, it **is** directly comparable across models with different tokenizers (unlike token perplexity). Note that the HPLT4 holdout split was held out from our CPT runs, though external pretraining models are not guaranteed to have excluded those web documents.
- **Why DeepSeek V4.1 Flash 1017 · chat has blank likelihood/BPB cells:** It was served locally from native mixed FP8/FP4 weights on vLLM TP8, and our preflight parity check observed a 0.15-nat discrepancy between decode logprobs and teacher-forced prompt logprobs (`-0.169` vs. `-0.319`). Until that serving discrepancy is resolved, its raw-likelihood and BPB tasks (`PIQA`, `MultiBLiMP`, `SIB-200`, `BPB`) are intentionally withheld rather than reported. Its generation-based tasks (`EuroEval` chat, `FLORES`, `BOUQuET` chat, `GSM` 8-shot) are reported.
- **GPT-SW3 1.3B (`CTX` on GSM):** Native 2,048-token context cannot fit the 8-shot GSM prompt plus its 1,024-token generation budget (audited max ~2,213–2,356 tokens); marked `CTX` rather than substituting a shortened protocol.
- **Translation specialists** (adapted NLLB 1.3B, GPT-SW3 translation 6.7B, Tower-Plus 9B) use their native zero-shot interfaces on the exact same 1,012 FLORES EN→FO devtest pairs and corpus chrF scorer.
- **Pending cells** on the MegaCrawl arms reflect evaluations still running or queued; older protocol scores are never backfilled.
