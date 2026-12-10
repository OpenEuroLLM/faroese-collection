# Faroese Evaluation Suite: Selection, Configuration & Rationale

A key lesson from our base-model and CPT experiments is to **keep a clear separation between base-model evaluation and post-trained (chat/instruct) evaluation**:

- **Base / CPT models** should be evaluated with **completion-native protocols**: model-native BOS tokenization, full candidate log-likelihood for classification/MCQ, few-shot continuation cues, and explicit stop strings for generative tasks, plus held-out UTF-8 bits-per-byte (BPB).
- **Post-trained / SFT models** should be evaluated with **chat-native protocols**: chat templates, zero-shot instruction/format compliance, JSON/tool schemas, and native-speaker fluency checks.

Mixing chat-first defaults into base-model evaluation confounds Faroese language capability with instruction/formatting adherence and can hide real differences between base models and CPT checkpoints.

---

## Canonical Primary Metrics (Code-Enforced)

The machine-readable suite manifest [`configs/base-cpt-suite-v3.json`](../configs/base-cpt-suite-v3.json) is the current single source of truth enforced by `scripts/run_pretraining_eval.sh` and `scripts/summarize_run.py` (adopting 5-prompt native Faroese `sib200-7shot-v2` MCF alongside native-speaker-reviewed `gsm-symbolic-cot-8shot-v2`; earlier `v1`/`v2` manifests and task configs remain archived for provenance). Every experiment card in `experiments/` references its suite manifest directly. For small-scale (0.4B–1B) data ablations where harder tasks sit at chance floor, see the fast 5-task proxy suite in [`docs/small-model-ablations.md`](small-model-ablations.md) (`configs/small-model-proxy-suite.json` + `scripts/run_small_model_eval.sh`).

| Task | Primary Metric Key | Scale / Direction | Secondary Diagnostics | In 8-Task Avg? |
|---|---|---|---|---|
| **FoSent** | `test_mcc` | MCC × 100 (↑) | `test_macro_f1` | Yes |
| **FoQA** | `test_f1` | F1 % (↑) | `test_em` | Yes |
| **Semantic Relations** | `test_mcc` | MCC × 100 (↑) | `test_accuracy` | Yes |
| **Metaphor Explanations** | `test_mcc` | MCC × 100 (↑) | `test_accuracy` | Yes |
| **MultiBLiMP-fo** | `acc,none` | Raw accuracy % (↑) | `acc_norm,none` | Yes |
| **Global PIQA (parallel)** | `acc_bytes,none` | UTF-8 byte-norm accuracy % (↑) | `acc,none`, `acc_norm,none` | Yes |
| **Global PIQA (nonparallel)** | `acc_bytes,none` | UTF-8 byte-norm accuracy % (↑) | `acc,none`, `acc_norm,none` | Yes |
| **SIB-200 7-shot MCF (5p)** | `acc,none` | Unnormalized accuracy % (5-prompt mean, ↑) | `macro_f1,none`, `weighted_f1,none`, per-prompt `p0`–`p4` | Yes |
| **FLORES-200 EN→FO / FO→EN** | `chrf,none` | Corpus **chrF** (`word_order=0, beta=2`, ↑) | `bleu,none`, `spbleu,none`, `ter,none` | No |
| **BOUQuET sent / para (EN→FO)** | `sentence_mean_chrfpp` | Native sentence-mean **chrF++** (↑) | `corpus_chrf` (`word_order=0`), `corpus_chrfpp` | No |
| **GSM-Symbolic orig / synth** | `exact_match,strict-match` | Strict-match EM % (↑) | `exact_match,flexible-extract`, strict valid rate | No |
| **FLORES FO BPB** | `utf8_bpb` | UTF-8 bits per byte (↓) | `token_perplexity` | No |
| **HPLT4 FO Holdout BPB** | `utf8_bpb` | UTF-8 bits per byte (↓) | `token_perplexity` | No |

*(Why these choices: MCC for imbalanced classification, UTF-8 byte-normalized accuracy for PIQA per publisher guidance, unnormalized accuracy for balanced 7-shot SIB-200 to avoid character-length bias, pure corpus **chrF** for FLORES-200, strict-match EM for 8-shot GSM CoT, and tokenizer-agnostic UTF-8 BPB for language modeling.)*

---

## 1. Selected Base & CPT Evaluation Suite (16 Metrics)

### A. Language understanding & classification (8-task overview)

| Benchmark | Framework & Config | Split / Size | Prompting & Scoring | Notes |
|---|---|---|---|---|
| **FoQA** (reading comprehension) | EuroEval (`jonabur/EuroEval@e0d1ebcc`, PR #11) | val / 128 × 10 bootstrap iters | Base mode, few-shot, free generation (`stop=["\n\n"]`), trailing prompt whitespace stripped on both vLLM and LiteLLM paths; **F1** (primary) & EM | GPT-SW3 1.3B uses a documented 0-shot exception at 2,048 context. |
| **FoSent** (sentiment) | EuroEval (`--use-candidate-loglikelihood`, PR #10) | val / 40 × 10 bootstrap iters | Base mode, few-shot, full multi-token candidate log-likelihood (unnormalized); **MCC×100** (primary) & Macro F1 | Small validation set (40 items); treat small deltas cautiously. |
| **Faroese Semantic Relations** | EuroEval (`--use-candidate-loglikelihood`) | val / 87 × 10 bootstrap iters | Same candidate log-likelihood setup; **MCC×100** (primary) & Accuracy | Native setup uses 5 demos for 6 labels. |
| **Faroese Metaphorical Explanations** | EuroEval (`--use-candidate-loglikelihood`) | val / 35 × 10 bootstrap iters | Same candidate log-likelihood setup; **MCC×100** (primary) & Accuracy | Small validation set (35 items). |
| **MultiBLiMP-fo** (morphosyntax) | LumiOpen `lm-eval@ae57daf4` (`configs/public-harness-v2/`) | `train` (sole split) / 232 minimal pairs | 0-shot candidate log-likelihood; **raw accuracy %** (primary) & char-norm | Strong modern Faroese agreement signal. |
| **Global PIQA** (parallel & nonparallel) | LumiOpen `lm-eval@ae57daf4` (`configs/public-harness-v2/`) | `test` / 103 parallel, 100 nonparallel | 0-shot candidate log-likelihood; **UTF-8 byte-normalized accuracy %** (publisher recommended) | Small test sets (~100 items each). |
| **SIB-200 (`fao_Latn`)** (topic classification) | LumiOpen `lm-eval@ae57daf4` (`configs/sib200-7shot-v2/`; historical `v1` frozen) | `test` / 204 | **7-shot class-balanced native Faroese MCF** (1 shuffled demo/topic from `train`, seed `4242`, averaged over 5 paraphrases `p0`–`p4`), unnormalized candidate log-likelihood over native Faroese labels; **5-prompt mean Accuracy %** (primary), Macro F1, Weighted F1 | Replaces 1-prompt English-label `v1`, cutting seed SD >2× (`2.14` → `0.99 pp`), raising FoQA correlation (`+0.65` → `+0.94`), and restoring strict Prelude CPT monotonicity. Companion 5-prompt CF config (`profile-cf.json`) shipped for weak-model diagnostics. |

### B. Translation, math reasoning & language modeling

| Benchmark | Framework & Config | Split / Size | Prompting & Scoring | Notes |
|---|---|---|---|---|
| **FLORES-200 (EN→FO & FO→EN)** | LumiOpen `lm-eval@ae57daf4` (`configs/flores200-reference-v1/`) | `devtest` / 1,012 pairs per direction | 5-shot from `dev`, seed `4242`, newline stop, 256-token cap, no chat template; **corpus chrF** (primary; `beta=2`, `word_order=0`), plus BLEU, spBLEU, TER | Already standardized on pure character-level **corpus chrF**. Translation specialists run the exact same 1,012 EN→FO pairs and corpus chrF scorer through their native zero-shot interfaces. |
| **BOUQuET (EN→FO)** | Native publisher `bouquet_eval` | `dev` / 504 sentences, 120 paragraphs | 5 fixed FLORES-train demos, 1,024-token cap for base models; native publisher **sentence-mean chrF++** (`word_order=2`) | Paragraph-level translation is especially informative for coherence and naturalness. Note this currently reports BOUQuET's native **chrF++** (not `chrF`); corpus **chrF** (`word_order=0`) can also be computed from the saved generations if standardizing on `chrF` across all translation evals. |
| **GSM-Symbolic (`fao`)** | LumiOpen `lm-eval@ae57daf4` (`configs/gsm-symbolic-cot-8shot-v2/`; historical `v1` frozen) | `test_original` (100) + `test_synthetic` (2,000 = 20×100 groups) | **8-shot Faroese CoT** (`Spurningur:/Svar:`, ending in `Svarið er <N>.`), greedy 1,024-token cap, `Spurningur:`/`Q:`/EOS stops, native BOS; **strict-match exact match %** | Replaces 0-shot Inspect base fallback (see §2 below). Requires >2,356-token context (`CTX` on 2,048-context models). `v2` integrates native-speaker-reviewed Faroese demos (do not mix `v1` and `v2` scores). |
| **FLORES FO BPB ↓** | Standalone FP32 likelihood (`configs/bpb-holdouts/flores-fo-lm-v1-index.json`) | 256 frozen Faroese FLORES sentences (35,552 UTF-8 bytes) | FP32 eager, context 2,048, UTF-8 byte denominator | Tokenizer-agnostic language modeling signal; reconstructed directly from public `facebook/flores` (`dev`) via zero-text index. |
| **HPLT4 FO Holdout BPB ↓** | Standalone FP32 likelihood (`configs/bpb-holdouts/hplt4-fo-lm-v1-index.json`) | 3,103 held-out HPLT4 docs (5,909,732 UTF-8 bytes) | FP32 eager, context 2,048, stride 256, per-doc reset | Shared-text holdout excluded from our CPT runs (not guaranteed unseen by external baselines); reconstructed locally from public HPLT 4.0 clean shards via zero-text index. |

### Reconstructing the Shared-Text BPB Holdouts (Zero-Text Indexes)

No raw corpus text is stored or redistributed in this repository. Instead, [`configs/bpb-holdouts/`](../configs/bpb-holdouts/) contains two zero-text index manifests pinning exact upstream revisions, shard checksums, row indices, and per-document SHA-256 hashes:

- [`flores-fo-lm-v1-index.json`](../configs/bpb-holdouts/flores-fo-lm-v1-index.json) — 256 row indices into public `facebook/flores@71abf77d` (`eng_Latn-fao_Latn`, `dev`), matching the exact 256 Faroese sentences from `EuroEval/flores-en-fo` (`val`) without needing gated credentials (`35,552` UTF-8 bytes).
- [`hplt4-fo-lm-v1-index.json`](../configs/bpb-holdouts/hplt4-fo-lm-v1-index.json) — 3,103 `(shard, row, hplt_id, record_id, text_sha256)` pointers into the 6 public HPLT 4.0 clean `fao_Latn` shards (`https://data.hplt-project.org/four/clean/fao_Latn/{5,6,7,8,9,10}_1.jsonl.zst`), verifying byte-for-byte reconstruction (`5,909,732` UTF-8 bytes, JSONL SHA-256 `855c910a5999fcf755bc100a13f62abe7665468d928a33a57cadf7029877bd9a`).

Reconstruct locally with [`scripts/reconstruct_bpb_holdouts.py`](../scripts/reconstruct_bpb_holdouts.py):

```bash
# Reconstruct both splits (downloads public HPLT4 clean fao_Latn shards if --hplt4-dir is omitted)
python scripts/reconstruct_bpb_holdouts.py --dataset all --output-dir data/bpb-holdouts

# Or point to existing local HPLT4 clean fao_Latn *.jsonl.zst shards (no network download)
python scripts/reconstruct_bpb_holdouts.py \
  --dataset hplt4 \
  --hplt4-dir /path/to/hplt4/fao_Latn \
  --no-download \
  --output-dir data/bpb-holdouts
```

`scripts/run_pretraining_eval.sh` automatically uses `flores-fo-lm-v1-index.json` for FLORES BPB, and will score `hplt4-fo-lm-v1` automatically when given `HOLDOUT_JSONL=/path/to/documents.jsonl`, `HPLT4_SHARDS_DIR=/path/to/fao_Latn`, or `RECONSTRUCT_HPLT4=1`.

---

## 2. Key Configuration Choices for Base Models

1. **EuroEval candidate log-likelihood (`--use-candidate-loglikelihood`, PR #10) & prompt stripping (PR #11):**
   - EuroEval’s default classification mode is intentionally generation-based (top-k first-token logprob lookup + fallback) to stay compatible with closed APIs. For base/CPT evaluation, scoring **every candidate label** over all continuation tokens via `prompt_logprobs` (native vLLM) or `echo=True` (OpenAI-compatible vLLM via LiteLLM) gives stable, format-independent MCC/F1.
   - Aligning `LiteLLMModel` base-prompt trailing-whitespace stripping with `VLLMModel._strip_prompts_if_needed()` prevents subword-boundary artifacts on generative base tasks like `FoQA` (+30–36 F1 on served base models).
   - Both improvements have been shared with EuroEval’s maintainer for upstream integration alongside EuroEval’s existing `--use-bits-per-character` (BPC) scoring.

2. **SIB-200 7-shot balanced native Faroese MCF (`sib200-7shot-v2`, superseding `v1`):**
   - Stock `lm-eval` `sib200_fao_Latn` scores 0-shot English topic labels after Faroese text, causing severe base-model class collapse. Our `v1` 7-shot balanced English-label setup fixed collapse, but single-prompt English-label evaluation still showed `2.14 pp` seed SD and weak correlation with human-annotated FoQA (`ρ = +0.65`).
   - Following a 10-protocol, 14-model, 3-seed pilot (182 runs; see [Issue #7](https://github.com/OpenEuroLLM/faroese-collection/issues/7)) inspired by FIN-bench v2 (`arXiv:2512.13330`), `sib200-7shot-v2` adopts **7-shot class-balanced Multiple-Choice Formulation (MCF)** with native Faroese prompts and topic labels averaged across 5 paraphrases (`p0`–`p4`). It cuts seed SD to `0.99 pp`, raises FoQA correlation to `ρ = +0.94`, and is the only tested protocol with a strictly monotonic Prelude `LR 3e-5` CPT curve. Companion Cloze Formulation (`profile-cf.json`) configs are shipped alongside MCF for weak-model diagnostics where repeated fixed-order label lists can introduce positional bias (e.g., `EuroLLM 9B`, `GPT-SW3 1.3B`). Full 20-model comparison results are in [`results/sib200-7shot-v2-20261208.json`](../results/sib200-7shot-v2-20261208.json).

3. **GSM-Symbolic 8-shot Faroese CoT in LumiOpen `lm-eval` (`gsm-symbolic-cot-8shot-v2`, superseding draft `v1`):**
   - The publisher’s Inspect AI task for `danish-foundation-models/multilingual-gsm-symbolic` is designed for chat/instruct models (0-shot `user: <instruction>\n`, `\boxed{}` output, no stop strings). In addition, Inspect’s `VLLMAPI(use_chat_template=False)` fallback template currently omits `{{ bos_token }}`, so BOS-requiring base models (Gemma 4 12B, EuroLLM 9B, Apertus 8B) ran without BOS and entered repetition loops (2–3% accuracy).
   - Adapting upstream `lm-eval`’s `gsm8k-cot.yaml` format to Faroese (`Spurningur:/Svar:`, 8 native-speaker-reviewed Faroese CoT demos in `v2`, native BOS via `lm-eval --model vllm`, stop strings, and European/English thousands-separator normalization so `72.900` matches `72900` without touching decimals) restored Gemma 4 12B to **68.0% / 62.9%** and Apertus 8B to **42.0% / 36.9%** while running all 2,100 items in 2–3 minutes per model. All 18 comparison models have been rerun under `v2` (mean delta vs. draft `v1`: `+0.44` pp original / `-0.09` pp synthetic; full comparison in [`results/gsm-symbolic-cot-8shot-v2-20261208.json`](../results/gsm-symbolic-cot-8shot-v2-20261208.json)).

---

## 3. Benchmarks Evaluated and Not Selected for Base/CPT Reporting

We retain historical measurements in internal audit views, but exclude or defer the following from our standard **base/CPT** suite:

### A. Deferred to post-training (SFT / RL)
These are valuable benchmarks, but they specifically test chat, tool-use, instruction adherence, or grounded generation and are best evaluated after post-training:
- **`multi-ifeval-fo`** (477 prompts, 711 verifiable constraints) — strong primary automated IF benchmark for SFT (note canonical IFEval word-counting parity is being aligned upstream).
- **`multi-bfcl-fo`** (256 val, function/tool calling) — strong SFT tool-use benchmark (upstream is tightening optional/unexpected argument checks).
- **`ragtruth-fo`** (256 val, detector-estimated groundedness/hallucination rate) — pair with response-length and refusal diagnostics during SFT eval.
- **`zebra-puzzles-easy-fo` & `zebra-puzzles-hard-fo`** (128 + 128 val) — multi-step logic reasoning; needs a larger token budget than 256 tokens for reasoning models and strict house-key/overcompleteness validation.

### B. Excluded from base/CPT reporting (better alternatives or base-format mismatch)
- **EuroEval `FoNE`, `WikiANN-fo`, `GerLangMod-fo`:** Require multi-key JSON output without guided decoding. Base models frequently fail JSON syntax (up to 90–100% on some checkpoints), confounding NER/grammar with formatting. Revisit after SFT (or with guided decoding).
- **EuroEval `faroese-grammatical-correctness` (GEC):** Exact single-reference matching without clean negatives or partial edit credit makes base-model commentary/formatting heavily confound grammaticality.
- **EuroEval `flores-en-fo` / `flores-fo-en`:** Replaced by native LumiOpen `FLORES-200` over the full 1,012 devtest split with standard corpus chrF/BLEU/spBLEU/TER (avoiding 256-row bootstrapped subsampling and blank-line stopping artifacts on base completions).
- **EuroEval `scala-fo`:** Constructed from historical/biblical UD FarPaHC with heuristic corruptions; we prefer `MultiBLiMP-fo` for modern Faroese morphosyntax alongside shared-text BPB.
- **EuroEval `multi-wiki-qa-fo`:** Synthetic QA with substantial train/validation passage overlap; we prefer human-validated `FoQA`.
- **`FoSTS`:** Embedding-model benchmark (separate model class from causal LMs).
- **Trygvi small chat diagnostics (`morphological_understanding`, `translation_accuracy`, `grammar_rule_application`):** Small chat-formatted probes better suited to post-training diagnostics.
- **Historical `sib200_fao_Latn` (0-shot) and Inspect `gsm-symbolic` (0-shot):** Superseded by `sib200-7shot-v1` and `gsm-symbolic-cot-8shot-v1` for base/CPT comparisons.

---

## 4. Protocol Hygiene Rules

- **Version every behavioral change:** Any change to prompts, demonstrations, tokenization/BOS, stopping, parsing, or scoring starts a new protocol ID and requires fresh runs for all compared models. Never backfill missing cells from an older protocol.
- **Check context capacity before running:** Verify that every prompt plus generation budget fits the model’s native context (`CTX` if it does not; never silently truncate).
- **Report English retention alongside Faroese gains** during CPT/SFT (e.g., FLAG held-out loss during CPT; English IFEval / BFCL / math / chat evals during SFT).
