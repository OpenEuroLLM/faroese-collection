# Small-Model Faroese Ablations (0.4B / 30BT Proxy Suite)

Working notes and standardized fast evaluation protocol for **small-scale pretraining data ablations** (e.g., ~0.4B non-embedding models trained on 30BT) used to screen Faroese corpora, filtering choices, and mix ratios before committing full 9B CPT compute.

---

## 1. Training Setup Reference

Small-scale pilot models follow Sampo Pyysalo's Megatron-LM Qwen3-like dense training script on Roihu:

- **Training script (pinned commit):** [`spyysalo/roihu-megatron-gpt/train-gpt.sh`](https://github.com/spyysalo/roihu-megatron-gpt/blob/8769570fc66bcdd09601198d502b1166297e3b7b/train-gpt.sh) ([latest `main`](https://github.com/spyysalo/roihu-megatron-gpt/blob/main/train-gpt.sh))
- **Pilot architecture (`openeurollm/lli-0.4b-*`):** Qwen3 dense-like (`28` layers, `hidden_size=1024`, `ffn=3072`, GQA `16` heads / `8` KV groups, `seq_len=4096`) with the 200,064-vocab `gpt-oss` tokenizer (`0.4B` non-embedding params / `0.85B` total params with untied embeddings).
- **Schedule:** 30B total tokens, WSD schedule (`20%` linear cooldown), AdamW (`betas=0.9, 0.95`, `wd=0.1`, `grad_clip=1.0`).

---

## 2. Standard Small-Model Proxy Suite (`small-model-proxy-suite`)

At 0.4B / 30BT scale, several benchmarks from our 9B suite (`base-cpt-suite-v3`) sit at random or near-zero floor (`GSM-Symbolic`, `BOUQuET`, `SemRel`, `Metaphor`, `PIQA parallel`, and `SIB-200 MCF`). To get fast, high-SNR comparisons (**~6–8 min on 1 GPU** per checkpoint instead of ~18–31 min), [`configs/small-model-proxy-suite.json`](../configs/small-model-proxy-suite.json) standardizes on **9 signal-bearing metrics**:

### Main averaged set (`5-task small-model proxy avg`, 0–100 ↑)

Unweighted mean of the 5 understanding/classification tasks that separate small models cleanly above chance:

| Task Key | Benchmark | Protocol | Primary Metric | Why included at 0.4B |
|---|---|---|---|---|
| `multiblimp_fao` | **MultiBLiMP-fo** | `faroese-public-harness-v2` (0-shot) | Accuracy % (raw) | Very strong morphosyntactic signal (`58.6 → 96.1`) |
| `global_piqa_nonparallel_cloze_fao_latn` | **PIQA non-parallel** | `faroese-public-harness-v2` (0-shot) | Accuracy % (UTF-8 byte-norm) | Strong lexical/cloze signal (`45.0 → 71.0`) |
| `sib200_fao_Latn_7shot_cf` | **SIB-200 `v2` CF** | `sib200-7shot-v2` (`profile-cf.json`, 5p mean) | Accuracy % (unnormalized) | Replaces MCF (near 14.3% chance at 0.4B) with clean topic signal (`11.4 → 32.8`) |
| `fosent` | **FoSent** | `euroeval-base-api-fork-v5-rstrip` (CLL) | MCC × 100 | Strong sentiment signal (`-3.6 → 26.6`) |
| `foqa` | **FoQA** | `euroeval-base-api-fork-v5-rstrip` (gen) | F1 % | Clear extractive QA emergence (`1.6 → 11.4`) |

### Companion translation & language-modeling metrics

Reported alongside the 5-task average (kept separate from the average because chrF and BPB have different scales/directions):

| Task Key | Benchmark | Primary Metric | Role |
|---|---|---|---|
| `reference_flores200_eng_Latn_fao_Latn` | **FLORES-200 EN→FO** | Corpus chrF (5-shot) ↑ | Clean bilingual generation signal (`6.8 → 16.6`) |
| `reference_flores200_fao_Latn_eng_Latn` | **FLORES-200 FO→EN** | Corpus chrF (5-shot) ↑ | Cross-lingual comprehension signal (`17.7 → 24.3`) |
| `lm-bpb` | **FLORES FO BPB** | FP32 UTF-8 BPB ↓ | **Primary uncontaminated OOD Faroese LM signal** (`3.732 → 1.498`) |
| `holdout-hplt4-bpb` | **HPLT4 FO holdout BPB** | FP32 UTF-8 BPB ↓ | In-domain web LM diagnostic *(interpret carefully when candidate data overlaps HPLT 3/4)* |

### Intentionally omitted floor tasks (at 0.4B / 30BT)

Empirically verified at floor on the pilot runs below (still runnable anytime via the full [`scripts/run_pretraining_eval.sh`](../scripts/run_pretraining_eval.sh)):
- `faroese-semantic-relations` (`~2 MCC`), `faroese-metaphorical-explanations` (`-2` to `+6 MCC`), `global_piqa_parallel_cloze_fao_latn` (`18–24%`, ~chance), `sib200_fao_Latn_7shot_mcf` (`11–16%`, ~14.3% 7-way chance — replaced by `CF`), `bouquet` (`5–8 chrF++`), and `gsm-symbolic` (`0–1%`).

---

## 3. Running the Standard Small-Model Suite

Use [`scripts/run_small_model_eval.sh`](../scripts/run_small_model_eval.sh) (a lightweight wrapper over `scripts/run_pretraining_eval.sh` that runs only the 5 signal-bearing stages, sets `MAX_MODEL_LEN=4096`, `SIB200_STYLE=cf`, `EUROEVAL_DATASETS="foqa fosent"`, and summarizes with `configs/small-model-proxy-suite.json`):

```bash
MODEL_PATH=openeurollm/lli-0.4b-10p-hplt3-fao-30bt \
OUTPUT_DIR=./outputs/lli-0.4b-10p-hplt3-fao-30bt \
RECONSTRUCT_HPLT4=1 \
  bash scripts/run_small_model_eval.sh
```

On HPC/ROCm clusters where EuroEval runs in a split CPU client venv, pass `LMEVAL_PYTHON`, `EUROEVAL_BIN`, `EUROEVAL_BACKEND=api`, and `HOLDOUT_JSONL` identically to [`docs/setup.md`](setup.md). The script writes `${OUTPUT_DIR}/summary.json` with `small_proxy_average` and all 9 task records.

---

## 4. First Pilot Results (2026-12-09)

Full machine-readable snapshot: [`results/small-model-ablations.json`](../results/small-model-ablations.json).

- **Baseline:** [`openeurollm/lli-0.4b-baseline-30bt`](https://huggingface.co/openeurollm/lli-0.4b-baseline-30bt) (`5d7bed98`) — 30BT monolingual English (Nemotron-CC v1 high actual).
- **10% Faroese:** [`openeurollm/lli-0.4b-10p-hplt3-fao-30bt`](https://huggingface.co/openeurollm/lli-0.4b-10p-hplt3-fao-30bt) (`0094bf55`) — same setup with 10% of English replaced by HPLT 3 Faroese (3B FO tokens).

### Main proxy suite (5-task avg + companion chrF / BPB)

| Model | **5-Task Proxy Avg ↑** | MultiBLiMP | PIQA nonpar | SIB-200 CF | FoSent | FoQA | FLORES EN→FO | FLORES FO→EN | FLORES BPB ↓ | HPLT4 BPB ↓* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lli-0.4b-baseline-30bt` (EN only) | 22.60 | 58.6 | 45.0 | 11.4 | -3.6 | 1.6 | 6.8 | 17.7 | 3.732 | 3.061 |
| **`lli-0.4b-10p-hplt3-fao-30bt`** (10% HPLT3 FO) | **47.60** | **96.1** | **71.0** | **32.8** | **26.6** | **11.4** | **16.6** | **24.3** | **1.498** | **0.688** |
| **Δ (10% FO vs. EN baseline)** | **`+25.00`** | `+37.5` | `+26.0` | `+21.5` | `+30.2` | `+9.9` | `+9.8` | `+6.6` | **`-2.235`** | `-2.373` |

*\*Note on HPLT4 BPB: 10% of 30BT = **3B Faroese tokens** on HPLT 3 (~15–20+ epochs of heavy repetition), and HPLT 3 overlaps our HPLT 4 web holdout split. That makes `HPLT4 BPB` (`0.688`) artificially close to 9B CPT runs while uncontaminated OOD `FLORES BPB` (`1.498`) gives a clean measure of genuine Faroese modeling quality.*

### Full `base-cpt-suite-v3` floor-check diagnostics (why the other 7 tasks are omitted)

| Model | Full 8-Task Avg | SemRel | Metaphor | PIQA par | SIB-200 MCF | BOUQuET sent / para | GSM `v2` orig / synth |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lli-0.4b-baseline-30bt` | 18.15 | 2.2 | 5.9 | 24.3 | 11.3 | 6.5 / 5.4 | 1.0 / 0.7 |
| `lli-0.4b-10p-hplt3-fao-30bt` | 29.92 | 1.8 | -2.1 | 18.4 | 16.1 | 7.6 / 6.4 | 0.0 / 0.6 |

---

## 5. Practical Recommendations for Upcoming 0.4B Data Ablations

1. **Lower the Faroese share to avoid extreme multi-epoch memorization:** At 30BT total tokens, **1%–2% Faroese** (`300M–600M` FO tokens ≈ **1–3 epochs** on HPLT4 or `OpenEuroLLM-faroese`) avoids 15–20× repetition while preserving strong signal on the 5-task proxy average, FLORES chrF, and FLORES BPB.
2. **Decontaminate Faroese training splits against both holdouts and evaluation benchmarks:** Neither raw HPLT 3/4 nor `V4ldeLund/OpenEuroLLM-faroese` removes our frozen 3,103-doc `hplt4-fo-lm-v1` holdout or downstream Faroese eval benchmarks upstream. Before packing Faroese training data, run [`scripts/decontaminate_holdout.py`](../scripts/decontaminate_holdout.py) with `--decontaminate-benchmarks` (exact ID + canonical URL + raw/normalized SHA-256 + 100%-recall token-set Jaccard ≥ 0.80 + FLORES substrings + **8-word n-gram & exact-field SHA-256 exclusion** over MultiBLiMP, Global PIQA, SIB-200, GSM-Symbolic, FoQA, FoBLiMP, FoBCoMP, FineWeb2 `test`, NordicDSL `test`, FC3 `val`, FLORES-200, and BOUQuET):
   ```bash
   python scripts/reconstruct_bpb_holdouts.py --dataset all --output-dir data/bpb-holdouts
   python scripts/decontaminate_holdout.py \
     --input /path/to/faroese_train_shards/ \
     --output /path/to/faroese_train_clean/ \
     --hplt4-holdout data/bpb-holdouts/hplt4-fo-lm-v1/documents.jsonl \
     --flores-holdout data/bpb-holdouts/flores-fo-lm-v1/documents.jsonl \
     --decontaminate-benchmarks \
     --report /path/to/decontam-report.json
   ```
   *(Pass `--dry-run` to audit leakage first, `--euroeval-cache-dir <dir>` to also include local EuroEval `.arrow` datasets such as `FoSent`/`SemRel`/`Metaphors`/`FoNE`, or `--extra-benchmark <path>` for any extra eval file. If training directly on raw uncleaned corpora for fast screening, omit `RECONSTRUCT_HPLT4=1` and compare on `5-task small-model proxy avg` + `FLORES BPB` + `FLORES chrF`.)*
3. **Use `5-task small-model proxy avg` + `FLORES BPB` as primary selection criteria:** Both are free of HPLT3↔HPLT4 web holdout overlap and show large, clean separation even at 0.4B / 30BT (`+25.0` pts on the 5-task average, `-2.235` BPB on FLORES).
4. **Keep small-model ablation results separate from the 9B CPT leaderboard:** Log new 0.4B/1B runs in `results/small-model-ablations.json` and Section 4 above rather than `results/runs/*.json` so the main 9B overview heatmap stays focused on production-scale models.
