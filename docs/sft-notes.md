# Faroese SFT Data & Post-Training Notes

Working notes on designing a Faroese SFT mix alongside a general English SFT foundation (such as Poro 3 English SFT), with two core goals:
1. **Preserve natural Faroese generation** (avoid introducing translationese from machine-translated assistant answers).
2. **Exclude Llama-derived data** (check both the Faroese *and* English sides — permissive dataset licenses like `cc-by-4.0` do not guarantee non-Llama generation).

---

## 1. Landscape of Public Faroese Instruction Sources

Headline row totals overstate the usable general-assistant pool because large collections are dominated by narrow lexical/FLAN tasks or contain benchmark overlaps. Separate **prompt origin** from **answer origin**:

| Source | Data Type | Recommended Purpose | Rows | Median Answer Words | Practical Assessment |
|---|---|---|---:|---:|---|
| **[Setur/fo-instruct](https://huggingface.co/datasets/Setur/fo-instruct)** | Human Q&A pairs | **General SFT native seed** (+ ~70-row eval holdout) | 571 | 15 | Clean native conversational Q&A anchor (CC BY 4.0); short answers (only 1 ≥ 100 words). |
| **Ombudsman `opinion_to_headnote`** (in `faroese-flan-lum`) | Grounded document summaries (template Q / human A) | **General SFT summarization seed** | 32 | 131 | Clean grounded long-document summarization (~3K-word input). Very small, high quality. |
| **Parliamentary Q&A** (`logting-spurningar`) & **Ombudsman `opinion_to_conclusion`** | Institutional / legal Q&A (human answers) | **Hold out or ablate separately** (needs prompt reframing) | 213 + 157 | 344 / 799 | Substantive human prose (~231K answer words), but targets assume ministerial/official voice and facts/statutes absent from the prompt. |
| **`dfm12-dyna-instruct-fo`** (curated subset of `dynaword-reverse-instruct`, 8,609 total) | Reverse-instruct (Gemma 4 31B Q / **human** BLARK & Wiki A) | **General SFT scale-up (native Faroese targets)** | 4,965 | 68 | Strongest scale-up candidate with 100% original human Faroese answers. Screen for clipped openings; decontaminate Wikipedia/FoQA and Sosialurin/FoNE. |
| **`muri-it-wikipedia`** | Reverse-instruct (MADLAD/Mixtral Q / **human** Wiki A) | **Optional general SFT expansion** (after prompt filtering) | 5,795 | 68 | Non-Llama prompts + human Wikipedia answers; prompts benefit from filtering (some non-question statements/truncations) and require FoQA decontamination. |
| **`faroese-flan-sprotin` (EN→FO)** | Human parallel sentence translation | **EN→FO translation SFT** (or capped auxiliary) | 126,364 | 6 | Useful when filtered to longer sentences or run as a dedicated translation track; don't let short pairs dominate general SFT. |
| **`dfm12-multilingual-synthetic-fo`** | Fully synthetic chat, multi-turn, math/code & tools | **Deferred** (pending teacher lineage & license check) | 70,000 | — | Broadest nominal coverage (including 15K multi-turn), but full teacher lineage is not certified Llama-free and per-row licenses need reconciliation. |
| **`Llama3.3_Distil_Open_Faroese`, `Setur/alpaca_fo_synthetic`, benchmark-overlapping Dyna subsets, `ravnlex`/`DALA`/lexical FLAN** | Llama-distilled, MT-translated, eval-derived, or narrow lexical/corruption tasks | **Excluded from general SFT** | — | — | Excluded by license/lineage policy, benchmark hygiene, or narrow task scope. |

---

## 2. Recommended Experimental Ladder (Human-Answer-First)

To directly test how much cross-lingual instruction following transfers from English SFT with minimal native Faroese supervision (without translationese):

1. **Arm 0 — English-only SFT control:** Verified English SFT mix on the best CPT checkpoint (measures pure zero-shot EN→FO transfer). *Note: audit the English side for Llama-generated datasets (e.g., `OpenMathInstruct-2`, `Llama-Nemotron-Post-Training-Dataset`) if enforcing a strict zero-Llama-generated policy.*
2. **Arm 1 — Minimal pure-native seed (~530 rows):** English SFT + `Setur/fo-instruct` (~500 train rows) + Ombudsman `opinion_to_headnote` (32 rows). Zero synthetic prompts, zero translations.
3. **Arm 2 — Native-answer scale-up (~5K rows):** Add decontaminated `dfm12-dyna-instruct-fo` (~4.5K–4.9K rows). Assistant loss stays 100% on original untranslated Faroese prose.

**Exposure rule:** Cap Faroese repetition at **2–4 epochs** and size the English SFT subset accordingly (e.g., 150K–400K diverse English conversations) rather than repeating a few hundred Faroese rows 50–100× to match a multi-million-row English pool.

---

## 3. Handling Missing Reasoning Traces (`<think>` Tags & Loss Masking)

When mixing trace-free Faroese SFT data into a dual-mode reasoning SFT mix (Qwen3.5 / Poro 3 template with `enable_thinking=True/False`):

- **Do NOT put training loss on empty `<think>\n\n</think>\n\n`** (default `qwen3p5-tools` template): that actively teaches the model to emit an empty thinking block whenever the user writes in Faroese, collapsing Faroese reasoning.
- **DO mask empty `<think>\n\n</think>\n\n` from the loss** (e.g., Poro 3’s `qwen3p5-tools-maskthink` template):
  - Masked prefix (loss = 0): `<|im_start|>assistant\n<think>\n\n</think>\n\n` — matches `enable_thinking=False` at inference byte-for-byte.
  - Supervised target (loss = 1): `<native Faroese answer><|im_end|>\n`.
- **Two important safeguards:**
  1. **Match with 10–15% English `maskthink`-empty examples** (reasoning stripped) so empty `<think>\n\n</think>\n\n` means *"non-thinking mode in any language"*, not *"output Faroese."*
  2. **Do not machine-translate `<think>` traces into Faroese.** If you also want `enable_thinking=True` to work reliably on Faroese prompts, add a small bridge set (~1K–2K items) of **Faroese prompt → English `<think>` rationale (non-Llama teacher) → original native Faroese answer**, keeping Faroese output 100% untranslated.

---

## 4. Evaluating Post-Trained Faroese Models

Combine four layers:
1. **Automated Faroese post-training benchmarks:** `multi-ifeval-fo`, `multi-bfcl-fo`, `ragtruth-fo`, `zebra-puzzles-easy/hard-fo` (plus optionally `FoNE` / `GEC` now that SFT unlocks structured formatting).
2. **Core Faroese capability & regression checks:** `FoQA`, `GSM-Symbolic`, `Global PIQA`, `SIB-200`, `MultiBLiMP-fo`, `FLORES-200`, and `BOUQuET` (especially paragraph-level chrF++).
3. **Naturalness & non-translationese checks (essential):** Held-out native prompt set (~70 held-out `fo-instruct` + 30–50 newly authored open-ended/multi-turn Faroese prompts), automated language-compliance/drift checks (especially post-`</think>`), and a **blind native-speaker pairwise preference check (30–50 prompts)** comparing Arm 0 vs. Arm 1 vs. Arm 2.
4. **English retention:** Standard English `IFEval`, `BFCL`, math, and chat evaluations.
