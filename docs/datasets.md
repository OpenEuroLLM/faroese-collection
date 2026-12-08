# Faroese Datasets: Inventory, Type, Quality & Purpose

Working notes on public Faroese pretraining, parallel, instruction, and language-ID corpora (checked December 2026). No raw data is redistributed here; always check per-source terms before training or redistribution.

> **Accounting rule:** Keep units distinct (documents, words, characters, tokenizer-specific tokens) and **do not sum overlapping collections** — several datasets merge or repackage the same underlying sources (Common Crawl / HPLT / FineWeb2 / MegaCrawl, BLARK, Wikipedia, laws, and parliament transcripts).

---

## 1. Pretraining / CPT Corpora

| Source | Data Type | Recommended Purpose | Published / Observed Size | License / Terms | Quality & Preparation Notes |
|---|---|---|---|---|---|
| **[V4ldeLund/OpenEuroLLM-faroese](https://huggingface.co/datasets/V4ldeLund/OpenEuroLLM-faroese)** *(rev `97c1ebee`)* | Merged & deduplicated web crawl | **Primary CPT web pretraining candidate** | 538,906 docs · 593.99M Llama-3 tokens | Apache 2.0 packaging; underlying source licenses apply | Merges **Faroese MegaCrawl (`hplt_filtered`) + HPLT v4.0 clean (`fao_Latn`) + FineWeb2 (`fao_Latn`)**, deduplicated with HPLT MinHash. Do **not** sum with those three inputs. Verify holdout/benchmark decontamination (including FineWeb2 `test`) before training. |
| **[HPLT v4.0 clean (prerelease)](https://data.hplt-project.org/four/clean/)** | Web crawl (LID-filtered) | **CPT web pretraining** (current baseline) | 349,930 docs · 286.6M Gemma-3 tokens (~194.2M Prelude tokens after local dedup + decontam) | Packaging CC0; underlying web-text rights apply | GlotLID + OpenLID agreement filtering. Clean baseline web crawl; inherited LID still warrants sampling for Icelandic drift. Included in `OpenEuroLLM-faroese`. |
| **[Faroese MegaCrawl](https://huggingface.co/datasets/danish-foundation-models/faroese-megacrawl)** *(rev `bd34a6cd`)* | Web crawl (site-collection crawl + HPLT cleaning) | **CPT web pretraining** (active comparison) | `train.faroese_text`: 480,999 nonempty docs (**703.5M Prelude training tokens**); `hplt_filtered`: 163,817 docs (307M Llama-3 tokens) | ODC-BY 1.0 (collection); original web-text rights apply | Substantial unique URLs beyond HPLT4 and FineWeb2. Note `train` uses `faroese_text` while `hplt_filtered` uses `text` (and is merged into `OpenEuroLLM-faroese`). |
| **[FineWeb2 (`fao_Latn`)](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)** | Web crawl (GlotLID-filtered) | **CPT web pretraining** (`train`); reserve `test` for eval | 291,151 train docs · 2,991 test docs | ODC-BY 1.0 + Common Crawl terms | Complementary to HPLT4 (105,764 exact-text overlaps; 185,386 distinct train texts). Merged into `OpenEuroLLM-faroese`. Keep `test` reserved for eval. |
| **[MMG-2026-open](https://huggingface.co/datasets/Setur/MMG-2026)** | Curated institutional, legal, news, reference, speech & literary corpora | **CPT curated / high-register prose** (after rights & language screening) | 65 corpora · 58.98M XML words | Per-corpus: CC BY, CC BY-SA, public domain, Faroese Copyright Act §9 official docs, LGPL (historical Gospel); metadata CC BY 4.0 | Rich non-web Faroese prose. Check XML headers for per-document rights, separate ASR/OCR/historical orthography, and screen official reports for Danish passages. |
| **[Faroese Dynaword](https://huggingface.co/datasets/danish-foundation-models/faroese-dynaword)** | Curated multi-domain bundle (BLARK, parliament ASR, laws, Wikipedia, Sosialurin) | **CPT curated mix** (overlaps MMG — count once) | 6 subsets · 410,889 rows · 59.82M Llama-3 tokens | Metadata CC0; texts CC BY 4.0, CC BY-SA 4.0, or CC0 laws | Clean packaging of BLARK small (22.3M), FPSC ASR (16.6M), Lógir (14.4M), Wikipedia (5.5M), Ravnursson ASR (0.8M), Sosialurin (0.3M). Do **not** use synthetic `country_relevance` / descriptions for LID. Decontaminate Wikipedia (FoQA) and Sosialurin (FoNE). |
| **[HPLT v3.0](https://hplt-project.org/datasets/v3.0)** | Web crawl | Historical reference only (superseded by HPLT4) | 323,746 docs · 272.7M Gemma-3 tokens | Packaging CC0; web rights apply | Retained only for historical comparisons. |
| **[FC3](https://huggingface.co/datasets/vesteinn/FC3)** | Web crawl | Pending review (license & LID check); keep `val` reserved | 88,247 train docs · 9,795 val docs | Card lists generic `cc` (version unspecified) | Held pending license clarification and overlap/LID audit. |
| **[MADLAD-400 (`fo` clean)](https://huggingface.co/datasets/allenai/madlad-400)** | Web crawl | Not currently prioritized (smaller than HPLT4/FineWeb2) | 48,959 docs (5 accessible shards) | Card lists ODC-BY / CC BY 4.0; web rights apply | Not included in the current CPT mix. |

---

## 2. Parallel & Translation Corpora

| Source | Data Type | Recommended Purpose | Size | License | Quality & Preparation Notes |
|---|---|---|---|---|---|
| **Sprotin EN→FO** (in `faroese-flan-sprotin`) | Human parallel sentences (Tatoeba EN → Sprotin FO) | **EN→FO translation SFT** (or capped auxiliary in general SFT) | 126,364 pairs (median 6 FO words) | MIT (Sprotin FO) + CC BY 2.0 FR (Tatoeba EN) | Clean human translations, mostly short sentences; cap exposure or filter to longer sentences in general SFT. |
| **[barbaroo/fo_en_synthetic](https://huggingface.co/datasets/barbaroo/fo_en_synthetic)** | Back-translated parallel (GPT-SW3 EN source / human BLARK FO target) | **EN→FO translation SFT ablation** | 68,260 pairs | Model license linked; check BLARK source terms | Synthetic English input paired with original Faroese BLARK sentences; not new Faroese prose. |
| **[ITU Faroese–Danish](https://huggingface.co/datasets/strombergnlp/itu_faroese_danish)** | Human parallel sentences (DA↔FO) | **Cross-Nordic translation SFT** | 3,995 pairs | CC BY 4.0 | Native-speaker translations (Europarl, Dimmalætting, Tatoeba); protect Tatoeba/NordicDSL overlaps. |
| **GATITOS EN→FO** | Human bilingual lexicon | **Lexical / terminology auxiliary** | 3,999 EN segments (3,704 single-token) | CC BY 4.0 | Single-word vocabulary mappings rather than general sentence translation. |
| **[OPUS `fo–en`: NLLB v1](https://opus.nlpl.eu/NLLB/fo&en/v1/NLLB)** | Mined web bitext (LASER3) | **High-volume EN↔FO parallel candidate** (after alignment-score + Nordic LID filtering) | 2,863,780 bilingual pairs (40.1M FO / 37.7M EN tokens reported on OPUS) | Mixed / web-mined (see OPUS per-corpus terms) | Largest available EN–FO bitext lead; bilingual pairs not yet audited locally — worth evaluating with alignment-threshold + Faroese/Icelandic LID filtering. |
| **[OPUS `fo–en`: WikiMatrix v1](https://opus.nlpl.eu/WikiMatrix/fo&en/v1/WikiMatrix)** | Mined Wikipedia bitext | **EN↔FO parallel candidate** (after margin filtering & FoQA decontam) | 32,318 bilingual pairs (496K FO / 397K EN tokens) | CC BY-SA (Wikipedia) | Bilingual pairs not yet audited locally; check overlap with Wikipedia / FoQA benchmarks. |
| **[OPUS `fo–en`: XLEnt v1.2](https://opus.nlpl.eu/XLEnt/fo&en/v1.2/XLEnt)** | Bilingual entity / phrase alignments | **Lexical / named-entity auxiliary** | 35,012 pairs (76K FO / 82K EN tokens) | CC BY-SA | Short entity/phrase entries rather than full sentences. |
| **[OPUS `fo–en`: localization & small human sets](https://opus.nlpl.eu/)** (`translatewiki`, `GNOME`, `wikimedia`, `Tatoeba`, `QED`) | Human UI strings & small sentence collections | **Clean small parallel / terminology auxiliary** | `translatewiki`: 6,484; `GNOME`: 1,005; `wikimedia`: 620; `Tatoeba`: 299; `QED`: 52 pairs | Per-corpus open licenses (check OPUS listings) | Human-translated, mostly short UI strings or small sentence banks; protect Tatoeba overlap with Sprotin / NordicDSL. |
| **[CCAligned (`en–fo`)](https://www.statmt.org/cc-aligned/)** | Mined web document alignments | **Parallel / web candidate** (pending alignment & LID check) | 2,595 EN/FO document pairs | Web-mined (original source rights apply) | Document-level alignments downloaded for inspection; not yet scored for alignment or Faroese/Icelandic LID quality. |

---

## 3. Instruction, LID & Protected Validation Resources

See [`docs/sft-notes.md`](sft-notes.md) for the full SFT instruction dataset catalog (including `Setur/fo-instruct`, `dfm12-dyna-instruct-fo`, `faroese-flan-*`, `muri-it-wikipedia`, and `dfm12-multilingual-synthetic-fo`).

| Source | Data Type | Recommended Purpose | Size | License | Notes |
|---|---|---|---|---|---|
| **[NordicDSL / Nordic LangID](https://huggingface.co/datasets/strombergnlp/nordic_langid)** | Labeled Nordic text (FO, IS, DA, SV, NB, NN) | **LID evaluation / classifier calibration** (hold out test split) | 10K / 50K variants per language | CC BY-SA 3.0 | Wikipedia/Tatoeba sourcing is cleaner than web crawls; keep test split held out. |
| **[Villugrunnur](https://huggingface.co/datasets/Setur/villugrunnur)** | Human-corrected student essays | **Private partner-side validation only** (not acquired) | 137 essays (~8,775 sentence pairs) | Restricted (signed agreement required) | Keep separate from public training pipelines. |

---

## 4. Decontamination & Practical Preparation Checklist

1. **Decontaminate by source family, not just exact sentences:**
   - **Wikipedia (`fo.wikipedia`)** overlaps `FoQA` and `WikiANN`.
   - **Sosialurin** overlaps `FoNE`.
   - **FLORES-200 / SIB-200 / BOUQuET / MultiBLiMP / Global PIQA / GSM-Symbolic / FineWeb2 `test`** must be protected alongside related passages and translated variants.
   - **Never train on the unfiltered combined `faroese-dyna-instruct` release** — its constituents directly include FLORES-200 (`dev` and `devtest`), SIB-200, FoNE, NTREX, FoBLiMP, Multi-Zebra, and FarPaHC. Select explicit constituents instead.
2. **Avoid overly aggressive whole-document phrase filters on small corpora:** Prefer targeted decontamination against actual evaluation items and source families rather than broad n-gram cluster removals.
3. **Preserve document/meeting grouping across train/val splits:** Keep multi-segment sources (e.g., FPSC parliamentary meetings, multi-task FLAN derivatives of the same document) together.
4. **Separate ASR, OCR, and historical orthography** from clean modern written prose when setting curriculum weights.
5. **Never filter Faroese vs. Icelandic using orthographic cues alone** (e.g., `ð`/`þ`), since short passages, quotations, and proper names are easily misclassified.
