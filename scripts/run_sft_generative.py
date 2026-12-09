#!/usr/bin/env python3
"""Unified chat-mode generative Faroese evaluation for post-trained (SFT) models.

Runs up to 3 generative Faroese benchmarks in a single vLLM model load:
  1. bouquet  — Chat 0-shot BOUQuET EN->FO dev (504 sentences + 120 paragraphs)
  2. flores   — Chat 0-shot FLORES-200 EN->FO devtest (1,012 sentences)
  3. gsm      — Chat 0-shot GSM-Symbolic Faroese (100 original + 2,000 synthetic)

Logs chrF / chrF++ / BLEU / exact-match scores alongside chatty-preamble rates
and saves per-item generations as JSONL for GlotLID language-compliance checks.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

BOUQUET_REPO = "facebook/bouquet"
BOUQUET_REV = "d94056ead369e36842c65bc44b14bd06f1e95e98"
FLORES_REPO = "facebook/flores"
FLORES_REV = "71abf77d8b7beb5cfef59898d6b24d92ab7654fc"
GSM_REPO = "danish-foundation-models/multilingual-gsm-symbolic"

PREAMBLE_RE = re.compile(
    r"^\s*(sure|certainly|here is|here's|of course|translation:|faroese:|umseting:|her er|ja,|gjarna)\b",
    re.IGNORECASE,
)
THINK_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)
GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought\n(.*?)<channel\|>(.*)", re.DOTALL)

TRANSLATE_PROMPT = (
    "Translate the following English text into natural Faroese. "
    "Output only the Faroese translation, with no extra explanation or commentary.\n\n"
    "{src}"
)

GSM_PROMPT = (
    "Loys fylgjandi støddfrøðispurning stig fyri stig á føroyskum. "
    "Enda svarið á eini nýggjari reglu við: Svarið er <tal>.\n\n"
    "Spurningur: {question}"
)

STRICT_ANS_RE = re.compile(
    r"(?:Svarið\s+er|Answer\s+is|Final\s+answer\s*[:=]?)\s*[:=]?\s*\$?(-?[\d.,]+)",
    re.IGNORECASE,
)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
LAST_NUM_RE = re.compile(r"-?\d[\d.,]*")


SPECIAL_END_RE = re.compile(
    r"(?:<\|im_end\|>|<\|endoftext\|>|<turn\|>|<eos>|</s>)+$"
)


def strip_reasoning(text: str, expect_thinking: bool = False) -> tuple[str, bool]:
    """Return (clean_answer, think_closed).

    When ``expect_thinking=True`` and ``skip_special_tokens=False`` is used,
    splits strictly on ``</think>`` (Qwen3.5) or ``<channel|>`` (Gemma 4) and
    strips trailing turn/EOS tokens from the post-thinking answer. If the model
    exhausted ``max_tokens`` inside thinking without closing the tag, returns
    ``("", False)`` rather than leaking the reasoning trace into the scorer.
    """
    if "</think>" in text:
        ans = text.split("</think>", 1)[1].strip()
        ans = SPECIAL_END_RE.sub("", ans).strip()
        return ans, True
    if "<channel|>" in text:
        ans = text.split("<channel|>", 1)[1].strip()
        ans = SPECIAL_END_RE.sub("", ans).strip()
        return ans, True
    cleaned = SPECIAL_END_RE.sub("", text.strip()).strip()
    if expect_thinking:
        return "", False
    return cleaned, True


def normalize_number(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().rstrip(".")
    s = s.replace("$", "").replace("%", "").replace(" ", "").replace("\u00a0", "")
    # European thousands separator e.g. 72.900 -> 72900 (only when 3 digits follow dot)
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    # English thousands separator e.g. 72,900 -> 72900
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    # Single European decimal comma e.g. 12,5 -> 12.5
    if "," in s and "." not in s and len(s.split(",")) == 2:
        s = s.replace(",", ".")
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return s


def extract_gsm_answers(text: str) -> tuple[str | None, str | None]:
    strict = None
    m_all = list(STRICT_ANS_RE.finditer(text))
    if m_all:
        strict = normalize_number(m_all[-1].group(1))
    else:
        b_all = list(BOXED_RE.finditer(text))
        if b_all:
            strict = normalize_number(b_all[-1].group(1))

    nums = LAST_NUM_RE.findall(text)
    flex = normalize_number(nums[-1]) if nums else None
    return strict, flex


def render_chat_prompts(tokenizer, user_prompts: list[str], enable_thinking: bool) -> list[str]:
    rendered = []
    for u in user_prompts:
        msgs = [{"role": "user", "content": u}]
        try:
            p = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            p = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        rendered.append(p)
    return rendered


def load_bouquet_subset(level: str, bouquet_dir: Path | None) -> list[dict]:
    data_file = f"benchmark_data/{level}/dev/eng_Latn-fao_Latn.parquet"
    if bouquet_dir is not None:
        import pyarrow.parquet as pq

        return pq.read_table(bouquet_dir / data_file).to_pylist()
    from datasets import load_dataset

    ds = load_dataset(
        "parquet",
        data_files=f"hf://datasets/{BOUQUET_REPO}@{BOUQUET_REV}/{data_file}",
        split="train",
    )
    return list(ds)


def load_flores_en_fo(flores_parquet: Path | None = None) -> list[tuple[str, str]]:
    if flores_parquet is not None:
        import pyarrow.parquet as pq

        rows = pq.read_table(flores_parquet).to_pylist()
        return [(r["sentence_eng_Latn"].strip(), r["sentence_fao_Latn"].strip()) for r in rows]
    from datasets import load_dataset

    ds = load_dataset(
        FLORES_REPO,
        "eng_Latn-fao_Latn",
        split="devtest",
        revision=FLORES_REV,
    )
    return [(r["sentence_eng_Latn"].strip(), r["sentence_fao_Latn"].strip()) for r in ds]


def load_gsm_split(split: str, gsm_dir: Path | None = None) -> list[tuple[str, str]]:
    if gsm_dir is not None:
        import pyarrow.parquet as pq

        pq_path = gsm_dir / f"{split}-00000-of-00001.parquet"
        ds = pq.read_table(pq_path).to_pylist()
    else:
        from datasets import load_dataset

        ds = load_dataset(GSM_REPO, "fao", split=split)
    rows = []
    for r in ds:
        q = str(r["question"]).strip()
        ans = str(r["answer"]).strip()
        if "####" in ans:
            gold = normalize_number(ans.split("####")[-1].strip())
        else:
            gold = normalize_number(ans)
        rows.append((q, gold or ans))
    return rows


def score_translation(preds: list[str], refs: list[str]) -> dict:
    from sacrebleu.metrics import BLEU, CHRF

    chrf = CHRF(word_order=0, beta=2)
    chrfpp = CHRF(word_order=2, beta=2)
    bleu = BLEU()
    n = len(preds)
    preamble = sum(bool(PREAMBLE_RE.match(p)) for p in preds) / max(n, 1) * 100
    empty = sum(not p.strip() for p in preds) / max(n, 1) * 100
    return {
        "n": n,
        "corpus_chrf": round(chrf.corpus_score(preds, [refs]).score, 2),
        "corpus_chrfpp": round(chrfpp.corpus_score(preds, [refs]).score, 2),
        "sentence_mean_chrfpp": round(
            statistics.fmean(
                chrfpp.sentence_score(p, [r]).score for p, r in zip(preds, refs, strict=True)
            ),
            2,
        ),
        "bleu": round(bleu.corpus_score(preds, [refs]).score, 2),
        "preamble_pct": round(preamble, 2),
        "empty_pct": round(empty, 2),
        "avg_words": round(sum(len(p.split()) for p in preds) / max(n, 1), 1),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tasks", default="bouquet:flores:gsm", help="Colon- or comma-separated subset of bouquet,flores,gsm")
    p.add_argument("--gsm-splits", default="test_original:test_synthetic")
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--language-model-only", action="store_true")
    p.add_argument("--bouquet-dir", type=Path, default=None)
    p.add_argument("--flores-parquet", type=Path, default=None)
    p.add_argument("--gsm-dir", type=Path, default=None)
    p.add_argument("--score-only", action="store_true", help="Rescore saved translation JSONLs with sacrebleu on CPU")
    args = p.parse_args()

    if args.score_only:
        out_json = args.output_dir / "generative_scores.json"
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        for key in ("bouquet_sentence_level", "bouquet_paragraph_level", "flores200_en_fo"):
            jf = args.output_dir / "generations" / f"{key}.jsonl"
            if jf.exists():
                rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
                prev = summary["tasks"].get(key, {})
                scored = score_translation([r["prediction"] for r in rows], [r["ref"] for r in rows])
                if "think_unclosed_pct" in prev:
                    scored["think_unclosed_pct"] = prev["think_unclosed_pct"]
                summary["tasks"][key] = scored
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tasks = {t.strip() for t in re.split(r"[,:\s]+", args.tasks) if t.strip()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = args.output_dir / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    llm_kwargs = {
        "model": args.model,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "seed": args.seed,
    }
    if args.language_model_only:
        llm_kwargs["language_model_only"] = True

    llm = LLM(**llm_kwargs)
    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p if args.temperature > 0 else 1.0,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
        skip_special_tokens=not args.enable_thinking,
    )

    summary: dict = {
        "protocol": "sft-gen-chat-0shot-v1",
        "model": args.model,
        "enable_thinking": args.enable_thinking,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "tasks": {},
    }

    if "bouquet" in tasks:
        for level in ("sentence_level", "paragraph_level"):
            rows = load_bouquet_subset(level, args.bouquet_dir)
            user_prompts = [TRANSLATE_PROMPT.format(src=r["src_text"].strip()) for r in rows]
            prompts = render_chat_prompts(tokenizer, user_prompts, args.enable_thinking)
            outputs = llm.generate(prompts, params)
            parsed = [strip_reasoning(o.outputs[0].text, args.enable_thinking) for o in outputs]
            preds = [p for p, _ in parsed]
            unclosed_pct = round(sum(not ok for _, ok in parsed) / max(len(parsed), 1) * 100, 2)
            refs = [r["tgt_text"].strip() for r in rows]
            key = f"bouquet_{level}"
            try:
                summary["tasks"][key] = score_translation(preds, refs)
                summary["tasks"][key]["think_unclosed_pct"] = unclosed_pct
            except ImportError:
                summary["tasks"][key] = {"n": len(preds), "think_unclosed_pct": unclosed_pct, "status": "needs_host_sacrebleu"}
            write_jsonl(
                gen_dir / f"{key}.jsonl",
                [
                    {"id": i, "prediction": pred, "ref": ref, "raw": o.outputs[0].text}
                    for i, (pred, ref, o) in enumerate(zip(preds, refs, outputs, strict=True))
                ],
            )

    if "flores" in tasks:
        pairs = load_flores_en_fo(args.flores_parquet)
        user_prompts = [TRANSLATE_PROMPT.format(src=src) for src, _ in pairs]
        prompts = render_chat_prompts(tokenizer, user_prompts, args.enable_thinking)
        outputs = llm.generate(prompts, params)
        parsed = [strip_reasoning(o.outputs[0].text, args.enable_thinking) for o in outputs]
        preds = [p for p, _ in parsed]
        unclosed_pct = round(sum(not ok for _, ok in parsed) / max(len(parsed), 1) * 100, 2)
        refs = [ref for _, ref in pairs]
        try:
            summary["tasks"]["flores200_en_fo"] = score_translation(preds, refs)
            summary["tasks"]["flores200_en_fo"]["think_unclosed_pct"] = unclosed_pct
        except ImportError:
            summary["tasks"]["flores200_en_fo"] = {"n": len(preds), "think_unclosed_pct": unclosed_pct, "status": "needs_host_sacrebleu"}
        write_jsonl(
            gen_dir / "flores200_en_fo.jsonl",
            [
                {"id": i, "prediction": pred, "ref": ref, "raw": o.outputs[0].text}
                for i, (pred, ref, o) in enumerate(zip(preds, refs, outputs, strict=True))
            ],
        )

    if "gsm" in tasks:
        for split in [s.strip() for s in re.split(r"[,:\s]+", args.gsm_splits) if s.strip()]:
            rows = load_gsm_split(split, args.gsm_dir)
            user_prompts = [GSM_PROMPT.format(question=q) for q, _ in rows]
            prompts = render_chat_prompts(tokenizer, user_prompts, args.enable_thinking)
            outputs = llm.generate(prompts, params)
            parsed = [strip_reasoning(o.outputs[0].text, args.enable_thinking) for o in outputs]
            preds = [p for p, _ in parsed]
            unclosed_pct = round(sum(not ok for _, ok in parsed) / max(len(parsed), 1) * 100, 2)
            strict_ok = 0
            flex_ok = 0
            strict_parsed = 0
            gen_rows = []
            for i, (pred, (_, gold), o) in enumerate(zip(preds, rows, outputs, strict=True)):
                st, fl = extract_gsm_answers(pred)
                if st is not None:
                    strict_parsed += 1
                is_st = st == gold
                is_fl = fl == gold
                strict_ok += int(is_st)
                flex_ok += int(is_fl)
                gen_rows.append(
                    {
                        "id": i,
                        "prediction": pred,
                        "gold": gold,
                        "strict_extract": st,
                        "flex_extract": fl,
                        "strict_correct": is_st,
                        "flex_correct": is_fl,
                        "generated_tokens": len(o.outputs[0].token_ids),
                    }
                )
            n = len(rows)
            key = f"gsm_symbolic_{split}"
            summary["tasks"][key] = {
                "n": n,
                "strict_em": round(strict_ok / max(n, 1) * 100, 2),
                "flexible_em": round(flex_ok / max(n, 1) * 100, 2),
                "strict_parse_rate": round(strict_parsed / max(n, 1) * 100, 2),
                "think_unclosed_pct": unclosed_pct,
                "avg_words": round(sum(len(p.split()) for p in preds) / max(n, 1), 1),
            }
            write_jsonl(gen_dir / f"{key}.jsonl", gen_rows)

    out_json = args.output_dir / "generative_scores.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
