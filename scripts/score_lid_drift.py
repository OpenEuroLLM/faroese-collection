#!/usr/bin/env python3
"""GlotLID language-compliance & drift diagnostic for Faroese post-training outputs.

Follows glotlid-v4-native-v1 preprocessing: replace LF/CR with ASCII space only,
preserve case and diacritics, no slicing, explicitly mark empty strings unscored.

Supports:
  - EuroEval `*-model-outputs.json` dicts (`{hash: {"sequence": ...}}`)
  - Generative JSONL files (`{"prediction": ...}` or `{"response": ...}`)

Outputs JSON summary with `fao_Latn_pct`, `eng_Latn_pct`, `dan_Latn_pct`,
`isl_Latn_pct`, `other_pct`, and `empty_pct`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_texts(path: Path, strip_think: bool = True) -> list[str]:
    if path.suffix == ".jsonl":
        texts = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            txt = str(
                row.get("prediction", row.get("response", row.get("sequence", "")))
            )
            texts.append(txt)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            texts = [
                str(v.get("sequence", v)) if isinstance(v, dict) else str(v)
                for v in raw.values()
            ]
        elif isinstance(raw, list):
            texts = [
                str(x.get("raw_prediction", x.get("prediction", x.get("sequence", ""))))
                if isinstance(x, dict)
                else str(x)
                for x in raw
            ]
        else:
            texts = []
    if strip_think:
        texts = [THINK_RE.sub("", t).strip() for t in texts]
    return texts


def score_texts_glotlid(texts: list[str], model) -> dict:
    n = len(texts)
    if n == 0:
        return {"n": 0}
    counts: Counter[str] = Counter()
    empty = 0
    for txt in texts:
        cleaned = txt.replace("\r", " ").replace("\n", " ").strip()
        if not cleaned:
            empty += 1
            continue
        labels, _ = model.predict(cleaned, k=1)
        top = labels[0].replace("__label__", "") if labels else "unknown"
        counts[top] += 1

    scored = n - empty
    denom = max(n, 1)
    fao = counts.get("fao_Latn", 0)
    eng = counts.get("eng_Latn", 0)
    dan = counts.get("dan_Latn", 0)
    isl = counts.get("isl_Latn", 0)
    other = scored - fao - eng - dan - isl
    return {
        "n": n,
        "scored": scored,
        "empty": empty,
        "empty_pct": round(empty / denom * 100, 2),
        "fao_Latn_pct": round(fao / denom * 100, 2),
        "eng_Latn_pct": round(eng / denom * 100, 2),
        "dan_Latn_pct": round(dan / denom * 100, 2),
        "isl_Latn_pct": round(isl / denom * 100, 2),
        "nordic_other_pct": round((dan + isl) / denom * 100, 2),
        "other_pct": round(max(0, other) / denom * 100, 2),
        "top_labels": dict(counts.most_common(6)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to GlotLID model.bin")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="JSON or JSONL output files")
    parser.add_argument("--output", type=Path, help="Optional output JSON path")
    parser.add_argument("--keep-think", action="store_true", help="Do not strip <think> blocks")
    args = parser.parse_args()

    import fasttext

    fasttext.FastText.eprint = lambda *a, **kw: None
    lid = fasttext.load_model(str(args.model))

    results = {}
    for inp in args.inputs:
        texts = extract_texts(inp, strip_think=not args.keep_think)
        results[inp.name] = score_texts_glotlid(texts, lid)

    payload = json.dumps(results, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
