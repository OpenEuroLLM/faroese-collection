#!/usr/bin/env python3
"""Summarize one or more sft-suite-v0 EuroEval run directories with format diagnostics.

Usage:
  python scripts/summarize_sft_v0.py /path/to/runs/sft-v0-run1 [/path/to/runs/sft-v0-run2 ...]
  python scripts/summarize_sft_v0.py --json /path/to/runs/sft-v0-*
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PREAMBLE_RE = re.compile(
    r"^\s*(sure|certainly|here is|here's|of course|svar:|ja,|gjarna)\b", re.IGNORECASE
)


def strip_fences(text: str) -> str:
    s = str(text).strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", s, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else s


def is_json(text: str, allow_fences: bool = False) -> bool:
    try:
        json.loads(strip_fences(text) if allow_fences else str(text).strip())
        return True
    except Exception:
        return False


def parse_outputs_diagnostics(run_dir: Path, task: str) -> dict:
    matches = sorted(run_dir.glob(f"*-{task}-model-outputs.json"))
    if not matches:
        return {}
    raw = json.loads(matches[0].read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        seqs = [
            str(v.get("sequence", v)) if isinstance(v, dict) else str(v)
            for v in raw.values()
        ]
    elif isinstance(raw, list):
        seqs = [
            str(x.get("raw_prediction", x.get("prediction", x.get("sequence", ""))))
            if isinstance(x, dict)
            else str(x)
            for x in raw
        ]
    else:
        return {}
    n = len(seqs)
    if not n:
        return {}
    return {
        "n": n,
        "raw_json_pct": round(sum(is_json(s, False) for s in seqs) / n * 100, 1),
        "fence_json_pct": round(sum(is_json(s, True) for s in seqs) / n * 100, 1),
        "empty_pct": round(sum(not s.strip() for s in seqs) / n * 100, 1),
        "preamble_pct": round(sum(bool(PREAMBLE_RE.match(s)) for s in seqs) / n * 100, 1),
        "avg_words": round(sum(len(s.split()) for s in seqs) / n, 1),
        "fo_diacritics_pct": round(
            sum(any(c in s.lower() for c in "ðøáíóúý") for s in seqs) / n * 100, 1
        ),
    }


def summarize_run(run_dir: Path) -> dict:
    res_file = run_dir / "euroeval_benchmark_results.jsonl"
    scores: dict[str, dict[str, float]] = {}
    if res_file.exists():
        for line in res_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            ev_id = str(d.get("evaluation_id", ""))
            task = ev_id.split("/")[0] if "/" in ev_id else ev_id
            scores[task] = {
                x["evaluation_name"]: round(float(x["score_details"]["score"]), 2)
                for x in d.get("evaluation_results", [])
                if "speed" not in str(x.get("evaluation_name", "")).lower()
            }

    diagnostics = {
        t: parse_outputs_diagnostics(run_dir, t)
        for t in ("multi-bfcl-fo", "ragtruth-fo", "foqa", "fone")
    }
    return {
        "run": run_dir.name,
        "completed": (run_dir / "completed-at.txt").exists(),
        "scores": scores,
        "diagnostics": {k: v for k, v in diagnostics.items() if v},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="EuroEval run directories")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    args = parser.parse_args()

    rows = [summarize_run(p) for p in args.run_dirs]
    if args.json:
        print(json.dumps(rows, indent=2))
        return

    print(
        "| Run | IFEval (P-S / I-S / P-L) ↑ | BFCL AST ↑ | FoQA (F1 / EM) ↑ | RAGTruth ↓ (avgW / empty%) | FoNE F1 ↑ (JSON%) |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        sc = r["scores"]
        dg = r["diagnostics"]
        ife = sc.get("multi-ifeval-fo", {})
        bfcl = sc.get("multi-bfcl-fo", {})
        foqa = sc.get("foqa", {})
        rag = sc.get("ragtruth-fo", {})
        fone = sc.get("fone", {})

        ife_s = (
            f"{ife.get('test_prompt_strict_accuracy', '-')}"
            f" / {ife.get('test_instruction_accuracy', '-')}"
            f" / {ife.get('test_prompt_loose_accuracy', '-')}"
            if ife
            else "—"
        )
        bfcl_s = f"{bfcl['test_tool_calling_accuracy']}%" if "test_tool_calling_accuracy" in bfcl else "—"
        foqa_s = f"{foqa.get('test_f1', '-')} / {foqa.get('test_em', '-')}" if foqa else "—"
        rag_d = dg.get("ragtruth-fo", {})
        rag_s = (
            f"{rag['test_hallucination_rate']}% ({rag_d.get('avg_words', '-')}w / {rag_d.get('empty_pct', '-')}%)"
            if "test_hallucination_rate" in rag
            else "—"
        )
        fone_d = dg.get("fone", {})
        fone_s = (
            f"{fone['test_micro_f1_no_misc']}% ({fone_d.get('raw_json_pct', '-')}%)"
            if "test_micro_f1_no_misc" in fone
            else "—"
        )
        print(f"| `{r['run']}` | {ife_s} | {bfcl_s} | {foqa_s} | {rag_s} | {fone_s} |")


if __name__ == "__main__":
    main()
