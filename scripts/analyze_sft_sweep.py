#!/usr/bin/env python3
"""Error-analysis and thinking-budget cutoff diagnostics for Step 1 SFT sweep.

Reads saved generation JSONL records with fields:
  - response (str): full model output (optionally containing <think>...</think>)
  - generated_tokens (int, optional): token count of the full generation
  - correct (bool, optional): whether the item was scored correct
  - max_tokens (int, optional): generation cap used for the run

Outputs a JSON summary with:
  - JSON validity rate (for structured tasks like FoNE / Zebra)
  - Chatty preamble rate (e.g., "Sure, here is..." before translations/answers)
  - Empty / refusal rates & mean response length (for RAGTruth)
  - <think> tag well-formedness & post-</think> empty rate
  - Cumulative accuracy vs. token budget cutoffs (e.g., 2K, 4K, 8K, 16K, 24K, 32K)
    to identify where new correct answers stop appearing.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PREAMBLE_RE = re.compile(
    r"^\s*(sure|certainly|here is|here's|of course|translation:|umseting:|svar:|ja,|gjarna)\b",
    re.IGNORECASE,
)
REFUSAL_RE = re.compile(
    r"\b(i cannot|i can't|as an ai|i'm sorry|eg kann ikki|eg dugi ikki|tíverri)\b",
    re.IGNORECASE,
)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)

DEFAULT_CUTOFFS = [2048, 4096, 8192, 16384, 24576, 32768]


def split_think(text: str) -> tuple[str | None, str, bool]:
    """Return (think_text, answer_text, well_formed)."""
    if "<think>" not in text and "</think>" not in text:
        return None, text, True
    m = THINK_BLOCK_RE.match(text.lstrip())
    if m:
        return m.group(1), m.group(2).strip(), True
    return text, "", False


def is_valid_json_payload(text: str) -> bool:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            s = "\n".join(lines[1:-1]).strip()
    try:
        json.loads(s)
        return True
    except json.JSONDecodeError:
        return False


def analyze_records(records: list[dict], cutoffs: list[int]) -> dict:
    n = len(records)
    if n == 0:
        return {"count": 0}

    json_valid = 0
    preamble_hits = 0
    empty_answers = 0
    refusal_hits = 0
    cap_hits = 0
    think_present = 0
    think_wellformed = 0
    post_think_empty = 0
    answer_words: list[int] = []
    gen_tokens_list: list[int] = []

    has_correct = any("correct" in r for r in records)
    has_tokens = any("generated_tokens" in r for r in records)

    for r in records:
        resp = str(r.get("response", ""))
        think_txt, ans_txt, wf = split_think(resp)
        if think_txt is not None:
            think_present += 1
            if wf:
                think_wellformed += 1
                if not ans_txt.strip():
                    post_think_empty += 1

        target = ans_txt if think_txt is not None else resp
        if not target.strip():
            empty_answers += 1
        if REFUSAL_RE.search(target):
            refusal_hits += 1
        if PREAMBLE_RE.search(target):
            preamble_hits += 1
        if is_valid_json_payload(target):
            json_valid += 1

        answer_words.append(len(target.split()))
        if "generated_tokens" in r and r["generated_tokens"] is not None:
            gt = int(r["generated_tokens"])
            gen_tokens_list.append(gt)
            if "max_tokens" in r and r["max_tokens"] and gt >= int(r["max_tokens"]):
                cap_hits += 1

    summary: dict = {
        "count": n,
        "json_parse_valid_rate": round(json_valid / n, 4),
        "chatty_preamble_rate": round(preamble_hits / n, 4),
        "empty_answer_rate": round(empty_answers / n, 4),
        "refusal_rate": round(refusal_hits / n, 4),
        "mean_answer_words": round(sum(answer_words) / n, 2),
        "think_present_rate": round(think_present / n, 4),
        "think_wellformed_rate": (
            round(think_wellformed / think_present, 4) if think_present else None
        ),
        "post_think_empty_rate": (
            round(post_think_empty / think_present, 4) if think_present else None
        ),
    }

    if has_tokens and gen_tokens_list:
        summary["mean_generated_tokens"] = round(
            sum(gen_tokens_list) / len(gen_tokens_list), 1
        )
        summary["cap_hit_rate"] = round(cap_hits / n, 4)

    if has_correct and has_tokens:
        total_correct = sum(1 for r in records if r.get("correct"))
        cutoff_curve = []
        for c in cutoffs:
            within_correct = sum(
                1
                for r in records
                if r.get("correct") and int(r.get("generated_tokens", 0)) <= c
            )
            beyond_correct = total_correct - within_correct
            cutoff_curve.append(
                {
                    "max_tokens": c,
                    "accuracy_at_cutoff": round(within_correct / n, 4),
                    "additional_correct_beyond_cutoff": beyond_correct,
                    "additional_correct_pct_of_total": round(beyond_correct / n, 4),
                }
            )
        summary["overall_accuracy"] = round(total_correct / n, 4)
        summary["thinking_budget_curve"] = cutoff_curve

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Generations JSONL")
    parser.add_argument("--output", type=Path, help="Optional output JSON path")
    parser.add_argument(
        "--cutoffs",
        type=int,
        nargs="+",
        default=DEFAULT_CUTOFFS,
        help="Token budget cutoffs for cumulative accuracy curve",
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = analyze_records(records, args.cutoffs)
    formatted = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formatted + "\n", encoding="utf-8")
    else:
        print(formatted)


if __name__ == "__main__":
    main()
