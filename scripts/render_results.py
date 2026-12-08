"""Generate the standardized single-metric overview chart (and optional Markdown tables)
from configs/base-cpt-suite-v3.json and results/base-cpt-scores-*.json.

Enforces ONE canonical primary metric per benchmark (no multi-metric cell clutter);
all secondary diagnostics remain preserved in the machine-readable JSON files.

Usage:
  python scripts/render_results.py \
    --suite configs/base-cpt-suite-v3.json \
    --results results/base-cpt-scores-v3-20261208.json \
    --figure figures/faroese-cpt-overview.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

COL_HEADERS = {
    "top8_average": ("8-Task\nAvg", "mean ↑"),
    "fosent": ("FoSent", "MCC ↑"),
    "foqa": ("FoQA", "F1 ↑"),
    "faroese-semantic-relations": ("SemRel", "MCC ↑"),
    "faroese-metaphorical-explanations": ("Metaphor", "MCC ↑"),
    "multiblimp_fao": ("Multi-\nBLiMP", "acc ↑"),
    "global_piqa_parallel_cloze_fao_latn": ("PIQA\npar", "byte acc ↑"),
    "global_piqa_nonparallel_cloze_fao_latn": ("PIQA\nnonpar", "byte acc ↑"),
    "sib200_fao_Latn_7shot_mcf": ("SIB-200\nv2 MCF", "5p acc ↑"),
    "reference_flores200_eng_Latn_fao_Latn": ("FLORES\nEN→FO", "chrF ↑"),
    "reference_flores200_fao_Latn_eng_Latn": ("FLORES\nFO→EN", "chrF ↑"),
    "bouquet-sentence": ("BOUQuET\nsent", "chrF++ ↑"),
    "bouquet-paragraph": ("BOUQuET\npara", "chrF++ ↑"),
    "gsm_symbolic_fao_orig_cot": ("GSM v2\norig", "EM ↑"),
    "gsm_symbolic_fao_synth_cot": ("GSM v2\nsynth", "EM ↑"),
    "lm-bpb": ("FLORES\nBPB", "BPB ↓"),
    "holdout-hplt4-bpb": ("HPLT4\nBPB", "BPB ↓"),
}

STATUS_TEXT = {
    "context": "CTX",
    "missing": "—",
    "pending": "…",
    "na": "—",
    "withheld": "—",
}


def row_group(label: str) -> int:
    if label.startswith("Prelude"):
        return 0
    if any(k in label for k in ("translation", "NLLB", "Tower-Plus")):
        return 2
    return 1


def format_cell(col: str, row: dict) -> tuple[str, float | None, bool]:
    if col == "top8_average":
        val = row.get("top8_average")
        if val is None:
            return "—", None, False
        return f"{val:.1f}", float(val), False
    entry = row["scores"].get(col, {})
    status = entry.get("status", "missing")
    if status != "complete":
        return STATUS_TEXT.get(status, "—"), None, bool(entry.get("lower_is_better", False))
    val = float(entry["value"])
    lib = bool(entry.get("lower_is_better", False))
    if col in ("lm-bpb", "holdout-hplt4-bpb"):
        return f"{val:.3f}", val, lib
    return f"{val:.1f}", val, lib


def render_chart(suite: dict, results: dict, out_path: Path) -> None:
    cols = ["top8_average"] + [t["task"] for t in suite["tasks"]]
    rows = results["rows"]

    # Insert subtle visual spacer rows between groups (Prelude CPT / Open Baselines / Specialists)
    display_items: list[tuple[str, dict | None]] = []
    prev_grp = None
    group_titles = {
        0: "Prelude 9B Base & HPLT4 CPT Sweep",
        1: "Open Base & Reference Models",
        2: "Translation Specialists (Zero-Shot Native)",
    }
    for r in rows:
        g = row_group(r["label"])
        if g != prev_grp:
            display_items.append(("header", {"title": group_titles[g]}))
            prev_grp = g
        display_items.append(("row", r))

    n_rows = len(display_items)
    n_cols = len(cols)

    # Compute per-column min/max across valid numeric entries for clean column-wise shading
    col_bounds: dict[str, tuple[float, float, bool]] = {}
    for col in cols:
        vals = []
        lib = col in ("lm-bpb", "holdout-hplt4-bpb")
        for r in rows:
            _, v, _ = format_cell(col, r)
            if v is not None:
                vals.append(v)
        if vals:
            lo, hi = min(vals), max(vals)
            if hi == lo:
                hi = lo + 1.0
            col_bounds[col] = (lo, hi, lib)

    # Color map: soft sage/teal gradient with readable dark ink throughout
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "faroese_score",
        ["#f6e8e5", "#f7f3ea", "#e3efe8", "#b9decb", "#86c7a7"],
    )
    avg_cmap = mcolors.LinearSegmentedColormap.from_list(
        "faroese_avg",
        ["#f3e6e4", "#f5f1e8", "#dceaf5", "#b0d2ec", "#7eb4de"],
    )

    label_w = 5.0
    col_w = 0.88
    gap_w = 0.28  # visual divider between 8-task block and translation/math/BPB block
    fig_w = label_w + n_cols * col_w + 2 * gap_w + 0.6
    row_h = 0.36
    header_h = 1.45
    footer_h = 0.68
    fig_h = header_h + n_rows * row_h + footer_h + 0.35

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")

    # Compute x positions for columns with clean section gaps:
    # [0]=8-task Avg | gap | [1..8]=8-task breakdown | gap | [9..16]=Trans/GSM/BPB
    col_x = []
    x = label_w
    for j in range(n_cols):
        if j in (1, 9):
            x += gap_w
        col_x.append(x)
        x += col_w
    total_w = x + 0.15

    ax.set_xlim(0, total_w)
    ax.set_ylim(-footer_h, n_rows * row_h + header_h)

    # Title & subtitle
    top_y = n_rows * row_h + header_h
    ax.text(
        0.08,
        top_y - 0.10,
        "Faroese Base & CPT Evaluation Overview — Standardized Single-Metric View",
        fontsize=14,
        fontweight="bold",
        color="#14202b",
        va="top",
        ha="left",
    )
    ax.text(
        0.08,
        top_y - 0.42,
        f"Suite: {suite['suite_id']}  ·  One canonical primary metric per benchmark (secondary metrics preserved in JSON)  ·  Snapshot: 2026-12-08",
        fontsize=9.0,
        color="#4d5d6c",
        va="top",
        ha="left",
    )

    # Section banners above columns
    sec_y = n_rows * row_h + 0.68
    ax.text(
        col_x[0] + col_w / 2,
        sec_y,
        "Summary",
        fontsize=8.3,
        fontweight="bold",
        color="#1f4e79",
        ha="center",
        va="bottom",
    )
    ax.text(
        (col_x[1] + col_x[8] + col_w) / 2,
        sec_y,
        "Language Understanding & Classification (8-Task Average)",
        fontsize=8.6,
        fontweight="bold",
        color="#234f3d",
        ha="center",
        va="bottom",
    )
    ax.text(
        (col_x[9] + col_x[-1] + col_w) / 2,
        sec_y,
        "Translation · Math Reasoning · Language Modeling (BPB ↓)",
        fontsize=8.6,
        fontweight="bold",
        color="#234f3d",
        ha="center",
        va="bottom",
    )

    # Column headers
    hdr_y = n_rows * row_h + 0.04
    for j, col in enumerate(cols):
        name, unit = COL_HEADERS.get(col, (col, ""))
        cx = col_x[j] + col_w / 2
        ax.text(
            cx,
            hdr_y + 0.36,
            name,
            fontsize=8.1,
            fontweight="bold",
            color="#1b2631",
            ha="center",
            va="center",
            linespacing=1.12,
        )
        ax.text(
            cx,
            hdr_y + 0.06,
            unit,
            fontsize=7.0,
            color="#5c6c7c",
            ha="center",
            va="center",
        )

    # Subtle rule below headers
    ax.plot([0.08, total_w - 0.1], [n_rows * row_h - 0.01, n_rows * row_h - 0.01], color="#cfd8e3", lw=1.0)

    # Draw rows top-to-bottom
    for i, (kind, payload) in enumerate(display_items):
        y_bot = (n_rows - 1 - i) * row_h
        y_mid = y_bot + row_h / 2

        if kind == "header":
            ax.add_patch(
                plt.Rectangle(
                    (0.08, y_bot + 0.03),
                    total_w - 0.18,
                    row_h - 0.06,
                    facecolor="#eef3f7",
                    edgecolor="none",
                )
            )
            ax.text(
                0.18,
                y_mid,
                payload["title"],
                fontsize=8.3,
                fontweight="bold",
                color="#2c3e50",
                va="center",
                ha="left",
            )
            continue

        row = payload
        label = row["label"]
        is_highlight = label in (
            "Prelude base · 9B",
            "Prelude CPT · LR 1e-5 · 3 passes",
            "Prelude CPT · LR 3e-5 · 3 passes",
            "Gemma 4 · 12B",
            "DeepSeek V4.1 Flash 1017 · chat",
        )
        ax.text(
            0.18,
            y_mid,
            label,
            fontsize=8.3,
            fontweight="bold" if is_highlight else "normal",
            color="#14202b",
            va="center",
            ha="left",
        )

        for j, col in enumerate(cols):
            text, val, lib = format_cell(col, row)
            x0 = col_x[j]
            if val is None:
                bg = "#f7f8fa" if text == "—" else "#f3ece4"
                fg = "#8b98a5" if text == "—" else "#7c5a2b"
            else:
                lo, hi, _ = col_bounds[col]
                norm = (val - lo) / (hi - lo)
                if lib:
                    norm = 1.0 - norm
                norm = max(0.0, min(1.0, norm))
                bg = (avg_cmap if j == 0 else cmap)(norm)
                fg = "#111b24"

            ax.add_patch(
                plt.Rectangle(
                    (x0 + 0.025, y_bot + 0.025),
                    col_w - 0.05,
                    row_h - 0.05,
                    facecolor=bg,
                    edgecolor="#ffffff",
                    linewidth=0.6,
                )
            )
            ax.text(
                x0 + col_w / 2,
                y_mid,
                text,
                fontsize=8.1 if j == 0 else 7.9,
                fontweight="bold" if (j == 0 and val is not None) or is_highlight else "normal",
                color=fg,
                va="center",
                ha="center",
            )

    # Footer notes
    ax.text(
        0.08,
        -0.14,
        "Notes: 8-Task Avg = equal-weight mean of FoSent, FoQA, SemRel, Metaphor, MultiBLiMP, PIQA par/nonpar (UTF-8 byte-norm), and SIB-200 v2 (7-shot native Faroese MCF 5-prompt mean).",
        fontsize=7.3,
        color="#566573",
        va="top",
        ha="left",
    )
    ax.text(
        0.08,
        -0.36,
        "GSM v2 uses native-speaker-reviewed 8-shot Faroese CoT (CTX = prompt+gen exceeds 2,048 native context). BPB = FP32 UTF-8 bits/byte (cross-tokenizer comparable; DeepSeek likelihood/BPB withheld due to FP8/FP4 logprob parity).",
        fontsize=7.3,
        color="#566573",
        va="top",
        ha="left",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Rendered single-metric overview chart -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        type=Path,
        default=REPO_ROOT / "configs/base-cpt-suite-v3.json",
    )
    p.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "results/base-cpt-scores-v3-20261208.json",
    )
    p.add_argument(
        "--figure",
        type=Path,
        default=REPO_ROOT / "figures/faroese-cpt-overview.png",
    )
    args = p.parse_args()

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    results = json.loads(args.results.read_text(encoding="utf-8"))
    render_chart(suite, results, args.figure)


if __name__ == "__main__":
    main()
