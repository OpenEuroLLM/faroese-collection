#!/usr/bin/env python3
"""Render standardized Faroese post-training (sft-suite-v0) baseline figures.

Generates two publication-ready figures matching scripts/render_results.py styling:
  1. figures/faroese-sft-overview.png
     Heatmap overview across all 7 post-training tasks + 3-task v0 core average
     (MultiIFEval Prompt-Strict, MultiBFCL Fixed AST, FoQA F1).
  2. figures/faroese-sft-thinking-vs-nonthinking.png
     Paired comparison of Non-Thinking Greedy vs. 32K Thinking mode on
     Qwen3.5-9B and Gemma 4 12B IT across all 7 Faroese chat benchmarks.

Usage:
  python scripts/render_sft_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "results" / "sft-v0-baselines-20261208.json"
FIG_OVERVIEW = REPO_ROOT / "figures" / "faroese-sft-overview.png"
FIG_THINKING = REPO_ROOT / "figures" / "faroese-sft-thinking-vs-nonthinking.png"

COLS = [
    ("core3_avg", "Core v0\nAvg", "3-task ↑", False),
    ("multi-ifeval-fo", "MultiIFEval\nPrompt-S", "strict % ↑", False),
    ("multi-ifeval-inst", "MultiIFEval\nInst-S", "strict % ↑", False),
    ("multi-bfcl-fo", "MultiBFCL\nFixed AST", "acc % ↑", False),
    ("foqa", "FoQA\nChat", "F1 % ↑", False),
    ("ragtruth-fo", "RAGTruth\nGrounding", "halluc % ↓", True),
    ("fone", "FoNE\nChat JSON", "F1 % ↑", False),
    ("zebra-puzzles-easy-fo", "Zebra\nEasy", "puzzle % ↑", False),
    ("zebra-puzzles-hard-fo", "Zebra\nHard", "puzzle % ↑", False),
]

GROUP_TITLES = {
    "thinking": "Dual-Mode Instruct Baselines — 32K Thinking Mode (Recommended Sampling + Reasoning Parser)",
    "non_thinking": "Open Instruct Baselines — Non-Thinking Mode (Greedy temp=0)",
    "exploratory": "Exploratory Faroese-Adapted Instruct Reference (Provenance Undisclosed)",
    "prelude_sft_mix": "Prelude 9B CPT → SFT — Uniform Silo-SFT EN + 2× fo-standard-v1 Mix (LR 1e-5, Non-Thinking Greedy)",
    "prelude_sft_mono": "Prelude 9B CPT → SFT — Monolingual Faroese Grid Highlights (Non-Thinking Greedy; 17/17 Complete)",
}


def get_val(row: dict, col_key: str) -> float | None:
    sc = row["scores"]
    if col_key == "core3_avg":
        keys = ("multi-ifeval-fo", "multi-bfcl-fo", "foqa")
        if all(sc.get(k, {}).get("status") == "complete" for k in keys):
            return round(sum(float(sc[k]["value"]) for k in keys) / len(keys), 1)
        return None
    if col_key == "multi-ifeval-inst":
        sec = sc.get("multi-ifeval-fo", {}).get("secondary", {})
        return float(sec["instruction_strict"]) if "instruction_strict" in sec else None
    entry = sc.get(col_key, {})
    if entry.get("status") == "complete":
        return float(entry["value"])
    return None


def render_overview(data: dict, out_path: Path) -> None:
    rows = data["rows"]
    display_items: list[tuple[str, dict]] = []
    prev_grp = None
    for r in rows:
        g = r.get("group", "non_thinking")
        if g != prev_grp:
            display_items.append(("header", {"title": GROUP_TITLES.get(g, g)}))
            prev_grp = g
        display_items.append(("row", r))

    n_rows = len(display_items)
    n_cols = len(COLS)

    col_bounds: dict[str, tuple[float, float, bool]] = {}
    for key, _, _, lib in COLS:
        vals = [v for r in rows if (v := get_val(r, key)) is not None]
        lo, hi = min(vals), max(vals)
        if hi == lo:
            hi = lo + 1.0
        col_bounds[key] = (lo, hi, lib)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "faroese_score",
        ["#f6e8e5", "#f7f3ea", "#e3efe8", "#b9decb", "#86c7a7"],
    )
    avg_cmap = mcolors.LinearSegmentedColormap.from_list(
        "faroese_avg",
        ["#f3e6e4", "#f5f1e8", "#dceaf5", "#b0d2ec", "#7eb4de"],
    )

    label_w = 4.5
    col_w = 1.05
    gap_w = 0.28
    fig_w = label_w + n_cols * col_w + 2 * gap_w + 0.5
    row_h = 0.44
    header_h = 1.55
    footer_h = 0.85
    fig_h = header_h + n_rows * row_h + footer_h + 0.35

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")

    col_x = []
    x = label_w
    for j in range(n_cols):
        if j in (1, 7):
            x += gap_w
        col_x.append(x)
        x += col_w
    total_w = x + 0.15

    ax.set_xlim(0, total_w)
    ax.set_ylim(-footer_h, n_rows * row_h + header_h)

    top_y = n_rows * row_h + header_h
    ax.text(
        0.08,
        top_y - 0.10,
        "Faroese Post-Training (SFT) Evaluation Results — sft-suite-v0",
        fontsize=14,
        fontweight="bold",
        color="#14202b",
        va="top",
        ha="left",
    )
    ax.text(
        0.08,
        top_y - 0.44,
        f"Patched EuroEval ({data['euroeval_branch']}@{data['euroeval_commit']})  ·  0-shot chat, 10 bootstrap iterations  ·  Snapshot: {data['snapshot_date']}",
        fontsize=8.8,
        color="#4d5d6c",
        va="top",
        ha="left",
    )

    sec_y = n_rows * row_h + 0.72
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
        (col_x[1] + col_x[6] + col_w) / 2,
        sec_y,
        "Fast Core v0 Screening Suite (~12–15 min/ckpt non-thinking)",
        fontsize=8.6,
        fontweight="bold",
        color="#234f3d",
        ha="center",
        va="bottom",
    )
    ax.text(
        (col_x[7] + col_x[8] + col_w) / 2,
        sec_y,
        "Finalist Logic\n(Thinking Mode)",
        fontsize=8.2,
        fontweight="bold",
        color="#5b4372",
        ha="center",
        va="bottom",
        linespacing=1.05,
    )

    hdr_y = n_rows * row_h + 0.04
    for j, (_, name, unit, _) in enumerate(COLS):
        cx = col_x[j] + col_w / 2
        ax.text(
            cx,
            hdr_y + 0.38,
            name,
            fontsize=8.2,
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
            fontsize=7.1,
            color="#5c6c7c",
            ha="center",
            va="center",
        )

    ax.plot(
        [0.08, total_w - 0.1],
        [n_rows * row_h - 0.01, n_rows * row_h - 0.01],
        color="#cfd8e3",
        lw=1.0,
    )

    for i, (kind, payload) in enumerate(display_items):
        y_bot = (n_rows - 1 - i) * row_h
        y_mid = y_bot + row_h / 2

        if kind == "header":
            ax.add_patch(
                plt.Rectangle(
                    (0.08, y_bot + 0.04),
                    total_w - 0.18,
                    row_h - 0.08,
                    facecolor="#eef3f7",
                    edgecolor="none",
                )
            )
            ax.text(
                0.18,
                y_mid,
                payload["title"],
                fontsize=8.2,
                fontweight="bold",
                color="#2c3e50",
                va="center",
                ha="left",
            )
            continue

        row = payload
        label = row["label"]
        ax.text(
            0.18,
            y_mid,
            label,
            fontsize=8.5,
            fontweight="bold" if row.get("group") == "thinking" else "normal",
            color="#14202b",
            va="center",
            ha="left",
        )

        for j, (key, _, _, lib) in enumerate(COLS):
            val = get_val(row, key)
            x0 = col_x[j]
            if val is None:
                bg, fg, text = "#f7f8fa", "#8b98a5", "—"
            else:
                lo, hi, _ = col_bounds[key]
                norm = (val - lo) / (hi - lo)
                if lib:
                    norm = 1.0 - norm
                norm = max(0.0, min(1.0, norm))
                bg = (avg_cmap if j == 0 else cmap)(norm)
                fg = "#111b24"
                text = f"{val:.2f}" if key == "ragtruth-fo" else f"{val:.1f}"

            ax.add_patch(
                plt.Rectangle(
                    (x0 + 0.03, y_bot + 0.035),
                    col_w - 0.06,
                    row_h - 0.07,
                    facecolor=bg,
                    edgecolor="#ffffff",
                    linewidth=0.7,
                )
            )
            ax.text(
                x0 + col_w / 2,
                y_mid,
                text,
                fontsize=8.4 if j == 0 else 8.1,
                fontweight="bold" if j == 0 else "normal",
                color=fg,
                va="center",
                ha="center",
            )

    ax.text(
        0.08,
        -0.16,
        "Notes: Core v0 Avg = unweighted mean of MultiIFEval Prompt-Strict, MultiBFCL Fixed AST, and FoQA F1. RAGTruth reports token-level hallucination rate (↓; pair with empty% & avg words: Gemma 4 thinking had 10.2% empty).",
        fontsize=7.3,
        color="#566573",
        va="top",
        ha="left",
    )
    ax.text(
        0.08,
        -0.44,
        "Scorer fixes vs. upstream EuroEval: BFCL metadata alignment + strict AST optional/extra-arg validation + fence stripping; IFEval RegexpTokenizer(\\w+) + 4 canonical metrics; Zebra exact house keys + overcomplete-set penalty.",
        fontsize=7.3,
        color="#566573",
        va="top",
        ha="left",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="#ffffff")
    plt.close(fig)


def render_thinking_comparison(data: dict, out_path: Path) -> None:
    by_label = {r["label"]: r for r in data["rows"]}
    q_nt = by_label["Qwen3.5-9B · no-think (greedy)"]
    q_th = by_label["Qwen3.5-9B · 32K thinking"]
    g_nt = by_label["Gemma 4 12B IT · no-think (greedy)"]
    g_th = by_label["Gemma 4 12B IT · 32K thinking"]

    tasks = [
        ("multi-ifeval-fo", "MultiIFEval\nPrompt-Strict"),
        ("multi-bfcl-fo", "MultiBFCL\nFixed AST"),
        ("foqa", "FoQA\nF1"),
        ("fone", "FoNE\nMicro-F1"),
        ("zebra-puzzles-easy-fo", "Zebra Easy\nPuzzle"),
        ("zebra-puzzles-hard-fo", "Zebra Hard\nPuzzle"),
    ]

    x = np.arange(len(tasks))
    w = 0.19

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.8, 4.8),
        dpi=220,
        gridspec_kw={"width_ratios": [3.5, 1.35], "wspace": 0.22},
    )
    fig.patch.set_facecolor("#ffffff")

    q_nt_vals = [get_val(q_nt, k) for k, _ in tasks]
    q_th_vals = [get_val(q_th, k) for k, _ in tasks]
    g_nt_vals = [get_val(g_nt, k) for k, _ in tasks]
    g_th_vals = [get_val(g_th, k) for k, _ in tasks]

    b1 = ax1.bar(x - 1.5 * w, q_nt_vals, w, label="Qwen3.5-9B (no-think)", color="#a8c9e8", edgecolor="#ffffff")
    b2 = ax1.bar(x - 0.5 * w, q_th_vals, w, label="Qwen3.5-9B (32K think)", color="#1f6aa5", edgecolor="#ffffff")
    b3 = ax1.bar(x + 0.5 * w, g_nt_vals, w, label="Gemma 4 12B IT (no-think)", color="#a8dbc2", edgecolor="#ffffff")
    b4 = ax1.bar(x + 1.5 * w, g_th_vals, w, label="Gemma 4 12B IT (32K think)", color="#1e7d53", edgecolor="#ffffff")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#22303c",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tasks], fontsize=8.8, color="#14202b")
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("Score (% · higher is better ↑)", fontsize=9.0, color="#14202b")
    ax1.set_title("Capability & Reasoning Benchmarks (↑)", fontsize=10.5, fontweight="bold", color="#14202b", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#9aa8b6")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper right")

    # Right subplot: RAGTruth hallucination rate (lower is better)
    rag_labels = ["Qwen3.5\nno-think", "Qwen3.5\n32K think", "Gemma 4\nno-think", "Gemma 4\n32K think*"]
    rag_vals = [
        get_val(q_nt, "ragtruth-fo"),
        get_val(q_th, "ragtruth-fo"),
        get_val(g_nt, "ragtruth-fo"),
        get_val(g_th, "ragtruth-fo"),
    ]
    rag_colors = ["#a8c9e8", "#1f6aa5", "#a8dbc2", "#1e7d53"]
    rx = np.arange(len(rag_labels))
    rb = ax2.bar(rx, rag_vals, width=0.62, color=rag_colors, edgecolor="#ffffff")
    for bar in rb:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.15,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#22303c",
        )
    ax2.set_xticks(rx)
    ax2.set_xticklabels(rag_labels, fontsize=7.6, color="#14202b")
    ax2.set_ylim(0, 6.4)
    ax2.set_ylabel("Hallucinated tokens (% · lower ↓)", fontsize=8.6, color="#14202b")
    ax2.set_title("RAGTruth-fo (↓)", fontsize=10.5, fontweight="bold", color="#14202b", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#9aa8b6")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Effect of 32K Thinking Mode on Faroese Post-Training Benchmarks",
        fontsize=13,
        fontweight="bold",
        color="#14202b",
        y=0.99,
    )
    fig.text(
        0.01,
        -0.02,
        "*Gemma 4 12B IT 32K thinking had 10.2% empty answers on RAGTruth-fo (vs. 0.0% non-thinking and 1.2% Qwen3.5 thinking). Both thinking runs use --generative-type reasoning and vLLM reasoning parsers.",
        fontsize=7.4,
        color="#566573",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    render_overview(data, FIG_OVERVIEW)
    render_thinking_comparison(data, FIG_THINKING)
    print(f"Rendered {FIG_OVERVIEW} and {FIG_THINKING}")


if __name__ == "__main__":
    main()
