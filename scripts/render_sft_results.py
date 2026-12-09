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
SWEEP_PATH = REPO_ROOT / "results" / "sft-v0-prelude-sweeps-20261208.json"
FIG_OVERVIEW = REPO_ROOT / "figures" / "faroese-sft-overview.png"
FIG_THINKING = REPO_ROOT / "figures" / "faroese-sft-thinking-vs-nonthinking.png"
FIG_MIX_CURVE = REPO_ROOT / "figures" / "faroese-sft-en-fo-mix-curve.png"
FIG_MONO_GRID = REPO_ROOT / "figures" / "faroese-sft-mono-grid.png"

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


def render_en_fo_mix_curve(base_data: dict, sweep_data: dict, out_path: Path) -> None:
    """Render 3-panel graphical curve for the uniform Silo-SFT EN + FO mixing sweep."""
    mono_by_arm = {r["arm"]: r for r in sweep_data["mono_grid"]}
    mix_by_arm = {r["arm"]: r for r in sweep_data["en_fo_mix"]}
    base_by_lbl = {r["label"]: r for r in base_data["rows"]}

    # Ordered from 100% FO -> 0% FO (100% EN control)
    ordered_specs = [
        ("100%\n(Mono)", mono_by_arm["fo-std-lr1e5-ep3-gbs8-lin"]),
        ("50%", mix_by_arm["mix-en50-fo50-lr1e5"]),
        ("25%", mix_by_arm["mix-en75-fo25-lr1e5"]),
        ("10%", mix_by_arm["mix-en90-fo10-lr1e5"]),
        ("5%", mix_by_arm["mix-en95-fo05-lr1e5"]),
        ("2.5%", mix_by_arm["mix-en97p5-fo2p5-lr1e5"]),
        ("1.25%", mix_by_arm["mix-en98p75-fo1p25-lr1e5"]),
        ("0.5%", mix_by_arm["mix-en99p5-fo0p5-lr1e5"]),
        ("0%\n(17.1k EN)", mix_by_arm["mix-en100-ctrl-lr1e5"]),
    ]
    # Keep only arms with complete core v0 scores for plotting
    pts = [
        (lbl, row)
        for lbl, row in ordered_specs
        if get_val(row, "core3_avg") is not None
    ]
    if len(pts) < 2:
        return

    x = np.arange(len(pts))
    xlabels = [lbl for lbl, _ in pts]

    core_avg = [get_val(r, "core3_avg") for _, r in pts]
    ifeval = [get_val(r, "multi-ifeval-fo") for _, r in pts]
    bfcl = [get_val(r, "multi-bfcl-fo") for _, r in pts]
    foqa = [get_val(r, "foqa") for _, r in pts]
    rag = [get_val(r, "ragtruth-fo") for _, r in pts]
    fone = [get_val(r, "fone") for _, r in pts]
    diac = [
        r["scores"].get("ragtruth-fo", {}).get("diagnostics", {}).get("fo_diacritics_pct", np.nan)
        for _, r in pts
    ]

    mb = [r.get("base_regression", {}).get("multiblimp", np.nan) for _, r in pts]
    piqa_np = [r.get("base_regression", {}).get("piqa_nonp", np.nan) for _, r in pts]
    sib = [r.get("base_regression", {}).get("sib200", np.nan) for _, r in pts]
    fl_bpb = [r.get("base_regression", {}).get("flores_bpb", np.nan) for _, r in pts]
    hp_bpb = [r.get("base_regression", {}).get("hplt4_bpb", np.nan) for _, r in pts]

    qwen = base_by_lbl["Qwen3.5-9B · no-think (greedy)"]
    gemma = base_by_lbl["Gemma 4 12B IT · no-think (greedy)"]
    apertus = base_by_lbl["Apertus 8B Instruct (greedy)"]
    cpt_reg = sweep_data["parent_checkpoint"]["base_regression"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=220)
    (ax1, ax2), (ax3, ax4) = axes
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Core SFT Capabilities
    ax1.plot(x, core_avg, "-o", lw=2.6, ms=7, color="#14202b", label="Core v0 Avg")
    ax1.plot(x, foqa, "-s", lw=2.0, ms=6, color="#1e7d53", label="FoQA F1")
    ax1.plot(x, bfcl, "-^", lw=2.0, ms=6, color="#1f6aa5", label="MultiBFCL AST")
    ax1.plot(x, ifeval, "-D", lw=2.0, ms=5.5, color="#c96a2b", label="MultiIFEval P-S")
    for xi, yv in zip(x, core_avg):
        ax1.text(xi, yv + 2.2, f"{yv:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#14202b")
    for ref_val, ref_lbl, col, dy in [
        (get_val(qwen, "core3_avg"), "Qwen3.5 (68.1)", "#4c5b6a", 0.9),
        (get_val(gemma, "core3_avg"), "Gemma 4 (65.4)", "#6f7d8b", -1.4),
        (get_val(apertus, "core3_avg"), "Apertus (47.6)", "#8c97a2", 0.9),
    ]:
        ax1.axhline(ref_val, ls="--", lw=1.0, color=col, alpha=0.8)
        ax1.text(x[-1] + 0.14, ref_val + dy, ref_lbl, fontsize=6.9, color=col, va="center", ha="left")
    ax1.set_xlim(-0.35, len(pts) - 0.65 + 1.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.0)
    ax1.set_ylim(15, 92)
    ax1.set_xlabel("Faroese Loss-Token Share in SFT Mix", fontsize=8.8)
    ax1.set_ylabel("Score (% · higher ↑)", fontsize=8.8)
    ax1.set_title("A. Core Faroese Chat Capabilities (↑)", fontsize=10.2, fontweight="bold", pad=8)
    ax1.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper left", ncol=2)

    # Panel B: Grounding (RAGTruth ↓) & FoNE F1 (↑)
    ax2_r = ax2.twinx()
    l1 = ax2.plot(x, rag, "-o", lw=2.4, ms=6.5, color="#b83b3b", label="RAGTruth Halluc % (↓ left)")
    for xi, yv in zip(x, rag):
        ax2.text(xi, yv + 0.45, f"{yv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b83b3b")
    ax2.axhline(get_val(gemma, "ragtruth-fo"), ls="--", lw=1.0, color="#b83b3b", alpha=0.45)
    ax2.text(x[-1], get_val(gemma, "ragtruth-fo") + 0.35, "Gemma 4 (5.2%)", fontsize=6.8, color="#b83b3b", alpha=0.85, ha="right")
    ax2.axhline(get_val(qwen, "ragtruth-fo"), ls=":", lw=1.0, color="#b83b3b", alpha=0.55)
    ax2.text(x[-1], get_val(qwen, "ragtruth-fo") - 0.75, "Qwen3.5 (1.6%)", fontsize=6.8, color="#b83b3b", alpha=0.85, ha="right")

    l2 = ax2_r.plot(x, fone, "-s", lw=2.0, ms=6, color="#6c4f99", label="FoNE Micro-F1 (↑ right)")
    l3 = ax2_r.plot(x, diac, "--^", lw=1.6, ms=5.5, color="#2a8f7b", label="RAGTruth FO Diacritics % (↑ right)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.0)
    ax2.set_ylim(0, 15.5)
    ax2_r.set_ylim(15, 108)
    ax2.set_xlabel("Faroese Loss-Token Share in SFT Mix", fontsize=8.8)
    ax2.set_ylabel("RAGTruth Hallucination (% · lower ↓)", fontsize=8.6, color="#b83b3b")
    ax2_r.set_ylabel("FoNE F1 / FO Diacritics (% · higher ↑)", fontsize=8.4, color="#3b4b5c")
    ax2.set_title("B. Grounding, NER & Faroese Diacritics", fontsize=10.2, fontweight="bold", pad=8)
    ax2.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=7.2, loc="upper right")

    # Panel C: Base-Regression Faroese Retention
    ax3.plot(x, mb, "-o", lw=2.2, ms=6.5, color="#1f6aa5", label="MultiBLiMP-fo")
    ax3.plot(x, sib, "-s", lw=2.2, ms=6, color="#c96a2b", label="SIB-200 7-shot")
    ax3.plot(x, piqa_np, "-^", lw=2.2, ms=6, color="#1e7d53", label="Global PIQA Nonparallel")
    ax3.axhline(cpt_reg["multiblimp"], ls="--", lw=1.0, color="#1f6aa5", alpha=0.45)
    ax3.axhline(cpt_reg["sib200"], ls="--", lw=1.0, color="#c96a2b", alpha=0.45)
    ax3.axhline(cpt_reg["piqa_nonp"], ls="--", lw=1.0, color="#1e7d53", alpha=0.45)
    for xi, yv in zip(x, sib):
        if not np.isnan(yv):
            ax3.text(xi, yv + 0.55, f"{yv:.1f}", ha="center", va="bottom", fontsize=7.3, color="#a8521b")
    for xi, yv in zip(x, mb):
        if not np.isnan(yv):
            ax3.text(xi, yv + 0.55, f"{yv:.1f}", ha="center", va="bottom", fontsize=7.3, color="#1f6aa5")
    ax3.set_xticks(x)
    ax3.set_xticklabels(xlabels, fontsize=8.0)
    ax3.set_ylim(74, 103)
    ax3.set_xlabel("Faroese Loss-Token Share in SFT Mix", fontsize=8.8)
    ax3.set_ylabel("Accuracy (% · higher ↑)", fontsize=8.8)
    ax3.set_title("C. Completion-Mode Faroese Retention (↑)", fontsize=10.2, fontweight="bold", pad=8)
    ax3.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=7.5, loc="lower left")

    # Panel D: Faroese UTF-8 BPB (FLORES & HPLT4, lower is better)
    ax4_r = ax4.twinx()
    b1 = ax4.plot(x, fl_bpb, "-o", lw=2.3, ms=6.5, color="#1f6aa5", label="FLORES FO BPB (↓ left)")
    b2 = ax4_r.plot(x, hp_bpb, "-s", lw=2.3, ms=6.0, color="#1e7d53", label="HPLT4 FO Holdout BPB (↓ right)")
    if cpt_reg.get("flores_bpb") is not None:
        ax4.axhline(cpt_reg["flores_bpb"], ls="--", lw=1.1, color="#1f6aa5", alpha=0.5)
        ax4.text(x[-1], cpt_reg["flores_bpb"] - 0.004, f"CPT FLORES ({cpt_reg['flores_bpb']:.3f})", fontsize=7.0, color="#1f6aa5", ha="right", va="top")
    if cpt_reg.get("hplt4_bpb") is not None:
        ax4_r.axhline(cpt_reg["hplt4_bpb"], ls="--", lw=1.1, color="#1e7d53", alpha=0.5)
        ax4_r.text(x[-1], cpt_reg["hplt4_bpb"] - 0.003, f"CPT HPLT4 ({cpt_reg['hplt4_bpb']:.3f})", fontsize=7.0, color="#1e7d53", ha="right", va="top")
    for xi, yv in zip(x, fl_bpb):
        if not np.isnan(yv):
            ax4.text(xi, yv + 0.0035, f"{yv:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1f6aa5")
    for xi, yv in zip(x, hp_bpb):
        if not np.isnan(yv):
            ax4_r.text(xi, yv + 0.0028, f"{yv:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1e7d53")
    ax4.set_xticks(x)
    ax4.set_xticklabels(xlabels, fontsize=8.0)
    ax4.set_ylim(1.20, 1.35)
    ax4_r.set_ylim(0.64, 0.79)
    ax4.set_xlabel("Faroese Loss-Token Share in SFT Mix", fontsize=8.8)
    ax4.set_ylabel("FLORES FO BPB (bits/byte · lower ↓)", fontsize=8.6, color="#1f6aa5")
    ax4_r.set_ylabel("HPLT4 FO BPB (bits/byte · lower ↓)", fontsize=8.6, color="#1e7d53")
    ax4.set_title("D. Faroese Language Modeling BPB (↓)", fontsize=10.2, fontweight="bold", pad=8)
    ax4.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax4.spines["top"].set_visible(False)
    ax4_r.spines["top"].set_visible(False)
    blines = b1 + b2
    ax4.legend(blines, [l.get_label() for l in blines], frameon=False, fontsize=7.4, loc="upper right")

    fig.suptitle(
        "Prelude 9B SFT: Uniform Silo-SFT English + Faroese Mixing Ratio Sweep (LR 1e-5, Linear Decay)",
        fontsize=13.5,
        fontweight="bold",
        color="#14202b",
        y=1.01,
    )
    fig.text(
        0.01,
        -0.02,
        "Parent: Prelude CPT LR 1e-5 3-epoch (step 7441; MultiBLiMP 97.4%, SIB-200 87.8%, PIQA nonp 83.0%, FLORES BPB 1.293, HPLT4 BPB 0.655). EN-extended mixes hold 2× fo-standard-v1 fixed; 0% ctrl is EN-matched to 90/10 (17.1k EN).",
        fontsize=7.6,
        color="#566573",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="#ffffff")
    plt.close(fig)


def render_mono_grid(sweep_data: dict, out_path: Path) -> None:
    """Render 4-panel graphical ablation of the 17-arm monolingual Faroese SFT grid."""
    by_arm = {r["arm"]: r for r in sweep_data["mono_grid"]}
    cpt_reg = sweep_data["parent_checkpoint"]["base_regression"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.0), dpi=220)
    (ax1, ax2), (ax3, ax4) = axes
    fig.patch.set_facecolor("#ffffff")

    # Panel A: LR sweep at 3 epochs (fo-standard-v1, GBS 8, linear)
    lr_arms = [
        ("3e-6", "fo-std-lr3e6-ep3-gbs8-lin"),
        ("1e-5", "fo-std-lr1e5-ep3-gbs8-lin"),
        ("3e-5", "fo-std-lr3e5-ep3-gbs8-lin"),
        ("1e-4", "fo-std-lr1e4-ep3-gbs8-lin"),
    ]
    xlr = np.arange(len(lr_arms))
    ax1.plot(xlr, [get_val(by_arm[a], "core3_avg") for _, a in lr_arms], "-o", lw=2.5, ms=7, color="#14202b", label="Core v0 Avg (↑)")
    ax1.plot(xlr, [get_val(by_arm[a], "multi-ifeval-fo") for _, a in lr_arms], "-D", lw=1.9, ms=5.5, color="#c96a2b", label="IFEval P-S (↑)")
    ax1.plot(xlr, [get_val(by_arm[a], "multi-bfcl-fo") for _, a in lr_arms], "-^", lw=1.9, ms=6, color="#1f6aa5", label="BFCL AST (↑)")
    ax1.plot(xlr, [get_val(by_arm[a], "foqa") for _, a in lr_arms], "-s", lw=1.9, ms=6, color="#1e7d53", label="FoQA F1 (↑)")
    ax1.plot(xlr, [get_val(by_arm[a], "ragtruth-fo") for _, a in lr_arms], "--x", lw=2.0, ms=6.5, color="#b83b3b", label="RAGTruth Halluc % (↓)")
    ax1.set_xticks(xlr)
    ax1.set_xticklabels([lbl for lbl, _ in lr_arms], fontsize=8.5)
    ax1.set_ylim(0, 72)
    ax1.set_xlabel("Peak Learning Rate (3 epochs, linear decay)", fontsize=8.6)
    ax1.set_ylabel("Score (%)", fontsize=8.6)
    ax1.set_title("A. Learning-Rate Sweep (fo-standard-v1)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper right", ncol=2)

    # Panel B: Epoch sweep at LR 1e-5 vs 3e-5 (Core v0 Avg & Val Loss)
    ep_1e5 = [
        (1, "fo-std-lr1e5-ep1-gbs8-lin"),
        (2, "fo-std-lr1e5-ep2-gbs8-lin"),
        (3, "fo-std-lr1e5-ep3-gbs8-lin"),
        (5, "fo-std-lr1e5-ep5-gbs8-lin"),
    ]
    ep_3e5 = [
        (1, "fo-std-lr3e5-ep1-gbs8-lin"),
        (2, "fo-std-lr3e5-ep2-gbs8-lin"),
        (3, "fo-std-lr3e5-ep3-gbs8-lin"),
    ]
    ax2_r = ax2.twinx()
    l1 = ax2.plot([e for e, _ in ep_1e5], [get_val(by_arm[a], "core3_avg") for _, a in ep_1e5], "-o", lw=2.4, ms=6.5, color="#1f6aa5", label="LR 1e-5 Core Avg (↑)")
    l2 = ax2.plot([e for e, _ in ep_3e5], [get_val(by_arm[a], "core3_avg") for _, a in ep_3e5], "-s", lw=2.0, ms=6, color="#c96a2b", label="LR 3e-5 Core Avg (↑)")
    l3 = ax2_r.plot([e for e, _ in ep_1e5], [by_arm[a]["final_val_loss"] for _, a in ep_1e5], "--o", lw=1.7, ms=5.5, color="#1f6aa5", alpha=0.65, label="LR 1e-5 Val Loss (↓)")
    l4 = ax2_r.plot([e for e, _ in ep_3e5], [by_arm[a]["final_val_loss"] for _, a in ep_3e5], "--s", lw=1.7, ms=5.5, color="#c96a2b", alpha=0.65, label="LR 3e-5 Val Loss (↓)")
    ax2.set_xticks([1, 2, 3, 5])
    ax2.set_ylim(28, 49)
    ax2_r.set_ylim(1.3, 2.15)
    ax2.set_xlabel("Epochs (fo-standard-v1, GBS 8, linear)", fontsize=8.6)
    ax2.set_ylabel("Core v0 Avg (% · higher ↑)", fontsize=8.6)
    ax2_r.set_ylabel("Held-out Val Loss (lower ↓)", fontsize=8.4, color="#566573")
    ax2.set_title("B. Epochs vs. Quality & Overfitting", fontsize=10.0, fontweight="bold", pad=8)
    ax2.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ls = l1 + l2 + l3 + l4
    ax2.legend(ls, [l.get_label() for l in ls], frameon=False, fontsize=7.0, loc="upper left", ncol=2)

    # Panel C: Dataset, Schedule & Batch Size Ablation (LR 1e-5, 3 epochs)
    comp_arms = [
        ("fo-std\nlin GBS8", "fo-std-lr1e5-ep3-gbs8-lin"),
        ("fo-std\nconst GBS8", "fo-std-lr1e5-ep3-gbs8-const"),
        ("fo-std\nGBS16", "fo-std-lr1e5-ep3-gbs16-lin"),
        ("fo-std\nGBS32", "fo-std-lr1e5-ep3-gbs32-lin"),
        ("fo-human\ncore", "fo-human-lr1e5-ep3-gbs8-lin"),
        ("fo-ext\n3 ep", "fo-ext-lr1e5-ep3-gbs8-lin"),
    ]
    xc = np.arange(len(comp_arms))
    w = 0.25
    b1 = ax3.bar(xc - w, [get_val(by_arm[a], "core3_avg") for _, a in comp_arms], w, color="#1f6aa5", label="Core v0 Avg (↑)")
    b2 = ax3.bar(xc, [get_val(by_arm[a], "multi-ifeval-fo") for _, a in comp_arms], w, color="#c96a2b", label="IFEval P-S (↑)")
    b3 = ax3.bar(xc + w, [get_val(by_arm[a], "ragtruth-fo") for _, a in comp_arms], w, color="#b83b3b", label="RAGTruth Halluc (↓)")
    for bar in b1:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#14202b")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for lbl, _ in comp_arms], fontsize=7.4)
    ax3.set_ylim(0, 48)
    ax3.set_ylabel("Score (%)", fontsize=8.6)
    ax3.set_title("C. Dataset, Schedule & GBS Ablation (LR 1e-5)", fontsize=10.0, fontweight="bold", pad=8)
    ax3.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=7.3, loc="upper right")

    # Panel D: BPB Drift Across Monolingual LR, Epochs & Schedule (lower is better)
    bpb_arms = [
        ("CPT\nParent", None),
        ("3e-6\n3ep", "fo-std-lr3e6-ep3-gbs8-lin"),
        ("1e-5\n1ep", "fo-std-lr1e5-ep1-gbs8-lin"),
        ("1e-5\n2ep", "fo-std-lr1e5-ep2-gbs8-lin"),
        ("1e-5\n3ep", "fo-std-lr1e5-ep3-gbs8-lin"),
        ("1e-5\n3ep const", "fo-std-lr1e5-ep3-gbs8-const"),
        ("1e-5\n5ep", "fo-std-lr1e5-ep5-gbs8-lin"),
        ("3e-5\n3ep", "fo-std-lr3e5-ep3-gbs8-lin"),
        ("1e-4\n3ep", "fo-std-lr1e4-ep3-gbs8-lin"),
    ]
    xb = np.arange(len(bpb_arms))
    fl_vals = [
        cpt_reg["flores_bpb"] if a is None else by_arm[a]["base_regression"]["flores_bpb"]
        for _, a in bpb_arms
    ]
    hp_vals = [
        cpt_reg["hplt4_bpb"] if a is None else by_arm[a]["base_regression"]["hplt4_bpb"]
        for _, a in bpb_arms
    ]
    wb = 0.36
    rb1 = ax4.bar(xb - wb / 2, fl_vals, wb, color="#1f6aa5", label="FLORES FO BPB (↓)")
    rb2 = ax4.bar(xb + wb / 2, hp_vals, wb, color="#1e7d53", label="HPLT4 FO BPB (↓)")
    ax4.axhline(cpt_reg["flores_bpb"], ls="--", lw=0.9, color="#1f6aa5", alpha=0.45)
    ax4.axhline(cpt_reg["hplt4_bpb"], ls="--", lw=0.9, color="#1e7d53", alpha=0.45)
    for bar in rb1:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, color="#1f6aa5")
    for bar in rb2:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, color="#1e7d53")
    ax4.set_xticks(xb)
    ax4.set_xticklabels([lbl for lbl, _ in bpb_arms], fontsize=7.3)
    ax4.set_ylim(0.5, 1.88)
    ax4.set_ylabel("UTF-8 Bits per Byte (lower ↓)", fontsize=8.6)
    ax4.set_title("D. Faroese BPB Drift vs. Overfitting / LR Collapse (↓)", fontsize=10.0, fontweight="bold", pad=8)
    ax4.grid(axis="y", ls="--", alpha=0.35, color="#9aa8b6")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.legend(frameon=False, fontsize=7.4, loc="upper left")

    fig.suptitle(
        "Prelude 9B Monolingual Faroese SFT Grid — Hyperparameter, Dataset & BPB Ablations (17/17 Complete)",
        fontsize=13.2,
        fontweight="bold",
        color="#14202b",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    render_overview(data, FIG_OVERVIEW)
    render_thinking_comparison(data, FIG_THINKING)
    rendered = [FIG_OVERVIEW, FIG_THINKING]
    if SWEEP_PATH.exists():
        sweep_data = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
        render_en_fo_mix_curve(data, sweep_data, FIG_MIX_CURVE)
        render_mono_grid(sweep_data, FIG_MONO_GRID)
        rendered.extend([FIG_MIX_CURVE, FIG_MONO_GRID])
    print("Rendered:", ", ".join(str(p) for p in rendered))


if __name__ == "__main__":
    main()
