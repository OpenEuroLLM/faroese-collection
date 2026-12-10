#!/usr/bin/env python3
"""Render standardized Faroese post-training (sft-suite-v0 + generative) figures.

Generates three publication-ready figures matching scripts/render_results.py styling:
  1. figures/faroese-sft-overview.png
     14-row x 13-column heatmap across Prelude SFT EN/FO mix ladder and open instruct
     baselines, incorporating chat translation (BOUQuET sent/para, FLORES EN->FO),
     chat GSM-Symbolic, GlotLID English drift, and permanent HPLT4 holdout BPB.
  2. figures/faroese-sft-en-fo-mix-tradeoff.png
     3-panel trade-off chart across the Prelude SFT EN/FO mix ladder (50% -> 100% EN).
  3. figures/faroese-sft-thinking-vs-nonthinking.png
     Paired comparison of Non-Thinking Greedy vs. 32K Thinking mode on Qwen3.5-9B
     and Gemma 4 12B IT.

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
RESULTS_PATH = REPO_ROOT / "results" / "sft-v0-scores-20261209.json"
FIG_OVERVIEW = REPO_ROOT / "figures" / "faroese-sft-overview.png"
FIG_MIX = REPO_ROOT / "figures" / "faroese-sft-en-fo-mix-tradeoff.png"
FIG_THINKING = REPO_ROOT / "figures" / "faroese-sft-thinking-vs-nonthinking.png"

COLS = [
    ("core3_avg", "Core v0\nAvg", "3-task ↑", False, "1f"),
    ("ife_ps", "IFEval\nPrompt-S", "strict % ↑", False, "1f"),
    ("ife_is", "IFEval\nInst-S", "strict % ↑", False, "1f"),
    ("bfcl", "BFCL\nFixed AST", "acc % ↑", False, "1f"),
    ("foqa", "FoQA\nChat", "F1 % ↑", False, "1f"),
    ("ragtruth", "RAGTruth\nGround", "halluc ↓", True, "2f"),
    ("fone", "FoNE\nChat JSON", "F1 % ↑", False, "1f"),
    ("bq_sent", "BOUQuET\nsent", "chrF++ ↑", False, "1f"),
    ("bq_para", "BOUQuET\npara", "chrF++ ↑", False, "1f"),
    ("flores", "FLORES\nEN→FO", "chrF ↑", False, "1f"),
    ("gsm_synth", "GSM-Sym\nsynth", "EM % ↑", False, "1f"),
    ("hplt4_bpb", "HPLT4\nBPB", "BPB ↓", True, "3f"),
    ("ife_non_fo", "IFEval\nNon-FO", "GlotLID ↓", True, "1f"),
    ("ife_en", "IFEval\nEN Drift", "GlotLID ↓", True, "1f"),
    ("ife_nordic", "IFEval\nDA/IS Drift", "GlotLID ↓", True, "1f"),
]

GROUP_TITLES = {
    "prelude_sft": "Prelude 9B CPT + SFT — English / Faroese Mix Ladder (LR 1e-5, Non-Thinking Greedy)",
    "thinking": "Dual-Mode Open Instruct Baselines — 32K Thinking Mode (Recommended Sampling + Reasoning Parser)",
    "non_thinking": "Open Instruct Baselines — Non-Thinking Mode (Greedy temp=0)",
    "exploratory": "Exploratory Faroese-Adapted Instruct Reference (Provenance Undisclosed)",
    "synthesis": "Possible Synthesis Models (Teacher / Data-Generation Candidates)",
    "specialist": "Translation Specialists (Zero-Shot Native Reference from Pretraining Suite)",
}


def get_val(row: dict, key: str) -> float | None:
    eu = row.get("euroeval", {})
    gen = row.get("gen", {})
    lid = row.get("lid", {})
    bpb = row.get("bpb", {})

    if key == "core3_avg":
        v1 = eu.get("multi-ifeval-fo", {}).get("test_prompt_strict_accuracy")
        v2 = eu.get("multi-bfcl-fo", {}).get("test_tool_calling_accuracy")
        v3 = eu.get("foqa", {}).get("test_f1")
        if v1 is not None and v2 is not None and v3 is not None:
            return round((v1 + v2 + v3) / 3.0, 1)
        return None
    if key == "ife_ps":
        return eu.get("multi-ifeval-fo", {}).get("test_prompt_strict_accuracy")
    if key == "ife_is":
        return eu.get("multi-ifeval-fo", {}).get("test_instruction_accuracy")
    if key == "ife_non_fo":
        fo = lid.get("ife_fo")
        return round(100.0 - fo, 2) if fo is not None else None
    if key == "ife_fo":
        return lid.get("ife_fo")
    if key == "ife_en":
        return lid.get("ife_en")
    if key == "ife_nordic":
        return lid.get("ife_nordic")
    if key == "bfcl":
        return eu.get("multi-bfcl-fo", {}).get("test_tool_calling_accuracy")
    if key == "foqa":
        return eu.get("foqa", {}).get("test_f1")
    if key == "ragtruth":
        return eu.get("ragtruth-fo", {}).get("test_hallucination_rate")
    if key == "fone":
        return eu.get("fone", {}).get("test_micro_f1_no_misc")
    if key == "bq_sent":
        return gen.get("bouquet_sentence_level", {}).get("sentence_mean_chrfpp")
    if key == "bq_para":
        return gen.get("bouquet_paragraph_level", {}).get("sentence_mean_chrfpp")
    if key == "flores":
        return gen.get("flores200_en_fo", {}).get("corpus_chrf")
    if key == "gsm_synth":
        return gen.get("gsm_symbolic_test_synthetic", {}).get("strict_em")
    if key == "gsm_orig":
        return gen.get("gsm_symbolic_test_original", {}).get("strict_em")
    if key == "hplt4_bpb":
        return None if bpb.get("withheld") else bpb.get("hplt4")
    if key == "flores_bpb":
        return None if bpb.get("withheld") else bpb.get("flores")
    if key == "zebra_easy":
        return eu.get("zebra-puzzles-easy-fo", {}).get("test_puzzle_level_accuracy")
    if key == "zebra_hard":
        return eu.get("zebra-puzzles-hard-fo", {}).get("test_puzzle_level_accuracy")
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
    for key, _, _, lib, _ in COLS:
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

    label_w = 4.6
    col_w = 0.86
    gap_w = 0.28
    fig_w = label_w + n_cols * col_w + 3 * gap_w + 0.45
    row_h = 0.37
    header_h = 1.50
    footer_h = 0.82
    fig_h = header_h + n_rows * row_h + footer_h + 0.35

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")

    col_x = []
    x = label_w
    for j in range(n_cols):
        if j in (1, 7, 12):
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
        "Faroese Post-Training (SFT) Evaluation Overview — Instruction, Translation, Math & BPB",
        fontsize=14,
        fontweight="bold",
        color="#14202b",
        va="top",
        ha="left",
    )
    ax.text(
        0.08,
        top_y - 0.43,
        f"Suite: {data['suite_id']}  ·  Patched EuroEval ({data['euroeval_commit']}) + Chat 0-shot BOUQuET/FLORES/GSM + GlotLID + HPLT4 BPB  ·  Snapshot: {data['snapshot_date']}",
        fontsize=8.7,
        color="#4d5d6c",
        va="top",
        ha="left",
    )

    sec_y = n_rows * row_h + 0.70
    ax.text(col_x[0] + col_w / 2, sec_y, "Summary", fontsize=8.3, fontweight="bold", color="#1f4e79", ha="center", va="bottom")
    ax.text((col_x[1] + col_x[6] + col_w) / 2, sec_y, "Chat Instruction, Tool Use, QA & Grounding", fontsize=8.6, fontweight="bold", color="#234f3d", ha="center", va="bottom")
    ax.text((col_x[7] + col_x[11] + col_w) / 2, sec_y, "Generative Translation, Math & BPB", fontsize=8.6, fontweight="bold", color="#234f3d", ha="center", va="bottom")
    ax.text((col_x[12] + col_x[14] + col_w) / 2, sec_y, "Language Drift (GlotLID ↓)", fontsize=8.5, fontweight="bold", color="#7c3a2b", ha="center", va="bottom")

    hdr_y = n_rows * row_h + 0.04
    for j, (_, name, unit, _, _) in enumerate(COLS):
        cx = col_x[j] + col_w / 2
        ax.text(cx, hdr_y + 0.37, name, fontsize=8.0, fontweight="bold", color="#1b2631", ha="center", va="center", linespacing=1.10)
        ax.text(cx, hdr_y + 0.06, unit, fontsize=6.9, color="#5c6c7c", ha="center", va="center")

    ax.plot([0.08, total_w - 0.1], [n_rows * row_h - 0.01, n_rows * row_h - 0.01], color="#cfd8e3", lw=1.0)

    highlights = {
        "Prelude SFT · 99.75% EN / 0.25% FO",
        "Prelude SFT · 99.5% EN / 0.5% FO",
        "Qwen3.5-9B · 32K thinking",
        "Gemma 4 12B IT · 32K thinking",
    }

    for i, (kind, payload) in enumerate(display_items):
        y_bot = (n_rows - 1 - i) * row_h
        y_mid = y_bot + row_h / 2

        if kind == "header":
            ax.add_patch(plt.Rectangle((0.08, y_bot + 0.035), total_w - 0.18, row_h - 0.07, facecolor="#eef3f7", edgecolor="none"))
            ax.text(0.18, y_mid, payload["title"], fontsize=8.1, fontweight="bold", color="#2c3e50", va="center", ha="left")
            continue

        row = payload
        label = row["label"]
        is_hl = label in highlights
        ax.text(0.18, y_mid, label, fontsize=8.2, fontweight="bold" if is_hl else "normal", color="#14202b", va="center", ha="left")

        for j, (key, _, _, lib, fmt_spec) in enumerate(COLS):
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
                text = format(val, f".{fmt_spec}")

            ax.add_patch(plt.Rectangle((x0 + 0.025, y_bot + 0.028), col_w - 0.05, row_h - 0.056, facecolor=bg, edgecolor="#ffffff", linewidth=0.65))
            ax.text(
                x0 + col_w / 2,
                y_mid,
                text,
                fontsize=8.1 if j == 0 else 7.8,
                fontweight="bold" if (j == 0 and val is not None) or is_hl else "normal",
                color=fg,
                va="center",
                ha="center",
            )

    ax.text(
        0.08,
        -0.14,
        "Notes: Core v0 Avg = mean of MultiIFEval Prompt-Strict, MultiBFCL Fixed AST, and FoQA F1. Translation (BOUQuET 504 sent / 120 para chrF++, FLORES-200 1,012 EN→FO chrF) and GSM-Symbolic (2,000 synth) run 0-shot chat (0.0% preambles across all models).",
        fontsize=7.2,
        color="#566573",
        va="top",
        ha="left",
    )
    ax.text(
        0.08,
        -0.42,
        "HPLT4 BPB uses the permanent frozen 3,103-doc holdout. Gemma 4 IT & DeepSeek V4.1 Flash BPB are withheld (—); †DeepSeek Flash BOUQuET/FLORES/GSM come from the 2026-12-07 TP8 run (IFEval/BFCL/RAGTruth/GlotLID pending).",
        fontsize=7.2,
        color="#566573",
        va="top",
        ha="left",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="#ffffff")
    plt.close(fig)


def render_mix_tradeoff(data: dict, out_path: Path) -> None:
    by_label = {r["label"]: r for r in data["rows"]}
    mix_specs = [
        ("50%", "Prelude SFT · 50% EN / 50% FO"),
        ("75%", "Prelude SFT · 75% EN / 25% FO"),
        ("90%", "Prelude SFT · 90% EN / 10% FO"),
        ("95%", "Prelude SFT · 95% EN / 5% FO"),
        ("97.5%", "Prelude SFT · 97.5% EN / 2.5% FO"),
        ("98.75%", "Prelude SFT · 98.75% EN / 1.25% FO"),
        ("99.5%", "Prelude SFT · 99.5% EN / 0.5% FO"),
        ("99.75%", "Prelude SFT · 99.75% EN / 0.25% FO"),
        ("100%", "Prelude SFT · 100% EN control"),
    ]
    x = np.arange(len(mix_specs))
    x_labels = [m[0] for m in mix_specs]
    mix_rows = [by_label[m[1]] for m in mix_specs]
    q_nt = by_label["Qwen3.5-9B · no-think (greedy)"]
    g_nt = by_label["Gemma 4 12B IT · no-think (greedy)"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.6), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Instruction, Tool Use & QA
    ax1.plot(x, [get_val(r, "ife_ps") for r in mix_rows], "o-", lw=2.2, color="#1f6aa5", label="MultiIFEval Prompt-Strict")
    ax1.plot(x, [get_val(r, "bfcl") for r in mix_rows], "s-", lw=2.2, color="#1e7d53", label="MultiBFCL Fixed AST")
    ax1.plot(x, [get_val(r, "foqa") for r in mix_rows], "^-", lw=2.2, color="#c26a1b", label="FoQA Chat F1")
    ax1.axhline(get_val(q_nt, "ife_ps"), ls="--", lw=1.0, color="#1f6aa5", alpha=0.45, label="Qwen3.5-9B (IFEval P-S)")
    ax1.set_title("A. Instruction Following, Tool Use & QA (↑)", fontsize=10.2, fontweight="bold", color="#14202b", pad=8)
    ax1.set_ylabel("Score (%)", fontsize=8.8, color="#14202b")
    ax1.set_ylim(35, 86)
    ax1.legend(frameon=False, fontsize=7.6, loc="lower right")

    # Panel B: Generative Faroese (Translation & Math)
    def _series(key: str) -> np.ndarray:
        return np.array([np.nan if (v := get_val(r, key)) is None else float(v) for r in mix_rows], dtype=float)

    ax2.plot(x, _series("flores"), "o-", lw=2.2, color="#1f6aa5", label="FLORES-200 EN→FO (chrF)")
    ax2.plot(x, _series("bq_para"), "s-", lw=2.2, color="#1e7d53", label="BOUQuET para (chrF++)")
    ax2.plot(x, _series("gsm_synth"), "^-", lw=2.2, color="#7a4ba8", label="GSM-Symbolic synth (EM)")
    ax2.axhline(get_val(q_nt, "flores"), ls="--", lw=1.1, color="#1f6aa5", alpha=0.5, label="Qwen3.5-9B FLORES (40.4)")
    ax2.axhline(get_val(g_nt, "bq_para"), ls=":", lw=1.2, color="#1e7d53", alpha=0.6, label="Gemma 4 IT BOUQuET para (36.3)")
    ax2.set_title("B. Generative Faroese Translation & Math (↑)", fontsize=10.2, fontweight="bold", color="#14202b", pad=8)
    ax2.set_ylabel("Score (chrF / chrF++ / EM %)", fontsize=8.8, color="#14202b")
    ax2.set_ylim(32, 84)
    ax2.legend(frameon=False, fontsize=7.4, loc="center right")

    # Panel C: GlotLID English & DA/IS Drift vs. HPLT4 BPB
    ax3_r = ax3.twinx()
    l1 = ax3.plot(x, [get_val(r, "ife_en") for r in mix_rows], "o-", lw=2.2, color="#b83b3b", label="IFEval EN Drift (% ↓)")
    l2 = ax3.plot(x, [get_val(r, "ife_nordic") for r in mix_rows], "d-", lw=2.0, color="#d9822b", label="IFEval DA/IS Drift (% ↓)")
    l3 = ax3_r.plot(x, [get_val(r, "hplt4_bpb") for r in mix_rows], "s--", lw=2.0, color="#2c5f7c", label="HPLT4 Holdout BPB (↓)")
    ax3.axhline(get_val(g_nt, "ife_nordic"), ls=":", lw=1.2, color="#d9822b", alpha=0.65, label="Gemma 4 IT DA/IS Drift (7.1%)")
    ax3.set_title("C. Language Drift vs. Permanent BPB (↓)", fontsize=10.2, fontweight="bold", color="#14202b", pad=8)
    ax3.set_ylabel("Non-Faroese drift on IFEval prompts (%)", fontsize=8.6, color="#b83b3b")
    ax3_r.set_ylabel("HPLT4 UTF-8 BPB", fontsize=8.6, color="#2c5f7c")
    ax3.set_ylim(-0.3, 10.8)
    ax3_r.set_ylim(0.50, 0.92)
    ax3.tick_params(axis="y", colors="#b83b3b")
    ax3_r.tick_params(axis="y", colors="#2c5f7c")
    ax3_r.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    ax3.legend(lines + [ax3.lines[-1]], [ln.get_label() for ln in lines] + ["Gemma 4 IT DA/IS Drift (7.1%)"], frameon=False, fontsize=7.2, loc="upper left", ncol=1)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.0, rotation=20)
        ax.set_xlabel("English share in SFT mix (LR 1e-5)", fontsize=8.4, color="#3b4b59")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9aa8b6")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        if ax is not ax3:
            ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Prelude 9B SFT English/Faroese Mix Ladder: Instruction Gains, Generative Stability & Language Drift",
        fontsize=12.6,
        fontweight="bold",
        color="#14202b",
        y=1.02,
    )
    fig.tight_layout()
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
        ("ife_ps", "MultiIFEval\nPrompt-Strict"),
        ("bfcl", "MultiBFCL\nFixed AST"),
        ("foqa", "FoQA\nF1"),
        ("fone", "FoNE\nMicro-F1"),
        ("zebra_easy", "Zebra Easy\nPuzzle"),
        ("zebra_hard", "Zebra Hard\nPuzzle"),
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
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.3, color="#22303c")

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

    rag_labels = ["Qwen3.5\nno-think", "Qwen3.5\n32K think", "Gemma 4\nno-think", "Gemma 4\n32K think*"]
    rag_vals = [get_val(q_nt, "ragtruth"), get_val(q_th, "ragtruth"), get_val(g_nt, "ragtruth"), get_val(g_th, "ragtruth")]
    rag_colors = ["#a8c9e8", "#1f6aa5", "#a8dbc2", "#1e7d53"]
    rx = np.arange(len(rag_labels))
    rb = ax2.bar(rx, rag_vals, width=0.62, color=rag_colors, edgecolor="#ffffff")
    for bar in rb:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8, color="#22303c")
    ax2.set_xticks(rx)
    ax2.set_xticklabels(rag_labels, fontsize=7.6, color="#14202b")
    ax2.set_ylim(0, 6.4)
    ax2.set_ylabel("Hallucinated tokens (% · lower ↓)", fontsize=8.6, color="#14202b")
    ax2.set_title("RAGTruth-fo (↓)", fontsize=10.5, fontweight="bold", color="#14202b", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#9aa8b6")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Effect of 32K Thinking Mode on Faroese Post-Training Benchmarks", fontsize=13, fontweight="bold", color="#14202b", y=0.99)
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
    render_mix_tradeoff(data, FIG_MIX)
    render_thinking_comparison(data, FIG_THINKING)
    print(f"Rendered {FIG_OVERVIEW}, {FIG_MIX}, and {FIG_THINKING}")


if __name__ == "__main__":
    main()
