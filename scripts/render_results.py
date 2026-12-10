"""Config-driven generator for standardized Faroese evaluation charts, tables, and references.

Reads `configs/results-view.json` (which points to a canonical suite manifest
such as `configs/base-cpt-suite-v3.json` plus ordered result sources including
`results/runs/*.json` globs), validates every record, and deterministically
updates:
  1. Standardized single-metric overview figure (`figures/faroese-cpt-overview.png`)
  2. Auto-generated Table 1 & Table 2 blocks in `docs/results.md`
  3. Expanded secondary-diagnostics reference (`docs/results-reference.md`)
  4. Consolidated active-view JSON (`results/current-view.json`)

Usage:
  python scripts/render_results.py
  python scripts/render_results.py --config configs/results-view.json --check
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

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


def row_group(label: str, group_override: str | None = None) -> int:
    if group_override == "prelude":
        return 0
    if group_override == "open":
        return 1
    if group_override == "specialist":
        return 2
    if label.startswith("Prelude"):
        return 0
    if any(k in label for k in ("translation", "NLLB", "Tower-Plus")):
        return 2
    return 1


def recompute_top8(row: dict, suite: dict) -> float | None:
    keys = suite["top8_average_tasks"]
    scores = row.get("scores", {})
    if all(scores.get(k, {}).get("status") == "complete" for k in keys):
        return round(sum(float(scores[k]["value"]) for k in keys) / len(keys), 2)
    return None


def load_rows(view: dict, suite: dict, root: Path) -> tuple[list[dict], list[str]]:
    resolved_files: list[str] = []
    ordered_labels: list[str] = []
    by_label: dict[str, dict] = {}
    excluded = set(view.get("exclude_labels", []))

    for pattern in view["sources"]:
        matches = sorted(glob.glob(str(root / pattern)))
        for match in matches:
            p = Path(match)
            rel = str(p.relative_to(root))
            resolved_files.append(rel)
            data = json.loads(p.read_text(encoding="utf-8"))
            items = data["rows"] if isinstance(data, dict) and "rows" in data else [data]
            for item in items:
                if "label" not in item or "scores" not in item:
                    raise ValueError(f"Invalid result record in {rel}: missing label or scores")
                label = item["label"]
                if label in excluded:
                    continue
                rec = json.loads(json.dumps(item))
                rec["source_file"] = rel
                rec["top8_average"] = recompute_top8(rec, suite)
                if label not in by_label:
                    ordered_labels.append(label)
                by_label[label] = rec

    # Add optional pending placeholders only when not yet present in real results
    for ph in view.get("pending_placeholders", []):
        lbl = ph["label"]
        if lbl not in by_label and lbl not in excluded:
            st = ph.get("status", "pending")
            by_label[lbl] = {
                "label": lbl,
                "top8_average": None,
                "placeholder_status": st,
                "scores": {t["task"]: {"status": st} for t in suite["tasks"]},
            }
            ordered_labels.append(lbl)

    if view.get("groups"):
        rows = []
        for grp in view["groups"]:
            for lbl in grp["labels"]:
                if lbl in by_label:
                    rows.append(by_label[lbl])
        return rows, resolved_files

    rows = [by_label[lbl] for lbl in ordered_labels]
    # Keep group order stable: Prelude (0) -> Open/Reference (1) -> Specialists (2)
    rows.sort(key=lambda r: row_group(r["label"], r.get("group")))
    return rows, resolved_files


def validate_experiments(root: Path) -> list[dict]:
    """Validate experiments/*.yaml cards if PyYAML is installed."""
    cards = []
    try:
        import yaml
    except ImportError:
        return cards
    exp_dir = root / "experiments"
    if not exp_dir.exists():
        return cards
    for path in sorted(exp_dir.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or "id" not in doc:
            raise ValueError(f"Invalid experiment card: {path}")
        manifest = doc.get("eval_suite", {}).get("manifest")
        if manifest and not (root / manifest).exists():
            raise ValueError(f"Experiment {path.name} references missing suite manifest: {manifest}")
        cards.append({"file": str(path.relative_to(root)), "doc": doc})
    return cards


def format_cell(col: str, row: dict) -> tuple[str, float | None, bool]:
    if col == "top8_average":
        val = row.get("top8_average")
        if val is None:
            st = row.get("placeholder_status")
            return STATUS_TEXT.get(st, "—") if st else "—", None, False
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


def render_chart(view: dict, suite: dict, rows: list[dict], out_path: Path) -> None:
    cols = ["top8_average"] + [t["task"] for t in suite["tasks"]]
    highlights = set(view.get("highlight_labels", []))

    display_items: list[tuple[str, dict]] = []
    if view.get("groups"):
        by_lbl = {r["label"]: r for r in rows}
        for grp in view["groups"]:
            grp_rows = [by_lbl[lbl] for lbl in grp["labels"] if lbl in by_lbl]
            if grp_rows:
                display_items.append(("header", {"title": grp["title"]}))
                for r in grp_rows:
                    display_items.append(("row", r))
    else:
        prev_grp = None
        group_titles = {
            0: "Prelude 9B Base & CPT Runs",
            1: "Open Base & Reference Models",
            2: "Translation Specialists (Zero-Shot Native)",
        }
        for r in rows:
            g = row_group(r["label"], r.get("group"))
            if g != prev_grp:
                display_items.append(("header", {"title": group_titles[g]}))
                prev_grp = g
            display_items.append(("row", r))

    n_rows = len(display_items)
    n_cols = len(cols)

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

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "faroese_score",
        ["#f6e8e5", "#f7f3ea", "#e3efe8", "#b9decb", "#86c7a7"],
    )
    avg_cmap = mcolors.LinearSegmentedColormap.from_list(
        "faroese_avg",
        ["#f3e6e4", "#f5f1e8", "#dceaf5", "#b0d2ec", "#7eb4de"],
    )

    label_w = 5.1
    col_w = 0.88
    gap_w = 0.28
    fig_w = label_w + n_cols * col_w + 2 * gap_w + 0.6
    row_h = 0.36
    header_h = 1.45
    footer_h = 0.68
    fig_h = header_h + n_rows * row_h + footer_h + 0.35

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")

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

    top_y = n_rows * row_h + header_h
    ax.text(
        0.08,
        top_y - 0.10,
        view.get("title", "Faroese Base & CPT Evaluation Overview — Standardized Single-Metric View"),
        fontsize=14,
        fontweight="bold",
        color="#14202b",
        va="top",
        ha="left",
    )
    subtitle = view.get(
        "subtitle",
        f"Suite: {suite['suite_id']}  ·  One canonical primary metric per benchmark (secondary metrics in docs/results-reference.md & JSON)  ·  Snapshot: {view.get('snapshot_label', '')}",
    )
    ax.text(
        0.08,
        top_y - 0.42,
        subtitle,
        fontsize=9.0,
        color="#4d5d6c",
        va="top",
        ha="left",
    )

    sec_y = n_rows * row_h + 0.68
    ax.text(col_x[0] + col_w / 2, sec_y, "Summary", fontsize=8.3, fontweight="bold", color="#1f4e79", ha="center", va="bottom")
    ax.text((col_x[1] + col_x[8] + col_w) / 2, sec_y, "Language Understanding & Classification (8-Task Average)", fontsize=8.6, fontweight="bold", color="#234f3d", ha="center", va="bottom")
    ax.text((col_x[9] + col_x[-1] + col_w) / 2, sec_y, "Translation · Math Reasoning · Language Modeling (BPB ↓)", fontsize=8.6, fontweight="bold", color="#234f3d", ha="center", va="bottom")

    hdr_y = n_rows * row_h + 0.04
    for j, col in enumerate(cols):
        name, unit = COL_HEADERS.get(col, (col, ""))
        cx = col_x[j] + col_w / 2
        ax.text(cx, hdr_y + 0.36, name, fontsize=8.1, fontweight="bold", color="#1b2631", ha="center", va="center", linespacing=1.12)
        ax.text(cx, hdr_y + 0.06, unit, fontsize=7.0, color="#5c6c7c", ha="center", va="center")

    ax.plot([0.08, total_w - 0.1], [n_rows * row_h - 0.01, n_rows * row_h - 0.01], color="#cfd8e3", lw=1.0)

    for i, (kind, payload) in enumerate(display_items):
        y_bot = (n_rows - 1 - i) * row_h
        y_mid = y_bot + row_h / 2

        if kind == "header":
            ax.add_patch(plt.Rectangle((0.08, y_bot + 0.03), total_w - 0.18, row_h - 0.06, facecolor="#eef3f7", edgecolor="none"))
            ax.text(0.18, y_mid, payload["title"], fontsize=8.3, fontweight="bold", color="#2c3e50", va="center", ha="left")
            continue

        row = payload
        label = row["label"]
        is_hl = label in highlights
        ax.text(0.18, y_mid, label, fontsize=8.3, fontweight="bold" if is_hl else "normal", color="#14202b", va="center", ha="left")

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

            ax.add_patch(plt.Rectangle((x0 + 0.025, y_bot + 0.025), col_w - 0.05, row_h - 0.05, facecolor=bg, edgecolor="#ffffff", linewidth=0.6))
            ax.text(
                x0 + col_w / 2,
                y_mid,
                text,
                fontsize=8.1 if j == 0 else 7.9,
                fontweight="bold" if (j == 0 and val is not None) or is_hl else "normal",
                color=fg,
                va="center",
                ha="center",
            )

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


def render_table1_markdown(rows: list[dict]) -> str:
    cols = [
        "fosent",
        "foqa",
        "faroese-semantic-relations",
        "faroese-metaphorical-explanations",
        "multiblimp_fao",
        "global_piqa_parallel_cloze_fao_latn",
        "global_piqa_nonparallel_cloze_fao_latn",
        "sib200_fao_Latn_7shot_mcf",
    ]
    lines = [
        "| Model | 8-task Avg | FoSent (MCC) | FoQA (F1) | SemRel (MCC) | Metaphor (MCC) | MultiBLiMP | PIQA par | PIQA nonpar | SIB-200 7-shot (v2) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if row_group(r["label"], r.get("group")) == 2:
            continue
        avg = f"**{r['top8_average']:.2f}**" if r.get("top8_average") is not None else "—"
        cells = [format_cell(c, r)[0] for c in cols]
        lines.append(f"| {r['label']} | {avg} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_table2_markdown(rows: list[dict]) -> str:
    cols = [
        "reference_flores200_eng_Latn_fao_Latn",
        "reference_flores200_fao_Latn_eng_Latn",
        "bouquet-sentence",
        "bouquet-paragraph",
        "gsm_symbolic_fao_orig_cot",
        "gsm_symbolic_fao_synth_cot",
        "lm-bpb",
        "holdout-hplt4-bpb",
    ]
    lines = [
        "| Model | FLORES EN→FO (chrF) | FLORES FO→EN (chrF) | BOUQuET sent (chrF++) | BOUQuET para (chrF++) | GSM orig (v2) | GSM synth (v2) | FLORES BPB ↓ | HPLT4 BPB ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cells = [format_cell(c, r)[0] for c in cols]
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_marked_section(text: str, tag: str, body: str) -> str:
    start = f"<!-- AUTO-GENERATED:{tag}:START -->"
    end = f"<!-- AUTO-GENERATED:{tag}:END -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    replacement = f"{start}\n{body}\n{end}"
    if not pattern.search(text):
        raise ValueError(f"Missing auto-generated markers for {tag}")
    return pattern.sub(replacement, text, count=1)


def render_reference_markdown(
    view: dict,
    suite: dict,
    rows: list[dict],
    sources: list[str],
    cards: list[dict],
    root: Path,
) -> str:
    lines = [
        "# Faroese Evaluation Reference & Secondary Diagnostics",
        "",
        "> **Auto-generated** from [`configs/results-view.json`](../configs/results-view.json) and [`"
        + view["suite"]
        + "`](../"
        + view["suite"]
        + ") via `python scripts/render_results.py`. Do not edit by hand.",
        "",
        "While [`docs/results.md`](results.md) and [`figures/faroese-cpt-overview.png`](../figures/faroese-cpt-overview.png) standardize on **one canonical primary metric per benchmark**, this companion reference collects protocol definitions, secondary diagnostics, per-prompt breakdowns, and linked experiment configs.",
        "",
        "## 1. Active View Configuration & Sources",
        "",
        f"- **Suite ID:** `{suite['suite_id']}`",
        f"- **Models in view:** `{len(rows)}`",
        f"- **Excluded labels:** `{len(view.get('exclude_labels', []))}`",
        "- **Included source files:** " + ", ".join(f"`{s}`" for s in sources),
        "",
        "## 2. Canonical Suite Metrics (`" + suite["suite_id"] + "`)",
        "",
        "| Task Key | Label | Protocol | Primary Metric | Secondary Diagnostics | 8-Task Avg? |",
        "|---|---|---|---|---|:---:|",
    ]
    for t in suite["tasks"]:
        sec = ", ".join(f"`{m}`" for m in t.get("secondary_metrics", [])) or "—"
        in8 = "Yes" if t.get("in_top8_average") else "No"
        lines.append(
            f"| `{t['task']}` | {t['label']} | `{t['protocol']}` | `{t['primary_metric']}` ({t['primary_metric_label']}) | {sec} | {in8} |"
        )

    # Companion SIB-200 v2 breakdown
    sib_path = view.get("companion_diagnostics", {}).get("sib200_v2")
    if sib_path and (root / sib_path).exists():
        sib_doc = json.loads((root / sib_path).read_text(encoding="utf-8"))
        lines.extend([
            "",
            "## 3. SIB-200 `v2` Expanded Breakdown (MCF 5-Prompt Mean, Per-Prompt `p0`–`p4`, Companion CF, and `v1` Delta)",
            "",
            "| Model | MCF Acc | MCF Macro F1 | `p0` | `p1` | `p2` | `p3` | `p4` | CF Acc | CF Macro F1 | `v1` Acc | Δ MCF vs `v1` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in sorted(sib_doc["rows"], key=lambda x: -x["mcf_acc_mean"]):
            pp = r["mcf_per_prompt"]
            pvals = [pp[f"sib200_fao_Latn_7shot_mcf_p{i}"] for i in range(5)]
            v1s = f"{r['v1_acc']:.1f}" if r.get("v1_acc") is not None else "—"
            ds = f"{r['delta_mcf_vs_v1']:+.1f}" if r.get("delta_mcf_vs_v1") is not None else "—"
            lines.append(
                f"| {r['label']} | **{r['mcf_acc_mean']:.2f}** | {r['mcf_macro_f1_mean']:.2f} | "
                + " | ".join(f"{v:.1f}" for v in pvals)
                + f" | {r['cf_acc_mean']:.2f} | {r['cf_macro_f1_mean']:.2f} | {v1s} | {ds} |"
            )

    # Companion GSM v2 breakdown
    gsm_path = view.get("companion_diagnostics", {}).get("gsm_v2")
    if gsm_path and (root / gsm_path).exists():
        gsm_doc = json.loads((root / gsm_path).read_text(encoding="utf-8"))
        lines.extend([
            "",
            "## 4. GSM-Symbolic `v2` Expanded Breakdown (Strict vs. Flexible Extract & `v1` Delta)",
            "",
            "| Model | Orig Strict | Orig Flex | `v1` Orig | Δ Orig | Synth Strict | Synth Flex | `v1` Synth | Δ Synth |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in sorted(gsm_doc["rows"], key=lambda x: -x["synth_strict"]):
            o1 = f"{r['v1_orig_strict']:.1f}" if r.get("v1_orig_strict") is not None else "—"
            s1 = f"{r['v1_synth_strict']:.1f}" if r.get("v1_synth_strict") is not None else "—"
            do = f"{r['delta_orig_vs_v1']:+.1f}" if r.get("delta_orig_vs_v1") is not None else "—"
            ds = f"{r['delta_synth_vs_v1']:+.1f}" if r.get("delta_synth_vs_v1") is not None else "—"
            lines.append(
                f"| {r['label']} | **{r['orig_strict']:.1f}** | {r['orig_flexible']:.1f} | {o1} | {do} | "
                f"**{r['synth_strict']:.2f}** | {r['synth_flexible']:.2f} | {s1} | {ds} |"
            )

    # Per-run drop-in secondary metrics (results/runs/*.json)
    run_rows = [r for r in rows if r.get("source_file", "").startswith("results/runs/")]
    if run_rows:
        lines.extend([
            "",
            "## 5. Individual Drop-In Runs (`results/runs/*.json`)",
            "",
            "| Label | Source File | Experiment Card | 8-Task Avg | Secondary Diagnostics Logged |",
            "|---|---|---|---:|---|",
        ])
        for r in run_rows:
            exp = f"`{r['experiment_config']}`" if r.get("experiment_config") else "—"
            avg = f"{r['top8_average']:.2f}" if r.get("top8_average") is not None else "—"
            sec_count = sum(1 for s in r["scores"].values() if s.get("secondary"))
            lines.append(f"| {r['label']} | `{r['source_file']}` | {exp} | {avg} | {sec_count} tasks |")

    # Tracked Hugging Face checkpoint links
    hf_rows = [r for r in rows if r.get("hf_checkpoint")]
    if hf_rows:
        lines.extend([
            "",
            "## 6. Archived Hugging Face Checkpoints",
            "",
            "| Model | Repository | Branch / Revision |",
            "|---|---|---|",
        ])
        for r in hf_rows:
            hf = r["hf_checkpoint"]
            repo = hf["repo"]
            rev = hf["revision"]
            url = hf.get("url") or f"https://huggingface.co/{repo}/tree/{rev}"
            lines.append(f"| {r['label']} | [`{repo}`](https://huggingface.co/{repo}) | [`{rev}`]({url}) |")

    # Tracked experiment YAML cards
    if cards:
        lines.extend([
            "",
            "## 7. Tracked Experiment Cards (`experiments/*.yaml`)",
            "",
            "| Card | Status | Base Model | Eval Suite | Purpose |",
            "|---|---|---|---|---|",
        ])
        for item in cards:
            d = item["doc"]
            bm = d.get("base_model", {}).get("id", "—")
            es = d.get("eval_suite", {}).get("suite_id", "—")
            lines.append(
                f"| [`{item['file']}`](../{item['file']}) | `{d.get('status', '—')}` | `{bm}` | `{es}` | {d.get('purpose', '—')} |"
            )

    lines.append("")
    return "\n".join(lines)


def process_view(config_path: Path, check: bool, cards: list[dict]) -> list[str]:
    view = json.loads(config_path.read_text(encoding="utf-8"))
    suite = json.loads((REPO_ROOT / view["suite"]).read_text(encoding="utf-8"))
    rows, sources = load_rows(view, suite, REPO_ROOT)

    outputs = view["outputs"]
    stale: list[str] = []
    updated: list[str] = []

    fig_rel = outputs.get("figure")
    if fig_rel:
        fig_path = REPO_ROOT / fig_rel
        if check:
            if not fig_path.exists():
                stale.append(fig_rel)
        else:
            render_chart(view, suite, rows, fig_path)
            updated.append(fig_rel)

    if outputs.get("results_markdown"):
        rel = outputs["results_markdown"]
        res_md_path = REPO_ROOT / rel
        current = res_md_path.read_text(encoding="utf-8")
        new_md = update_marked_section(current, "TABLE1", render_table1_markdown(rows))
        new_md = update_marked_section(new_md, "TABLE2", render_table2_markdown(rows))
        if check:
            if current != new_md:
                stale.append(rel)
        else:
            res_md_path.write_text(new_md, encoding="utf-8")
            updated.append(rel)

    if outputs.get("reference_markdown"):
        rel = outputs["reference_markdown"]
        ref_md_path = REPO_ROOT / rel
        new_ref = render_reference_markdown(view, suite, rows, sources, cards, REPO_ROOT)
        if check:
            if not ref_md_path.exists() or ref_md_path.read_text(encoding="utf-8") != new_ref:
                stale.append(rel)
        else:
            ref_md_path.write_text(new_ref, encoding="utf-8")
            updated.append(rel)

    if outputs.get("merged_json"):
        rel = outputs["merged_json"]
        merged_path = REPO_ROOT / rel
        merged_payload = {
            "schema_version": 1,
            "suite_id": suite["suite_id"],
            "view_config": str(config_path.resolve().relative_to(REPO_ROOT)),
            "sources": sources,
            "exclude_labels": view.get("exclude_labels", []),
            "row_count": len(rows),
            "rows": rows,
        }
        new_json = json.dumps(merged_payload, indent=2, ensure_ascii=False) + "\n"
        if check:
            if not merged_path.exists() or merged_path.read_text(encoding="utf-8") != new_json:
                stale.append(rel)
        else:
            merged_path.write_text(new_json, encoding="utf-8")
            updated.append(rel)

    if not check:
        print(f"Updated {', '.join(updated)} ({len(rows)} models from {config_path.name}).")

    for extra_rel in view.get("extra_views", []):
        stale.extend(process_view(REPO_ROOT / extra_rel, check=check, cards=cards))

    return stale


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs/results-view.json")
    p.add_argument("--check", action="store_true", help="Verify generated text/JSON outputs are up to date without writing.")
    args = p.parse_args()

    cards = validate_experiments(REPO_ROOT)
    stale = process_view(args.config, check=args.check, cards=cards)
    if args.check:
        if stale:
            print("Out-of-date generated files (run `python scripts/render_results.py`): " + ", ".join(stale), file=sys.stderr)
            sys.exit(1)
        print("OK: all generated results outputs match view configs.")


if __name__ == "__main__":
    main()
