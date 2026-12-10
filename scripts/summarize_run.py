"""Aggregate outputs from scripts/run_pretraining_eval.sh using configs/base-cpt-suite-v1.json.

Emits a single row in the exact shared JSON format used by
`results/base-cpt-scores-*.json` (linked to the suite manifest and optional
`experiments/<run>.yaml` card), so results can be appended or compared
programmatically with code-enforced metric definitions.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def latest_lmeval_results(stage_dir: Path) -> dict:
    files = sorted(stage_dir.rglob("results_*.json"))
    if not files:
        return {}
    return json.loads(files[-1].read_text()).get("results", {})


def latest_euroeval_results(stage_dir: Path) -> dict:
    jsonl = stage_dir / "euroeval_benchmark_results.jsonl"
    if not jsonl.exists():
        return {}
    out = {}
    for line in jsonl.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        # EuroEval >=18.5 ("Every Eval Ever" schema 0.2.x)
        if "evaluation_results" in rec:
            ds = rec.get("eval_library", {}).get("additional_details", {}).get("dataset")
            metrics = {}
            for item in rec.get("evaluation_results", []):
                name = item.get("evaluation_name")
                score = item.get("score_details", {}).get("score")
                if name is not None and score is not None:
                    metrics[name] = score
                if ds is None:
                    ds = item.get("source_data", {}).get("dataset_name")
            if ds and metrics:
                out[ds] = metrics
        # Legacy EuroEval JSONL schema
        else:
            ds = rec.get("dataset")
            tot = rec.get("results", {}).get("total", {})
            if ds and tot:
                out[ds] = tot
    return out


def extract_task_score(root: Path, spec: dict, caches: dict) -> dict:
    task = spec["task"]
    stage = spec["stage"]
    metric = spec["primary_metric"]
    scale = float(spec.get("scale", 1.0))
    lib = bool(spec.get("lower_is_better", False))
    proto = spec["protocol"]

    raw_val = None
    secondary = {}

    if stage == "euroeval":
        ee = caches["euroeval"]
        if task in ee and metric in ee[task]:
            raw_val = float(ee[task][metric]) * scale
            for sm in spec.get("secondary_metrics", []):
                if sm in ee[task]:
                    secondary[sm] = round(float(ee[task][sm]) * scale, 4)
    elif stage in ("public", "sib200", "flores", "gsm"):
        if stage == "gsm" and (root / proto / "CTX").exists():
            return {"status": "context", "protocol": proto}
        res = caches[stage]
        subtasks = spec.get("subtasks")
        if subtasks:
            if all(st in res and metric in res[st] for st in subtasks):
                vals = [float(res[st][metric]) * scale for st in subtasks]
                raw_val = sum(vals) / len(vals)
                for sm in spec.get("secondary_metrics", []):
                    if all(sm in res[st] for st in subtasks):
                        svals = [float(res[st][sm]) * scale for st in subtasks]
                        secondary[sm] = round(sum(svals) / len(svals), 4)
                secondary["per_prompt"] = {
                    st: round(float(res[st][metric]) * scale, 4) for st in subtasks
                }
        elif task in res and metric in res[task]:
            raw_val = float(res[task][metric]) * scale
            for sm in spec.get("secondary_metrics", []):
                if sm in res[task]:
                    secondary[sm] = round(float(res[task][sm]) * scale, 4)
    elif stage == "bouquet":
        bq = caches["bouquet"]
        lvl = "sentence_level" if task == "bouquet-sentence" else "paragraph_level"
        if lvl in bq and metric in bq[lvl]:
            raw_val = float(bq[lvl][metric]) * scale
            for sm in spec.get("secondary_metrics", []):
                if sm in bq[lvl]:
                    secondary[sm] = round(float(bq[lvl][sm]) * scale, 4)
    elif stage == "bpb":
        fname = "flores_bpb.json" if task == "lm-bpb" else "holdout_bpb.json"
        fp = root / "bpb" / fname
        if fp.exists():
            data = json.loads(fp.read_text())
            if metric in data:
                raw_val = float(data[metric]) * scale
                for sm in spec.get("secondary_metrics", []):
                    if sm in data:
                        secondary[sm] = round(float(data[sm]) * scale, 4)

    if raw_val is None:
        return {"status": "missing", "protocol": proto}

    entry = {
        "status": "complete",
        "metric": metric,
        "value": round(raw_val, 4),
        "lower_is_better": lib,
        "protocol": proto,
    }
    if secondary:
        entry["secondary"] = secondary
    return entry


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--suite",
        type=Path,
        default=repo_root / "configs" / "base-cpt-suite-v3.json",
    )
    p.add_argument("--model-id", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--experiment", type=Path, default=None)
    p.add_argument("--hf-repo", default=None, help="Optional HF repo ID (e.g. openeurollm/prelude-fo-base)")
    p.add_argument("--hf-revision", default=None, help="Optional HF branch/revision name")
    args = p.parse_args()

    suite = json.loads(args.suite.read_text())
    root = args.output_dir

    sib_proto = next(
        (t["protocol"] for t in suite["tasks"] if t["stage"] == "sib200"),
        "sib200-7shot-v2",
    )
    gsm_proto = next(
        (t["protocol"] for t in suite["tasks"] if t["stage"] == "gsm"),
        "gsm-symbolic-cot-8shot-v2",
    )
    bq_file = root / "bouquet" / "scores.json"
    caches = {
        "euroeval": latest_euroeval_results(root / "euroeval-fork-v5-rstrip"),
        "public": latest_lmeval_results(root / "public-harness-v2"),
        "sib200": latest_lmeval_results(root / sib_proto),
        "flores": latest_lmeval_results(root / "flores200-reference-v1"),
        "gsm": latest_lmeval_results(root / gsm_proto),
        "bouquet": json.loads(bq_file.read_text()).get("subsets", {}) if bq_file.exists() else {},
    }

    scores = {}
    for spec in suite["tasks"]:
        scores[spec["task"]] = extract_task_score(root, spec, caches)

    avg_tasks = suite.get("average_tasks") or suite.get("top8_average_tasks") or []
    avg_key = suite.get("average_key", "top8_average")
    avg_label = suite.get("average_label", "8-task average")
    if avg_tasks and all(scores.get(t, {}).get("status") == "complete" for t in avg_tasks):
        avg_val = round(sum(scores[t]["value"] for t in avg_tasks) / len(avg_tasks), 2)
    else:
        avg_val = None

    row = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "suite_id": suite["suite_id"],
        "experiment_config": str(args.experiment) if args.experiment else None,
        "label": args.label or root.name,
        "model_id": args.model_id or root.name,
        avg_key: avg_val,
        "scores": scores,
    }
    if args.hf_repo and args.hf_revision:
        row["hf_checkpoint"] = {
            "repo": args.hf_repo,
            "revision": args.hf_revision,
            "url": f"https://huggingface.co/{args.hf_repo}/tree/{args.hf_revision}",
        }

    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n")

    print(f"\n=== Faroese Eval Summary ({suite['suite_id']}) ===")
    if avg_val is not None:
        print(f"  {avg_label:34s}: {avg_val:.2f}")
    for spec in suite["tasks"]:
        t = spec["task"]
        s = scores[t]
        disp = f"{s['value']:.4f}" if s["status"] == "complete" else s["status"]
        arrow = "↓" if spec["lower_is_better"] else "↑"
        print(f"  {spec['label']:34s}: {disp:>10s}  ({spec['primary_metric']} {arrow})")
    print(f"\nSaved shared-format record -> {summary_path}")


if __name__ == "__main__":
    main()
