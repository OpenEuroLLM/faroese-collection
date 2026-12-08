"""Aggregate outputs from scripts/run_pretraining_eval.sh into summary.json."""

import argparse
import json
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
        ds = rec.get("dataset")
        tot = rec.get("results", {}).get("total", {})
        if ds:
            out[ds] = tot
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    root = args.output_dir

    metrics: dict[str, float | str | None] = {}

    # 1. EuroEval (4 tasks)
    ee = latest_euroeval_results(root / "euroeval-fork-v5-rstrip")
    for ds, key, name in [
        ("fosent", "test_mcc", "fosent_mcc"),
        ("foqa", "test_f1", "foqa_f1"),
        ("faroese-semantic-relations", "test_mcc", "semrel_mcc"),
        ("faroese-metaphorical-explanations", "test_mcc", "metaphor_mcc"),
    ]:
        if ds in ee and key in ee[ds]:
            metrics[name] = round(float(ee[ds][key]), 2)

    # 2. Public harness (MultiBLiMP + PIQA x2)
    pub = latest_lmeval_results(root / "public-harness-v2")
    for task, mkey, name in [
        ("multiblimp_fao", "acc,none", "multiblimp_acc"),
        ("global_piqa_parallel_cloze_fao_latn", "acc_bytes,none", "piqa_parallel_acc_bytes"),
        ("global_piqa_nonparallel_cloze_fao_latn", "acc_bytes,none", "piqa_nonparallel_acc_bytes"),
    ]:
        if task in pub and mkey in pub[task]:
            metrics[name] = round(float(pub[task][mkey]) * 100.0, 2)

    # 3. SIB-200 7-shot
    sib = latest_lmeval_results(root / "sib200-7shot-v1")
    if "sib200_fao_Latn_7shot" in sib and "acc,none" in sib["sib200_fao_Latn_7shot"]:
        metrics["sib200_7shot_acc"] = round(float(sib["sib200_fao_Latn_7shot"]["acc,none"]) * 100.0, 2)

    # 4. Descriptive 8-task average (requires all 8)
    top8_keys = [
        "fosent_mcc",
        "foqa_f1",
        "semrel_mcc",
        "metaphor_mcc",
        "multiblimp_acc",
        "piqa_parallel_acc_bytes",
        "piqa_nonparallel_acc_bytes",
        "sib200_7shot_acc",
    ]
    if all(isinstance(metrics.get(k), (int, float)) for k in top8_keys):
        metrics["top8_average"] = round(sum(float(metrics[k]) for k in top8_keys) / 8.0, 2)

    # 5. FLORES-200 (corpus chrF)
    fl = latest_lmeval_results(root / "flores200-reference-v1")
    for task, name in [
        ("reference_flores200_eng_Latn_fao_Latn", "flores_en_fo_chrf"),
        ("reference_flores200_fao_Latn_eng_Latn", "flores_fo_en_chrf"),
    ]:
        if task in fl and "chrf,none" in fl[task]:
            metrics[name] = round(float(fl[task]["chrf,none"]), 2)

    # 6. BOUQuET (corpus chrF & native sentence-mean chrF++)
    bq_file = root / "bouquet" / "scores.json"
    if bq_file.exists():
        bq = json.loads(bq_file.read_text()).get("subsets", {})
        for lvl, prefix in [("sentence_level", "bouquet_sent"), ("paragraph_level", "bouquet_para")]:
            if lvl in bq:
                metrics[f"{prefix}_chrf"] = round(float(bq[lvl]["corpus_chrf"]), 2)
                metrics[f"{prefix}_chrfpp"] = round(float(bq[lvl]["sentence_mean_chrfpp"]), 2)

    # 7. GSM-Symbolic 8-shot
    gsm_ctx = root / "gsm-symbolic-cot-8shot-v1" / "CTX"
    if gsm_ctx.exists():
        metrics["gsm_orig_strict"] = "CTX"
        metrics["gsm_synth_strict"] = "CTX"
    else:
        gsm = latest_lmeval_results(root / "gsm-symbolic-cot-8shot-v1")
        for task, name in [
            ("gsm_symbolic_fao_orig_cot", "gsm_orig_strict"),
            ("gsm_symbolic_fao_synth_cot", "gsm_synth_strict"),
        ]:
            if task in gsm and "exact_match,strict-match" in gsm[task]:
                metrics[name] = round(float(gsm[task]["exact_match,strict-match"]) * 100.0, 2)

    # 8. Shared-text BPB
    for fname, name in [
        ("flores_bpb.json", "flores_bpb"),
        ("holdout_bpb.json", "holdout_bpb"),
    ]:
        fp = root / "bpb" / fname
        if fp.exists():
            metrics[name] = round(float(json.loads(fp.read_text())["utf8_bpb"]), 4)

    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print("\n=== Faroese Base/CPT Eval Summary ===")
    for k, v in metrics.items():
        print(f"  {k:28s}: {v}")
    print(f"\nSaved -> {summary_path}")


if __name__ == "__main__":
    main()
