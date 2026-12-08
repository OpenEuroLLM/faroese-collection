"""Standalone 5-shot BOUQuET EN->FO base-model evaluation via vLLM + sacrebleu.

Evaluates `facebook/bouquet` (pinned rev d94056ea) EN->FO `dev` split:
  - sentence_level (504 sentences)
  - paragraph_level (120 paragraphs)

Uses 5 deterministic English->Faroese demonstrations from `facebook/flores`
(`dev` split, seed 4242), greedy vLLM completion (`stop=["\nEnglish:"]`,
`max_tokens=1024`), and reports both:
  - corpus chrF (`word_order=0`, beta=2)
  - native sentence-mean chrF++ (`word_order=2`, beta=2)
"""

import argparse
import json
import random
import statistics
from pathlib import Path

BOUQUET_REPO = "facebook/bouquet"
BOUQUET_REV = "d94056ead369e36842c65bc44b14bd06f1e95e98"
FLORES_REPO = "facebook/flores"
FLORES_REV = "71abf77d8b7beb5cfef59898d6b24d92ab7654fc"


def load_demos(num_shots: int = 5, seed: int = 4242) -> list[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset(
        FLORES_REPO,
        "eng_Latn-fao_Latn",
        split="dev",
        revision=FLORES_REV,
        trust_remote_code=True,
    )
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    return [
        (ds[i]["sentence_eng_Latn"].strip(), ds[i]["sentence_fao_Latn"].strip())
        for i in idxs[:num_shots]
    ]


def load_bouquet_subset(level: str) -> list[dict]:
    from datasets import load_dataset

    data_file = f"benchmark_data/{level}/dev/eng_Latn-fao_Latn.parquet"
    ds = load_dataset(
        "parquet",
        data_files=f"hf://datasets/{BOUQUET_REPO}@{BOUQUET_REV}/{data_file}",
        split="train",
    )
    return list(ds)


def build_prompts(rows: list[dict], demos: list[tuple[str, str]]) -> list[str]:
    prefix = "\n\n".join(f"English: {en}\nFaroese: {fo}" for en, fo in demos)
    return [f"{prefix}\n\nEnglish: {r['src_text'].strip()}\nFaroese:" for r in rows]


def score_predictions(preds: list[str], refs: list[str]) -> dict:
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=0, beta=2)
    chrfpp = CHRF(word_order=2, beta=2)
    corpus_chrf = chrf.corpus_score(preds, [refs]).score
    corpus_chrfpp = chrfpp.corpus_score(preds, [refs]).score
    sent_mean_chrf = statistics.fmean(
        chrf.sentence_score(p, [r]).score for p, r in zip(preds, refs, strict=True)
    )
    sent_mean_chrfpp = statistics.fmean(
        chrfpp.sentence_score(p, [r]).score for p, r in zip(preds, refs, strict=True)
    )
    return {
        "n": len(preds),
        "corpus_chrf": round(corpus_chrf, 4),
        "corpus_chrfpp": round(corpus_chrfpp, 4),
        "sentence_mean_chrf": round(sent_mean_chrf, 4),
        "sentence_mean_chrfpp": round(sent_mean_chrfpp, 4),
    }


def main() -> None:
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--language-model-only", action="store_true")
    args = p.parse_args()

    demos = load_demos(num_shots=5, seed=args.seed)
    llm_kwargs = {
        "model": args.model,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "seed": args.seed,
    }
    if args.language_model_only:
        llm_kwargs["language_model_only"] = True

    llm = LLM(**llm_kwargs)
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop=["\nEnglish:"],
        seed=args.seed,
    )

    results = {"model": args.model, "dataset": BOUQUET_REPO, "revision": BOUQUET_REV, "subsets": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for level in ("sentence_level", "paragraph_level"):
        rows = load_bouquet_subset(level)
        prompts = build_prompts(rows, demos)
        outputs = llm.generate(prompts, params)
        preds = [o.outputs[0].text.strip() for o in outputs]
        refs = [r["tgt_text"].strip() for r in rows]
        results["subsets"][level] = score_predictions(preds, refs)

    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
