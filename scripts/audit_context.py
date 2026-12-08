"""Preflight audit: verify task loading and context capacity before GPU inference."""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    from lm_eval.tasks import TaskManager
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-limit", type=int, default=8192)
    args = parser.parse_args()

    profile = json.loads(args.profile.read_text())
    expected = [r["task"] for r in profile["tasks"]]
    manager = TaskManager(include_path=args.tasks)
    tasks = manager.load(expected)["tasks"]
    if set(tasks) != set(expected):
        raise ValueError(f"Task discovery incomplete: got {sorted(tasks)}, expected {sorted(expected)}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=Path(args.model).is_dir()
    )
    rows = []
    for name, task in tasks.items():
        task.set_config("num_fewshot", profile.get("num_fewshot", 0))
        task.set_fewshot_seed(4242)
        task.build_all_requests(rank=0, world_size=1)
        lengths, prompt_hashes = [], []
        seen_docs = set()
        for instance in task.instances:
            context, continuation = instance.arguments
            if profile.get("max_gen_toks") is not None or profile.get("num_fewshot") == 5:
                if instance.request_type != "generate_until":
                    raise ValueError("Expected native generate_until request")
                length = len(tokenizer.encode(context)) + 1 + profile["max_gen_toks"]
                prompt_hashes.append(hashlib.sha256(context.encode()).hexdigest())
            else:
                if instance.request_type != "loglikelihood":
                    raise ValueError("Expected native loglikelihood request")
                length = len(tokenizer.encode(context + continuation)) + 1
                if profile.get("num_fewshot") == 7 and instance.doc_id not in seen_docs:
                    prompt_hashes.append(hashlib.sha256(context.encode()).hexdigest())
                    seen_docs.add(instance.doc_id)
            lengths.append(length)
        if not lengths or max(lengths) >= args.context_limit:
            raise ValueError(
                f"Task {name} exceeds context limit {args.context_limit}: max={max(lengths) if lengths else 0}"
            )
        rows.append(
            {
                "task": name,
                "documents": len(task.test_docs()),
                "prompt_hashes": prompt_hashes,
                "requests": len(lengths),
                "max_combined_tokens_plus_prefix_allowance": max(lengths),
                "dataset_revision": task.config.dataset_kwargs.get("revision"),
                "split": task.config.test_split,
            }
        )

    result = {
        "context_limit": args.context_limit,
        "num_fewshot": profile.get("num_fewshot", 0),
        "tasks": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
