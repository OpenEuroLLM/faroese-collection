"""Reference FP32 UTF-8 bits-per-byte (BPB) scorer for shared-text evaluation.

Scores each document independently (resetting context between documents) using
sliding windows with stride, an unscored BOS/EOS prefix token, and a UTF-8 byte
denominator so scores are directly comparable across tokenizers.

Input JSONL expects one JSON object per line with a `text` field (configurable
via `--text-field`).
"""

import argparse
import json
import math
from pathlib import Path


def score_document_nll(
    model,
    input_ids: list[int],
    prefix_id: int,
    max_length: int,
    stride: int,
    device: str,
) -> tuple[float, int]:
    import torch
    import torch.nn.functional as F

    seq = [prefix_id] + input_ids
    total_nll = 0.0
    total_scored = 0
    prev_end = 1  # position 0 is the unscored prefix token

    for begin in range(0, len(seq), stride):
        end = min(begin + max_length, len(seq))
        target_start = max(prev_end, begin + 1)
        if target_start >= end:
            break
        window = torch.tensor([seq[begin:end]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(window).logits[0, :-1, :].float()
            targets = window[0, 1:]
            loss = F.cross_entropy(logits, targets, reduction="none")
        rel_start = target_start - begin - 1
        scored = loss[rel_start:]
        total_nll += float(scored.sum().item())
        total_scored += int(scored.numel())
        prev_end = end
        if end == len(seq):
            break

    return total_nll, total_scored


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--text-field", default="text")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    model.eval()

    prefix_id = tokenizer.bos_token_id
    if prefix_id is None:
        prefix_id = tokenizer.eos_token_id
    if prefix_id is None:
        raise ValueError("Tokenizer has neither bos_token_id nor eos_token_id")

    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    n_docs = 0

    for line in args.input_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text = json.loads(line)[args.text_field]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        nll, scored = score_document_nll(
            model, ids, prefix_id, args.max_length, args.stride, device
        )
        total_nll += nll
        total_tokens += scored
        total_bytes += len(text.encode("utf-8"))
        n_docs += 1

    bpb = (total_nll / math.log(2.0)) / total_bytes
    result = {
        "model": args.model,
        "documents": n_docs,
        "utf8_bytes": total_bytes,
        "scored_tokens": total_tokens,
        "total_nll_nats": total_nll,
        "utf8_bpb": bpb,
        "max_length": args.max_length,
        "stride": args.stride,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
