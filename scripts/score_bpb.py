"""Reference FP32 UTF-8 bits-per-byte (BPB) scorer for shared-text evaluation.

Scores each document independently (resetting context between documents) using
sliding windows with stride, an unscored BOS/EOS prefix token, and a UTF-8 byte
denominator so scores are directly comparable across models and tokenizers.

Supports either:
  - `--flores-devtest` (loads first N Faroese sentences from `facebook/flores`
    `devtest`, default N=256, zero local preparation required), or
  - `--input-jsonl <path>` (one JSON object per line with `--text-field`).
"""

import argparse
import json
import math
from pathlib import Path

FLORES_REPO = "facebook/flores"
FLORES_REV = "71abf77d8b7beb5cfef59898d6b24d92ab7654fc"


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


def load_texts(args) -> tuple[list[str], str]:
    if args.flores_devtest:
        from datasets import load_dataset

        ds = load_dataset(
            FLORES_REPO,
            "eng_Latn-fao_Latn",
            split="devtest",
            revision=FLORES_REV,
            trust_remote_code=True,
        )
        limit = args.limit if args.limit is not None else 256
        texts = [ds[i]["sentence_fao_Latn"] for i in range(min(limit, len(ds)))]
        return texts, f"{FLORES_REPO}@{FLORES_REV}:devtest[:{len(texts)}]"

    texts = []
    for line in args.input_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            texts.append(json.loads(line)[args.text_field])
    if args.limit is not None:
        texts = texts[: args.limit]
    return texts, str(args.input_jsonl)


def load_model(model_path: str, device: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(model_path)
    if type(config) in AutoModelForCausalLM._model_mapping:
        loader = AutoModelForCausalLM
    elif type(config) in AutoModelForImageTextToText._model_mapping:
        loader = AutoModelForImageTextToText
    else:
        loader = AutoModelForCausalLM
    model = loader.from_pretrained(
        model_path, torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    model.eval()
    return model


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--flores-devtest", action="store_true")
    src.add_argument("--input-jsonl", type=Path)
    p.add_argument("--text-field", default="text")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, device)

    prefix_id = tokenizer.bos_token_id
    if prefix_id is None:
        prefix_id = tokenizer.eos_token_id
    if prefix_id is None:
        raise ValueError("Tokenizer has neither bos_token_id nor eos_token_id")

    texts, source_label = load_texts(args)
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    n_docs = 0

    for text in texts:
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
        "source": source_label,
        "documents": n_docs,
        "utf8_bytes": total_bytes,
        "scored_tokens": total_tokens,
        "total_nll_nats": total_nll,
        "utf8_bpb": round(bpb, 6),
        "token_perplexity": round(math.exp(total_nll / total_tokens), 4),
        "max_length": args.max_length,
        "stride": args.stride,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
