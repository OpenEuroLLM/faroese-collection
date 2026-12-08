"""Reconstruct shared-text Faroese BPB holdout splits from zero-text index manifests.

No corpus text is stored or redistributed in this repository. Instead, the
index files under `configs/bpb-holdouts/` pin upstream dataset revisions, shard
checksums, row indices, and per-document SHA-256 digests so anyone can
reconstruct the exact frozen evaluation JSONL locally:

  - `flores-fo-lm-v1`: 256 Faroese sentences (35,552 UTF-8 bytes) from public
    `facebook/flores` (`dev` split).
  - `hplt4-fo-lm-v1`: 3,103 Faroese documents (5,909,732 UTF-8 bytes) from
    public HPLT 4.0 clean `fao_Latn` shards.

Examples:
  python scripts/reconstruct_bpb_holdouts.py --dataset flores --output-dir data/bpb-holdouts
  python scripts/reconstruct_bpb_holdouts.py --dataset hplt4 --hplt4-dir /path/to/hplt4/fao_Latn --output-dir data/bpb-holdouts
  python scripts/reconstruct_bpb_holdouts.py --dataset all --output-dir data/bpb-holdouts
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FLORES_INDEX = REPO_ROOT / "configs/bpb-holdouts/flores-fo-lm-v1-index.json"
DEFAULT_HPLT4_INDEX = REPO_ROOT / "configs/bpb-holdouts/hplt4-fo-lm-v1-index.json"


def file_digest(path: Path, algorithm: str) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, algorithm).hexdigest()


def reconstruct_flores(index_path: Path, out_path: Path) -> dict:
    from datasets import load_dataset

    index = json.loads(index_path.read_text(encoding="utf-8"))
    src = index["source"]
    ds = load_dataset(
        src["dataset"],
        src["config"],
        split=src["split"],
        revision=src["revision"],
    )
    field = src["text_field"]

    docs = []
    total_bytes = 0
    for rec in index["records"]:
        text = ds[rec["row"]][field]
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if sha != rec["text_sha256"]:
            raise ValueError(
                f"FLORES text_sha256 mismatch for {rec['id']} (row {rec['row']}): "
                f"got {sha}, expected {rec['text_sha256']}"
            )
        docs.append({"id": rec["id"], "text": text, "text_sha256": sha})
        total_bytes += len(text.encode("utf-8"))

    if len(docs) != index["documents"] or total_bytes != index["utf8_bytes"]:
        raise ValueError(
            f"FLORES aggregate mismatch: got {len(docs)} docs / {total_bytes} bytes, "
            f"expected {index['documents']} docs / {index['utf8_bytes']} bytes"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return {
        "dataset": index["id"],
        "output": str(out_path),
        "documents": len(docs),
        "utf8_bytes": total_bytes,
        "output_sha256": file_digest(out_path, "sha256"),
    }


def ensure_shard(shard: dict, shard_dir: Path, allow_download: bool) -> Path:
    path = shard_dir / shard["filename"]
    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"Missing HPLT4 shard {path}; pass --hplt4-dir or omit --no-download"
            )
        shard_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"Downloading {shard['url']} -> {path} ({shard['bytes']:,} bytes)...")
        urllib.request.urlretrieve(shard["url"], tmp)
        tmp.replace(path)
    return path


def reconstruct_hplt4(
    index_path: Path,
    out_path: Path,
    shard_dir: Path,
    allow_download: bool,
) -> dict:
    import zstandard

    index = json.loads(index_path.read_text(encoding="utf-8"))
    by_shard: dict[str, dict[int, dict]] = {}
    by_sha: dict[str, dict] = {}
    for rec in index["records"]:
        by_shard.setdefault(rec["shard"], {})[rec["row"]] = rec
        by_sha[rec["text_sha256"]] = rec

    found: dict[str, dict] = {}
    need_fallback = False

    for shard in index["source"]["shards"]:
        path = ensure_shard(shard, shard_dir, allow_download=allow_download)
        actual_sha = file_digest(path, "sha256")
        exact_shard = actual_sha == shard["sha256"]
        if not exact_shard:
            print(
                f"Warning: {shard['filename']} sha256 differs from pinned snapshot; "
                "falling back to text_sha256 matching across shard."
            )
            need_fallback = True

        wanted_rows = by_shard.get(shard["filename"], {})
        if exact_shard and not wanted_rows:
            continue

        with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            for row_num, raw_line in enumerate(io.BufferedReader(stream), 1):
                if exact_shard and not need_fallback:
                    rec = wanted_rows.get(row_num)
                    if rec is None:
                        continue
                    obj = json.loads(raw_line)
                    text = obj["text"]
                    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if sha != rec["text_sha256"]:
                        raise ValueError(
                            f"HPLT4 text_sha256 mismatch at {shard['filename']}:{row_num}"
                        )
                    found[rec["id"]] = {
                        "id": rec["id"],
                        "text": text,
                        "text_sha256": sha,
                    }
                    if len(found) == index["documents"]:
                        break
                else:
                    obj = json.loads(raw_line)
                    text = obj["text"]
                    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    rec = by_sha.get(sha)
                    if rec is not None and rec["id"] not in found:
                        found[rec["id"]] = {
                            "id": rec["id"],
                            "text": text,
                            "text_sha256": sha,
                        }

    if len(found) != index["documents"]:
        missing = [r["id"] for r in index["records"] if r["id"] not in found]
        raise ValueError(
            f"Reconstructed {len(found)}/{index['documents']} HPLT4 docs; "
            f"{len(missing)} missing (first: {missing[:3]})"
        )

    ordered = [found[rec["id"]] for rec in index["records"]]
    total_bytes = sum(len(doc["text"].encode("utf-8")) for doc in ordered)
    if total_bytes != index["utf8_bytes"]:
        raise ValueError(
            f"HPLT4 UTF-8 byte count mismatch: got {total_bytes}, expected {index['utf8_bytes']}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in ordered:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    out_sha = file_digest(out_path, "sha256")
    expected_sha = index.get("expected_jsonl_sha256")
    if expected_sha and out_sha != expected_sha:
        raise ValueError(
            f"Reconstructed HPLT4 JSONL sha256 mismatch: got {out_sha}, expected {expected_sha}"
        )

    return {
        "dataset": index["id"],
        "output": str(out_path),
        "documents": len(ordered),
        "utf8_bytes": total_bytes,
        "output_sha256": out_sha,
        "exact_sha256_verified": bool(expected_sha and out_sha == expected_sha),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=("flores", "hplt4", "all"),
        default="all",
        help="Which shared-text BPB holdout split(s) to reconstruct.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/bpb-holdouts"),
        help="Directory where reconstructed JSONL files are written.",
    )
    p.add_argument(
        "--flores-index",
        type=Path,
        default=DEFAULT_FLORES_INDEX,
    )
    p.add_argument(
        "--hplt4-index",
        type=Path,
        default=DEFAULT_HPLT4_INDEX,
    )
    p.add_argument(
        "--hplt4-dir",
        type=Path,
        default=None,
        help="Existing directory containing HPLT4 clean fao_Latn *.jsonl.zst shards (skips download).",
    )
    p.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading missing HPLT4 shards.",
    )
    args = p.parse_args()

    results = []
    if args.dataset in ("flores", "all"):
        results.append(
            reconstruct_flores(
                args.flores_index, args.output_dir / "flores-fo-lm-v1/documents.jsonl"
            )
        )
    if args.dataset in ("hplt4", "all"):
        shard_dir = args.hplt4_dir or (args.output_dir / ".hplt4-shards")
        results.append(
            reconstruct_hplt4(
                args.hplt4_index,
                args.output_dir / "hplt4-fo-lm-v1/documents.jsonl",
                shard_dir=shard_dir,
                allow_download=not args.no_download,
            )
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
