#!/usr/bin/env python3
"""Decontaminate Faroese training corpora against frozen evaluation holdouts.

Removes training documents that match the frozen shared-text BPB holdouts
(`hplt4-fo-lm-v1` and/or `flores-fo-lm-v1`) or any user-supplied extra holdout
files (e.g., `fineweb-2` `test` split) using four deterministic layers:

  1. Exact record ID (`hplt_id` / `id` from `hplt4-fo-lm-v1-index.json`)
  2. Exact raw UTF-8 `text_sha256` and NFC + whitespace-normalized `text_sha256`
  3. Canonical page URL match (when URLs are available in the input and holdout)
  4. Exact token-set Jaccard >= threshold (default 0.80) via a 100%-recall
     rarest-token prefix inverted index (matches the Prelude CPT holdout policy
     without needing external MinHash C extensions)
  5. Optional normalized substring check against short holdout sentences such
     as `flores-fo-lm-v1` (256 FLORES dev sentences, length >= 40 chars)

Supports `.jsonl`, `.jsonl.gz`, `.jsonl.zst`, and `.parquet` inputs and outputs
(single file or whole directory of shards).

Examples:
  # Audit a corpus against the HPLT4 index without downloading shards (exact ID + SHA-256)
  python scripts/decontaminate_holdout.py \\
    --input /path/to/faroese_train.parquet \\
    --dry-run

  # Full decontamination (exact + normalized + URL + Jaccard >= 0.8 + FLORES substrings)
  python scripts/reconstruct_bpb_holdouts.py --dataset all --output-dir data/bpb-holdouts
  python scripts/decontaminate_holdout.py \\
    --input /path/to/faroese_shards/ \\
    --output /path/to/faroese_shards_clean/ \\
    --hplt4-holdout data/bpb-holdouts/hplt4-fo-lm-v1/documents.jsonl \\
    --flores-holdout data/bpb-holdouts/flores-fo-lm-v1/documents.jsonl \\
    --report /path/to/decontam-report.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HPLT4_INDEX = REPO_ROOT / "configs/bpb-holdouts/hplt4-fo-lm-v1-index.json"
DEFAULT_FLORES_INDEX = REPO_ROOT / "configs/bpb-holdouts/flores-fo-lm-v1-index.json"

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src"})
SUPPORTED_SUFFIXES = (".jsonl.zst", ".jsonl.gz", ".jsonl", ".parquet")


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def raw_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def tokenize_set(text: str) -> frozenset[str]:
    return frozenset(TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower()))


def canonicalize_url(url: str) -> str | None:
    if not url or not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    if "://" not in raw:
        raw = "https://" + raw
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if not host:
        return None
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    if port in (None, 80, 443):
        netloc = host
    else:
        netloc = f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    query_items = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in TRACKING_QUERY_KEYS
        and not any(k.lower().startswith(p) for p in TRACKING_QUERY_PREFIXES)
    ]
    query_items.sort()
    query = urlencode(query_items, doseq=True)
    # Collapse http/https so protocol differences do not evade URL matching.
    return urlunsplit(("https", netloc, path, query, ""))


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    name = path.name.lower()
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                yield row
    elif name.endswith(".jsonl.zst"):
        import zstandard

        with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            for line in io.BufferedReader(stream):
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif name.endswith(".jsonl"):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
    else:
        raise ValueError(f"Unsupported file format: {path}")


class RecordWriter:
    """Streaming writer supporting `.jsonl`, `.jsonl.gz`, `.jsonl.zst`, and `.parquet`."""

    def __init__(self, path: Path, parquet_schema: Any = None, batch_size: int = 4096):
        self.path = path
        self.name = path.name.lower()
        self.parquet_schema = parquet_schema
        self.batch_size = batch_size
        self._fh: Any = None
        self._raw_fh: Any = None
        self._zstd_stream: Any = None
        self._pq_writer: Any = None
        self._pq_buffer: list[dict[str, Any]] = []
        self.written = 0

    def __enter__(self) -> "RecordWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.name.endswith(".parquet"):
            pass  # lazily initialized on first batch (or empty schema on exit)
        elif self.name.endswith(".jsonl.zst"):
            import zstandard

            self._raw_fh = self.path.open("wb")
            self._zstd_stream = zstandard.ZstdCompressor(level=3).stream_writer(self._raw_fh)
            self._fh = io.TextIOWrapper(self._zstd_stream, encoding="utf-8")
        elif self.name.endswith(".jsonl.gz"):
            self._fh = gzip.open(self.path, "wt", encoding="utf-8")
        elif self.name.endswith(".jsonl"):
            self._fh = self.path.open("w", encoding="utf-8")
        else:
            raise ValueError(f"Unsupported output format: {self.path}")
        return self

    def write(self, record: dict[str, Any]) -> None:
        self.written += 1
        if self.name.endswith(".parquet"):
            self._pq_buffer.append(record)
            if len(self._pq_buffer) >= self.batch_size:
                self._flush_parquet()
        else:
            self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _flush_parquet(self) -> None:
        if not self._pq_buffer:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(self._pq_buffer, schema=self.parquet_schema)
        if self._pq_writer is None:
            self._pq_writer = pq.ParquetWriter(self.path, table.schema)
        self._pq_writer.write_table(table)
        self._pq_buffer.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.name.endswith(".parquet"):
            if exc_type is None:
                self._flush_parquet()
                if self._pq_writer is None and self.parquet_schema is not None:
                    import pyarrow as pa
                    import pyarrow.parquet as pq

                    empty = pa.Table.from_pylist([], schema=self.parquet_schema)
                    self._pq_writer = pq.ParquetWriter(self.path, empty.schema)
                    self._pq_writer.write_table(empty)
            if self._pq_writer is not None:
                self._pq_writer.close()
        else:
            if self._fh is not None:
                self._fh.close()
            if self._raw_fh is not None:
                self._raw_fh.close()


@dataclass
class HoldoutIndex:
    """In-memory multi-layer decontamination index over frozen holdouts."""

    jaccard_threshold: float = 0.80
    min_jaccard_tokens: int = 10
    min_substring_chars: int = 40
    exact_ids: set[str] = field(default_factory=set)
    raw_hashes: set[str] = field(default_factory=set)
    norm_hashes: set[str] = field(default_factory=set)
    canonical_urls: set[str] = field(default_factory=set)
    token_sets: list[frozenset[str]] = field(default_factory=list)
    token_set_labels: list[str] = field(default_factory=list)
    substrings: list[str] = field(default_factory=list)
    _prefix_index: dict[str, list[int]] = field(default_factory=dict)
    _sub_buckets: dict[str, list[str]] = field(default_factory=dict)
    _anchor_len: int = 24
    _finalized: bool = False

    def add_index_manifest(self, index_path: Path) -> int:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        count = 0
        for rec in data.get("records", []):
            if rec.get("id"):
                self.exact_ids.add(str(rec["id"]))
            if rec.get("hplt_id"):
                self.exact_ids.add(str(rec["hplt_id"]))
            if rec.get("text_sha256"):
                self.raw_hashes.add(str(rec["text_sha256"]))
            count += 1
        return count

    def add_hplt4_shard_urls(self, index_path: Path, shard_dir: Path) -> int:
        """Extract canonical URLs (`u` field) for holdout rows from local HPLT4 shards."""
        import zstandard

        data = json.loads(index_path.read_text(encoding="utf-8"))
        by_shard: dict[str, set[int]] = {}
        wanted_hashes: set[str] = set()
        for rec in data.get("records", []):
            by_shard.setdefault(rec["shard"], set()).add(int(rec["row"]))
            wanted_hashes.add(rec["text_sha256"])

        added = 0
        for shard in data.get("source", {}).get("shards", []):
            shard_path = shard_dir / shard["filename"]
            wanted_rows = by_shard.get(shard["filename"])
            if not wanted_rows or not shard_path.exists():
                continue
            with shard_path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(
                raw
            ) as stream:
                for row_num, raw_line in enumerate(io.BufferedReader(stream), 1):
                    if row_num not in wanted_rows:
                        continue
                    obj = json.loads(raw_line)
                    text = obj.get("text", "")
                    if raw_sha256(text) not in wanted_hashes:
                        continue
                    url = obj.get("u") or obj.get("url")
                    canon = canonicalize_url(url) if url else None
                    if canon:
                        self.canonical_urls.add(canon)
                        added += 1
        return added

    def add_holdout_file(
        self,
        path: Path,
        *,
        label: str,
        text_field: str = "text",
        url_fields: Iterable[str] = ("url", "u"),
        index_for_jaccard: bool = True,
        index_for_substring: bool = False,
    ) -> int:
        count = 0
        for row in iter_records(path):
            text = row.get(text_field)
            if not isinstance(text, str) or not text:
                continue
            if row.get("hplt_id"):
                self.exact_ids.add(str(row["hplt_id"]))
            elif row.get("id") and len(str(row["id"])) >= 16:
                self.exact_ids.add(str(row["id"]))
            self.raw_hashes.add(raw_sha256(text))
            norm = normalize_text(text)
            self.norm_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            for uf in url_fields:
                if uf in row and row[uf]:
                    canon = canonicalize_url(str(row[uf]))
                    if canon:
                        self.canonical_urls.add(canon)
            if index_for_jaccard:
                toks = tokenize_set(text)
                if len(toks) >= self.min_jaccard_tokens:
                    self.token_sets.append(toks)
                    self.token_set_labels.append(label)
            if index_for_substring and len(norm) >= self.min_substring_chars:
                self.substrings.append(norm.lower())
            count += 1
        return count

    def finalize(self) -> None:
        """Build 100%-recall rarest-token prefix index and substring anchor buckets."""
        self._prefix_index.clear()
        if self.token_sets and 0.0 < self.jaccard_threshold <= 1.0:
            df: Counter[str] = Counter()
            for toks in self.token_sets:
                df.update(toks)
            tau = self.jaccard_threshold
            for doc_idx, toks in enumerate(self.token_sets):
                n = len(toks)
                min_overlap = math.ceil(tau * n - 1e-12)
                prefix_len = min(n, n - min_overlap + 1)
                ordered = sorted(toks, key=lambda t: (df[t], t))
                for tok in ordered[:prefix_len]:
                    self._prefix_index.setdefault(tok, []).append(doc_idx)

        self._sub_buckets.clear()
        if self.substrings:
            # Index a fixed-length anchor slice from each holdout sentence; any
            # document containing the full sentence must contain its anchor.
            for s in sorted(set(self.substrings)):
                anchor = s[: self._anchor_len]
                self._sub_buckets.setdefault(anchor, []).append(s)

        self._finalized = True

    def match_reason(
        self,
        row: dict[str, Any],
        *,
        text_field: str = "text",
        id_fields: Iterable[str] = ("id", "hplt_id"),
        url_fields: Iterable[str] = ("url", "u"),
        check_jaccard: bool = True,
        check_substrings: bool = True,
    ) -> str | None:
        if not self._finalized:
            self.finalize()

        # 1. Exact ID match
        if self.exact_ids:
            for field_name in id_fields:
                val = row.get(field_name)
                if val is not None and str(val) in self.exact_ids:
                    return "exact_id"

        # 2. Canonical URL match
        if self.canonical_urls:
            for field_name in url_fields:
                val = row.get(field_name)
                if val:
                    canon = canonicalize_url(str(val))
                    if canon and canon in self.canonical_urls:
                        return "canonical_url"

        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return None

        # 3. Exact raw UTF-8 SHA-256 match
        if self.raw_hashes and raw_sha256(text) in self.raw_hashes:
            return "exact_sha256"

        # 4. NFC + whitespace-normalized whole-text SHA-256 match
        norm: str | None = None
        if self.norm_hashes:
            norm = normalize_text(text)
            if hashlib.sha256(norm.encode("utf-8")).hexdigest() in self.norm_hashes:
                return "normalized_sha256"

        # 5. Exact token-set Jaccard >= threshold via rarest-token prefix filter
        if check_jaccard and self._prefix_index:
            toks = tokenize_set(text)
            len_a = len(toks)
            if len_a >= self.min_jaccard_tokens:
                tau = self.jaccard_threshold
                seen_candidates: set[int] = set()
                pidx = self._prefix_index
                tsets = self.token_sets
                for tok in toks:
                    cands = pidx.get(tok)
                    if cands is None:
                        continue
                    for idx in cands:
                        if idx in seen_candidates:
                            continue
                        seen_candidates.add(idx)
                        b = tsets[idx]
                        len_b = len(b)
                        # Necessary size bound for Jaccard(A, B) >= tau
                        if len_a < tau * len_b - 1e-12 or len_b < tau * len_a - 1e-12:
                            continue
                        inter = len(toks & b)
                        union = len_a + len_b - inter
                        if union > 0 and (inter / union) >= tau - 1e-12:
                            return "jaccard_near_dup"

        # 6. Normalized substring check (e.g. FLORES sentences inside longer docs)
        if check_substrings and self._sub_buckets:
            if norm is None:
                norm = normalize_text(text)
            lower = norm.lower()
            if len(lower) >= self.min_substring_chars:
                for anchor, targets in self._sub_buckets.items():
                    if anchor in lower:
                        for target in targets:
                            if target in lower:
                                return "holdout_substring"

        return None


def collect_input_files(paths: list[Path]) -> list[tuple[Path, Path | None]]:
    """Return `(file_path, base_dir_or_None)` pairs for files or directories."""
    result: list[tuple[Path, Path | None]] = []
    for p in paths:
        if p.is_dir():
            found = sorted(
                child
                for child in p.rglob("*")
                if child.is_file() and any(child.name.lower().endswith(s) for s in SUPPORTED_SUFFIXES)
            )
            if not found:
                raise FileNotFoundError(f"No supported shard files found under {p}")
            for f in found:
                result.append((f, p))
        elif p.is_file():
            result.append((p, None))
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")
    return result


def resolve_output_path(
    in_path: Path, base_dir: Path | None, out_arg: Path, multi_input: bool
) -> Path:
    if not multi_input and base_dir is None:
        if out_arg.is_dir():
            return out_arg / in_path.name
        return out_arg
    if base_dir is not None:
        return out_arg / in_path.relative_to(base_dir)
    return out_arg / in_path.name


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Input file(s) or directory of shards (.jsonl, .jsonl.gz, .jsonl.zst, .parquet).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file (single input) or directory (directory / multi-file input). Required unless --dry-run.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan inputs and report contamination counts without writing filtered files.",
    )
    p.add_argument(
        "--hplt4-index",
        type=Path,
        default=DEFAULT_HPLT4_INDEX,
        help="Zero-text HPLT4 holdout index manifest (always loaded for exact ID + SHA-256).",
    )
    p.add_argument(
        "--no-hplt4-index",
        action="store_true",
        help="Skip loading the default HPLT4 zero-text index manifest.",
    )
    p.add_argument(
        "--hplt4-holdout",
        type=Path,
        default=None,
        help="Reconstructed hplt4-fo-lm-v1/documents.jsonl (enables normalized-text + exact Jaccard near-dup filtering).",
    )
    p.add_argument(
        "--hplt4-shards-dir",
        type=Path,
        default=None,
        help="Optional directory of HPLT4 clean fao_Latn *.jsonl.zst shards to extract canonical holdout URLs.",
    )
    p.add_argument(
        "--flores-index",
        type=Path,
        default=DEFAULT_FLORES_INDEX,
        help="Zero-text FLORES-200 FO BPB index manifest (exact SHA-256).",
    )
    p.add_argument(
        "--no-flores-index",
        action="store_true",
        help="Skip loading the default FLORES zero-text index manifest.",
    )
    p.add_argument(
        "--flores-holdout",
        type=Path,
        default=None,
        help="Reconstructed flores-fo-lm-v1/documents.jsonl (enables normalized + substring check).",
    )
    p.add_argument(
        "--extra-holdout",
        type=Path,
        action="append",
        default=[],
        help="Additional holdout file(s) (.jsonl/.jsonl.zst/.parquet), e.g., FineWeb2 test split.",
    )
    p.add_argument(
        "--text-field",
        default="text",
        help="Text column/key name in input records (default: text).",
    )
    p.add_argument(
        "--url-field",
        action="append",
        default=None,
        help="URL column/key name(s) in input records (default: url, u).",
    )
    p.add_argument(
        "--id-field",
        action="append",
        default=None,
        help="ID column/key name(s) in input records (default: id, hplt_id).",
    )
    p.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.80,
        help="Exact token-set Jaccard threshold for near-duplicate removal (default: 0.80; <=0 disables).",
    )
    p.add_argument(
        "--min-jaccard-tokens",
        type=int,
        default=10,
        help="Minimum unique word tokens required before applying fuzzy Jaccard matching (default: 10).",
    )
    p.add_argument(
        "--no-flores-substrings",
        action="store_true",
        help="Disable normalized substring checks for FLORES holdout sentences.",
    )
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to write a JSON audit summary.",
    )
    args = p.parse_args()

    if not args.dry_run and args.output is None:
        p.error("--output is required unless --dry-run is specified.")

    t0 = time.monotonic()
    url_fields = tuple(args.url_field) if args.url_field else ("url", "u")
    id_fields = tuple(args.id_field) if args.id_field else ("id", "hplt_id")

    index = HoldoutIndex(
        jaccard_threshold=args.jaccard_threshold,
        min_jaccard_tokens=args.min_jaccard_tokens,
    )

    loaded_sources: list[dict[str, Any]] = []
    if not args.no_hplt4_index and args.hplt4_index.exists():
        n = index.add_index_manifest(args.hplt4_index)
        loaded_sources.append({"type": "hplt4_index", "path": str(args.hplt4_index), "records": n})
    if not args.no_flores_index and args.flores_index.exists():
        n = index.add_index_manifest(args.flores_index)
        loaded_sources.append({"type": "flores_index", "path": str(args.flores_index), "records": n})

    if args.hplt4_holdout is not None:
        n = index.add_holdout_file(
            args.hplt4_holdout,
            label="hplt4-fo-lm-v1",
            index_for_jaccard=args.jaccard_threshold > 0,
            index_for_substring=False,
        )
        loaded_sources.append({"type": "hplt4_holdout", "path": str(args.hplt4_holdout), "records": n})
        # Auto-discover cached shards next to documents.jsonl if --hplt4-shards-dir not set
        shards_dir = args.hplt4_shards_dir
        if shards_dir is None:
            candidate_dir = args.hplt4_holdout.parent.parent / ".hplt4-shards"
            if candidate_dir.is_dir():
                shards_dir = candidate_dir
        if shards_dir is not None and args.hplt4_index.exists():
            n_urls = index.add_hplt4_shard_urls(args.hplt4_index, shards_dir)
            loaded_sources.append(
                {"type": "hplt4_shard_urls", "path": str(shards_dir), "urls": n_urls}
            )
    elif args.hplt4_shards_dir is not None and args.hplt4_index.exists():
        n_urls = index.add_hplt4_shard_urls(args.hplt4_index, args.hplt4_shards_dir)
        loaded_sources.append(
            {"type": "hplt4_shard_urls", "path": str(args.hplt4_shards_dir), "urls": n_urls}
        )

    if args.flores_holdout is not None:
        n = index.add_holdout_file(
            args.flores_holdout,
            label="flores-fo-lm-v1",
            index_for_jaccard=False,
            index_for_substring=not args.no_flores_substrings,
        )
        loaded_sources.append({"type": "flores_holdout", "path": str(args.flores_holdout), "records": n})

    for extra in args.extra_holdout:
        n = index.add_holdout_file(
            extra,
            label=extra.name,
            index_for_jaccard=args.jaccard_threshold > 0,
            index_for_substring=False,
        )
        loaded_sources.append({"type": "extra_holdout", "path": str(extra), "records": n})

    index.finalize()
    if args.hplt4_holdout is None and not args.extra_holdout:
        print(
            "Note: running in index-only mode (exact ID + exact SHA-256). "
            "Pass --hplt4-holdout <documents.jsonl> for normalized-text + Jaccard near-dup filtering.",
            file=sys.stderr,
        )

    files = collect_input_files(args.input)
    multi_input = len(files) > 1 or any(base is not None for _, base in files)

    total_docs = 0
    kept_docs = 0
    removed_docs = 0
    total_bytes = 0
    kept_bytes = 0
    reasons: Counter[str] = Counter()
    per_file: list[dict[str, Any]] = []

    for in_path, base_dir in files:
        file_total = 0
        file_kept = 0
        file_reasons: Counter[str] = Counter()
        out_path = (
            None
            if args.dry_run
            else resolve_output_path(in_path, base_dir, args.output, multi_input)
        )
        parquet_schema = None
        if out_path is not None and in_path.name.lower().endswith(".parquet") and out_path.name.lower().endswith(".parquet"):
            import pyarrow.parquet as pq

            parquet_schema = pq.ParquetFile(in_path).schema_arrow

        writer_cm = (
            RecordWriter(out_path, parquet_schema=parquet_schema)
            if out_path is not None
            else None
        )
        if writer_cm is not None:
            writer_cm.__enter__()
        try:
            for row in iter_records(in_path):
                file_total += 1
                total_docs += 1
                text = row.get(args.text_field)
                nbytes = len(text.encode("utf-8")) if isinstance(text, str) else 0
                total_bytes += nbytes

                reason = index.match_reason(
                    row,
                    text_field=args.text_field,
                    id_fields=id_fields,
                    url_fields=url_fields,
                    check_jaccard=args.jaccard_threshold > 0,
                    check_substrings=not args.no_flores_substrings,
                )
                if reason is not None:
                    removed_docs += 1
                    reasons[reason] += 1
                    file_reasons[reason] += 1
                else:
                    file_kept += 1
                    kept_docs += 1
                    kept_bytes += nbytes
                    if writer_cm is not None:
                        writer_cm.write(row)
        finally:
            if writer_cm is not None:
                writer_cm.__exit__(None, None, None)

        per_file.append(
            {
                "input": str(in_path),
                "output": str(out_path) if out_path is not None else None,
                "total_docs": file_total,
                "kept_docs": file_kept,
                "removed_docs": file_total - file_kept,
                "reasons": dict(file_reasons),
            }
        )

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "dry_run": args.dry_run,
        "elapsed_seconds": elapsed,
        "jaccard_threshold": args.jaccard_threshold,
        "min_jaccard_tokens": args.min_jaccard_tokens,
        "holdout_sources": loaded_sources,
        "index_stats": {
            "exact_ids": len(index.exact_ids),
            "raw_hashes": len(index.raw_hashes),
            "norm_hashes": len(index.norm_hashes),
            "canonical_urls": len(index.canonical_urls),
            "jaccard_docs": len(index.token_sets),
            "prefix_tokens": len(index._prefix_index),
            "substring_targets": len(index.substrings),
        },
        "totals": {
            "total_docs": total_docs,
            "kept_docs": kept_docs,
            "removed_docs": removed_docs,
            "removed_pct": round(100.0 * removed_docs / total_docs, 4) if total_docs else 0.0,
            "total_utf8_bytes": total_bytes,
            "kept_utf8_bytes": kept_bytes,
            "removed_utf8_bytes": total_bytes - kept_bytes,
            "reasons": dict(reasons),
        },
        "files": per_file,
    }

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
