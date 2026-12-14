#!/usr/bin/env python3
"""Decontaminate Faroese training corpora against frozen holdouts and evaluation benchmarks.

Removes training documents that match:
  A. Frozen shared-text BPB holdouts (`hplt4-fo-lm-v1`, `flores-fo-lm-v1`) and any
     user-supplied `--extra-holdout` files using five deterministic layers:
       1. Exact record ID (`hplt_id` / `id` from `hplt4-fo-lm-v1-index.json`)
       2. Canonical page URL match (when URLs are available in the input and holdout)
       3. Exact raw UTF-8 `text_sha256` and NFC + whitespace-normalized `text_sha256`
       4. Exact token-set Jaccard >= threshold (default 0.80) via a 100%-recall
          rarest-token prefix inverted index
       5. Normalized substring check against short holdout sentences (`flores-fo-lm-v1`, >= 40 chars)
  B. Full Faroese evaluation benchmark suite (when `--decontaminate-benchmarks`,
     `--euroeval-cache-dir`, or `--extra-benchmark` is passed) using SHA-256 hashed
     exact-field (>= 3 words) and N-word n-gram (default N = 8) matching over:
       - Public HF benchmarks: MultiBLiMP-fo, Global PIQA (parallel & nonparallel),
         SIB-200 (fao_Latn), GSM-Symbolic (fao), FoQA, FoBLiMP, FoBCoMP,
         FineWeb2 (fao_Latn test), NordicDSL (test), FC3 (validation)
       - Gated HF benchmarks (auto-loaded when HF_TOKEN is set): FLORES-200, BOUQuET
       - Local EuroEval cache (`--euroeval-cache-dir`, covering FoSent, Semantic
         Relations, Metaphors, FoNE, Multi-IFEval, Multi-BFCL, RAGTruth, Zebra)
       - Any extra local eval files (`--extra-benchmark`: .arrow/.parquet/.jsonl/.json/.tsv/.csv)

Supports `.jsonl`, `.jsonl.gz`, `.jsonl.zst`, and `.parquet` inputs and outputs
(single file or whole directory of shards). Zero benchmark text is stored in git.

Examples:
  # Audit a corpus against the HPLT4 index without downloading shards (exact ID + SHA-256)
  python scripts/decontaminate_holdout.py \\
    --input /path/to/faroese_train.parquet \\
    --dry-run

  # Full holdout + benchmark decontamination (recommended before pretraining / CPT)
  python scripts/reconstruct_bpb_holdouts.py --dataset all --output-dir data/bpb-holdouts
  python scripts/decontaminate_holdout.py \\
    --input /path/to/faroese_shards/ \\
    --output /path/to/faroese_shards_clean/ \\
    --hplt4-holdout data/bpb-holdouts/hplt4-fo-lm-v1/documents.jsonl \\
    --flores-holdout data/bpb-holdouts/flores-fo-lm-v1/documents.jsonl \\
    --decontaminate-benchmarks \\
    --report /path/to/decontam-report.json
"""

from __future__ import annotations

import argparse
import csv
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
BENCHMARK_FILE_SUFFIXES = (".arrow", ".parquet", ".jsonl.zst", ".jsonl.gz", ".jsonl", ".json", ".tsv", ".csv")

# Pinned public & gated HF Faroese evaluation benchmarks loaded at runtime by --decontaminate-benchmarks.
DEFAULT_HF_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "name": "multiblimp-fao",
        "dataset": "jumelet/multiblimp",
        "config": "fao",
        "revision": "de923efa8d2483d6b13364ee68e65308e990a991",
        "splits": ("train",),
        "gated": False,
    },
    {
        "name": "global-piqa-parallel-fao",
        "dataset": "mrlbenchmarks/global-piqa-parallel",
        "config": "fao_latn",
        "revision": "30377478a7bff8ae4a93ddcc3e27ab19dd2a5da9",
        "splits": ("test",),
        "gated": False,
    },
    {
        "name": "global-piqa-nonparallel-fao",
        "dataset": "mrlbenchmarks/global-piqa-nonparallel",
        "config": "fao_latn",
        "revision": "7394a871c9257746234b2f189bc585734862aa18",
        "splits": ("test",),
        "gated": False,
    },
    {
        "name": "sib200-fao",
        "dataset": "Davlan/sib200",
        "config": "fao_Latn",
        "revision": "38977a667f6fc264d5c26ec57a01e16db040b358",
        "splits": ("train", "validation", "test"),
        "gated": False,
    },
    {
        "name": "gsm-symbolic-fao",
        "dataset": "danish-foundation-models/multilingual-gsm-symbolic",
        "config": "fao",
        "revision": "9c3ab0d6e47d66abf7f7b35ddc525d0252bfbbd2",
        "splits": ("test_original", "test_synthetic"),
        "gated": False,
    },
    {
        "name": "foqa",
        "dataset": "alexandrainst/foqa",
        "config": None,
        "revision": None,
        "splits": None,
        "gated": False,
    },
    {
        "name": "foblimp",
        "dataset": "jekunz/FoBLiMP",
        "config": None,
        "revision": None,
        "splits": None,
        "gated": False,
    },
    {
        "name": "fobcomp",
        "dataset": "jekunz/FoBCoMP",
        "config": None,
        "revision": None,
        "splits": None,
        "gated": False,
    },
    {
        "name": "fineweb2-fao-test",
        "dataset": "HuggingFaceFW/fineweb-2",
        "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
        "hub_files": ("data/fao_Latn/test/000_00000.parquet",),
        "gated": False,
    },
    {
        "name": "nordic-langid-test",
        "dataset": "strombergnlp/nordic_langid",
        "revision": "e254179d18ab0165fdb6dbef91178266222bee2a",
        "hub_files": ("nordic_dsl_50000test.csv",),
        "gated": False,
    },
    {
        "name": "fc3-val",
        "dataset": "vesteinn/FC3",
        "revision": "3b04f22b6b00133646c814aac26785a428acdaad",
        "hub_files": ("validation.json",),
        "gated": False,
    },
    {
        "name": "flores200-fao",
        "dataset": "facebook/flores",
        "config": "eng_Latn-fao_Latn",
        "revision": "71abf77d8b7beb5cfef59898d6b24d92ab7654fc",
        "splits": ("dev", "devtest"),
        "gated": True,
    },
    {
        "name": "bouquet-en-fo",
        "dataset": "facebook/bouquet",
        "config": None,
        "revision": "d94056ead369e36842c65bc44b14bd06f1e95e98",
        "parquet_files": (
            "benchmark_data/sentence_level/dev/eng_Latn-fao_Latn.parquet",
            "benchmark_data/paragraph_level/dev/eng_Latn-fao_Latn.parquet",
            "benchmark_data/sentence_level/test/eng_Latn-fao_Latn.parquet",
            "benchmark_data/paragraph_level/test/eng_Latn-fao_Latn.parquet",
        ),
        "gated": True,
    },
)


def benchmark_words(text: str) -> list[str]:
    return TOKEN_RE.findall(unicodedata.normalize("NFC", text).casefold())


def digest_bytes(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def benchmark_text_values(value: Any) -> Iterator[str]:
    """Yield nested string fields and reconstruct tokenized sentences (e.g. FoNE/POS)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            if key == "tokens" and isinstance(child, list) and all(isinstance(x, str) for x in child):
                yield " ".join(child)
            else:
                yield from benchmark_text_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from benchmark_text_values(child)


def iter_benchmark_file_records(path: Path) -> Iterator[dict[str, Any]]:
    """Read local benchmark files (.arrow, .parquet, .jsonl[.gz|.zst], .json, .tsv, .csv)."""
    name = path.name.lower()
    if name.endswith(".arrow"):
        from pyarrow import ipc

        with path.open("rb") as stream:
            for batch in ipc.open_stream(stream):
                for row in batch.to_pylist():
                    yield row
    elif name.endswith(SUPPORTED_SUFFIXES):
        yield from iter_records(path)
    elif name.endswith(".tsv") or name.endswith(".csv"):
        delim = "\t" if name.endswith(".tsv") else ","
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter=delim):
                yield row
    elif name.endswith(".json"):
        raw = path.read_text(encoding="utf-8")
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            for line in raw.splitlines():
                line = line.strip()
                if line:
                    item = json.loads(line)
                    yield item if isinstance(item, dict) else {"text": item}
        else:
            if isinstance(obj, list):
                for item in obj:
                    yield item if isinstance(item, dict) else {"text": item}
            elif isinstance(obj, dict):
                yield obj
    else:
        raise ValueError(f"Unsupported benchmark file format: {path}")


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
    """In-memory multi-layer decontamination index over frozen holdouts and benchmarks."""

    jaccard_threshold: float = 0.80
    min_jaccard_tokens: int = 10
    min_substring_chars: int = 40
    benchmark_ngram_size: int = 8
    exact_ids: set[str] = field(default_factory=set)
    raw_hashes: set[str] = field(default_factory=set)
    norm_hashes: set[str] = field(default_factory=set)
    canonical_urls: set[str] = field(default_factory=set)
    token_sets: list[frozenset[str]] = field(default_factory=list)
    token_set_labels: list[str] = field(default_factory=list)
    substrings: list[str] = field(default_factory=list)
    benchmark_exact: set[bytes] = field(default_factory=set)
    benchmark_ngrams: set[bytes] = field(default_factory=set)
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

    def add_benchmark_rows(self, rows: Iterable[Any]) -> tuple[int, int]:
        """Index benchmark rows via SHA-256 exact-field (>=3 words) and N-word n-grams."""
        n_size = self.benchmark_ngram_size
        records = 0
        fields = 0
        for row in rows:
            records += 1
            for text in benchmark_text_values(row):
                units = benchmark_words(text)
                if len(units) < 3:
                    continue
                fields += 1
                self.benchmark_exact.add(digest_bytes(" ".join(units)))
                if n_size > 0 and len(units) >= n_size:
                    for i in range(len(units) - n_size + 1):
                        self.benchmark_ngrams.add(digest_bytes(" ".join(units[i : i + n_size])))
        return records, fields

    def add_benchmark_file(self, path: Path) -> tuple[int, int]:
        return self.add_benchmark_rows(iter_benchmark_file_records(path))

    def add_hf_benchmarks(self, specs: Iterable[dict[str, Any]] = DEFAULT_HF_BENCHMARKS) -> list[dict[str, Any]]:
        """Pull pinned Faroese benchmarks from HF Hub into the hashed n-gram index."""
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download

        reports: list[dict[str, Any]] = []
        for spec in specs:
            name = spec["name"]
            ds_id = spec["dataset"]
            rev = spec.get("revision")
            total_rec = 0
            total_fields = 0
            try:
                if "hub_files" in spec:
                    for rel_file in spec["hub_files"]:
                        local_p = Path(
                            hf_hub_download(
                                repo_id=ds_id,
                                filename=rel_file,
                                repo_type="dataset",
                                revision=rev,
                            )
                        )
                        r, f = self.add_benchmark_file(local_p)
                        total_rec += r
                        total_fields += f
                elif "parquet_files" in spec:
                    loaded_any = False
                    for rel_pq in spec["parquet_files"]:
                        url = f"hf://datasets/{ds_id}@{rev}/{rel_pq}" if rev else f"hf://datasets/{ds_id}/{rel_pq}"
                        try:
                            ds = load_dataset("parquet", data_files=url, split="train")
                        except Exception:
                            continue
                        loaded_any = True
                        r, f = self.add_benchmark_rows(ds)
                        total_rec += r
                        total_fields += f
                    if not loaded_any:
                        raise RuntimeError("No accessible parquet files (gated dataset requires HF_TOKEN)")
                else:
                    kwargs: dict[str, Any] = {}
                    if spec.get("config"):
                        kwargs["name"] = spec["config"]
                    if rev:
                        kwargs["revision"] = rev
                    splits = spec.get("splits")
                    if splits is None:
                        ds_dict = load_dataset(ds_id, **kwargs)
                        for split_ds in ds_dict.values():
                            r, f = self.add_benchmark_rows(split_ds)
                            total_rec += r
                            total_fields += f
                    else:
                        for sp in splits:
                            split_ds = load_dataset(ds_id, split=sp, **kwargs)
                            r, f = self.add_benchmark_rows(split_ds)
                            total_rec += r
                            total_fields += f
                reports.append({
                    "type": "hf_benchmark",
                    "name": name,
                    "dataset": ds_id,
                    "revision": rev,
                    "status": "loaded",
                    "records": total_rec,
                    "text_fields": total_fields,
                })
                print(
                    f"[benchmarks] Loaded {name} ({ds_id}): {total_rec} records, {total_fields} fields",
                    file=sys.stderr,
                )
            except Exception as exc:
                status = "skipped_gated" if spec.get("gated") else "skipped_error"
                reports.append({
                    "type": "hf_benchmark",
                    "name": name,
                    "dataset": ds_id,
                    "revision": rev,
                    "status": status,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(
                    f"[benchmarks] WARNING: skipped {name} ({ds_id}): {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
        return reports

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

        # 7. Benchmark exact-field (>=3 words) and N-word n-gram SHA-256 exclusion
        if self.benchmark_exact or self.benchmark_ngrams:
            units = benchmark_words(text)
            if len(units) >= 3:
                if self.benchmark_exact and digest_bytes(" ".join(units)) in self.benchmark_exact:
                    return "benchmark_exact"
                n_size = self.benchmark_ngram_size
                if self.benchmark_ngrams and n_size > 0 and len(units) >= n_size:
                    bgrams = self.benchmark_ngrams
                    for i in range(len(units) - n_size + 1):
                        if digest_bytes(" ".join(units[i : i + n_size])) in bgrams:
                            return f"benchmark_{n_size}gram"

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
        help="Additional holdout file(s) (.jsonl/.jsonl.zst/.parquet) for whole-doc + Jaccard matching.",
    )
    p.add_argument(
        "--decontaminate-benchmarks",
        action="store_true",
        help="Pull pinned Faroese evaluation benchmarks from Hugging Face Hub at runtime and exclude exact (>=3-word) and N-word n-gram matches.",
    )
    p.add_argument(
        "--benchmark-ngram-size",
        type=int,
        default=8,
        help="Word n-gram length for benchmark decontamination (default: 8, matching Prelude CPT policy).",
    )
    p.add_argument(
        "--euroeval-cache-dir",
        type=Path,
        default=None,
        help="Optional local EuroEval cache directory containing EuroEval___*/*.arrow datasets (FoSent, SemRel, Metaphors, FoNE, etc.).",
    )
    p.add_argument(
        "--extra-benchmark",
        type=Path,
        action="append",
        default=[],
        help="Additional local benchmark file(s) or directories (.arrow/.parquet/.jsonl/.json/.tsv/.csv) for exact + N-gram decontamination.",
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
        benchmark_ngram_size=args.benchmark_ngram_size,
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

    if args.decontaminate_benchmarks:
        loaded_sources.extend(index.add_hf_benchmarks())

    if args.euroeval_cache_dir is not None:
        arrow_files = sorted(args.euroeval_cache_dir.rglob("*.arrow"))
        ee_rec = ee_fields = 0
        for af in arrow_files:
            r, f = index.add_benchmark_file(af)
            ee_rec += r
            ee_fields += f
        loaded_sources.append({
            "type": "euroeval_cache",
            "path": str(args.euroeval_cache_dir),
            "files": len(arrow_files),
            "records": ee_rec,
            "text_fields": ee_fields,
        })

    for bpath in args.extra_benchmark:
        bfiles = (
            sorted(
                c
                for c in bpath.rglob("*")
                if c.is_file() and any(c.name.lower().endswith(s) for s in BENCHMARK_FILE_SUFFIXES)
            )
            if bpath.is_dir()
            else [bpath]
        )
        br = bf = 0
        for item in bfiles:
            r, f = index.add_benchmark_file(item)
            br += r
            bf += f
        loaded_sources.append({
            "type": "extra_benchmark",
            "path": str(bpath),
            "files": len(bfiles),
            "records": br,
            "text_fields": bf,
        })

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
            "benchmark_exact": len(index.benchmark_exact),
            "benchmark_ngrams": len(index.benchmark_ngrams),
            "benchmark_ngram_size": index.benchmark_ngram_size,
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
