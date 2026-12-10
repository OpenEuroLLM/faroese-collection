#!/usr/bin/env python3
"""Upload Faroese Prelude CPT or SFT checkpoints as branches on Hugging Face Hub.

Supports either:
  - Single-branch upload (optionally promoting to `main`):
      python scripts/upload_hf_ablation.py \
        --repo openeurollm/prelude-fo-base \
        --branch hplt4-mix15-lr1e5-1ep \
        --path /path/to/hf \
        [--promote-main] [--readme /path/to/README.md]
  - Batch manifest upload (used to populate or sync an entire ablation repo):
      python scripts/upload_hf_ablation.py --manifest upload-manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi


def branch_has_marker(api: HfApi, repo_id: str, branch: str, marker: str) -> bool:
    try:
        commits = api.list_repo_commits(repo_id=repo_id, revision=branch)
    except Exception:
        return False
    return any(marker in (c.title or "") for c in commits[:10])


def upload_checkpoint(
    api: HfApi,
    repo_id: str,
    branch: str,
    folder: Path,
    *,
    readme: Path | None = None,
    promote_main: bool = False,
    dry_run: bool = False,
) -> None:
    if not folder.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {folder}")
    if not (folder / "config.json").exists():
        raise FileNotFoundError(f"Missing config.json in {folder}")

    marker = f"[{branch}]"
    commit_msg = f"Upload {marker} from {folder.parent.name}/{folder.name}"

    if promote_main:
        if branch_has_marker(api, repo_id, "main", marker):
            print(f"[SKIP] {repo_id}@main already contains {marker}", flush=True)
        else:
            print(f"[UPLOAD] {repo_id}@main <- {folder} ({marker})", flush=True)
            t0 = time.time()
            if not dry_run:
                api.upload_folder(
                    folder_path=str(folder),
                    repo_id=repo_id,
                    revision="main",
                    commit_message=f"Set main to {marker} ({folder.parent.name})",
                    ignore_patterns=["README.md", "*.tmp", ".DS_Store"],
                )
            print(f"[DONE] {repo_id}@main uploaded in {time.time() - t0:.1f}s", flush=True)

        if readme is not None:
            print(f"[README] Updating {repo_id}@main README.md", flush=True)
            if not dry_run:
                api.upload_file(
                    path_or_fileobj=str(readme),
                    path_in_repo="README.md",
                    repo_id=repo_id,
                    revision="main",
                    commit_message=f"Update model card README.md (main={branch})",
                )

        print(f"[BRANCH] Ensuring named branch {repo_id}@{branch} -> main", flush=True)
        if not dry_run:
            api.create_branch(repo_id=repo_id, branch=branch, revision="main", exist_ok=True)
            if not branch_has_marker(api, repo_id, branch, marker):
                api.upload_folder(
                    folder_path=str(folder),
                    repo_id=repo_id,
                    revision=branch,
                    commit_message=commit_msg,
                    ignore_patterns=["README.md", "*.tmp", ".DS_Store"],
                )
        return

    if branch_has_marker(api, repo_id, branch, marker):
        print(f"[SKIP] {repo_id}@{branch} already contains {marker}", flush=True)
        return

    print(f"[BRANCH] Creating/updating {repo_id}@{branch} from main", flush=True)
    if not dry_run:
        api.create_branch(repo_id=repo_id, branch=branch, revision="main", exist_ok=True)

    print(f"[UPLOAD] {repo_id}@{branch} <- {folder}", flush=True)
    t0 = time.time()
    if not dry_run:
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            revision=branch,
            commit_message=commit_msg,
            ignore_patterns=["README.md", "*.tmp", ".DS_Store"],
        )
    print(f"[DONE] {repo_id}@{branch} uploaded in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, help="JSON manifest describing repo, readme, main_branch, and branches[]")
    p.add_argument("--repo", help="HF repo ID (e.g. openeurollm/prelude-fo-base)")
    p.add_argument("--branch", help="Target branch name")
    p.add_argument("--path", type=Path, help="Local HF checkpoint directory")
    p.add_argument("--readme", type=Path, default=None, help="Optional README.md to upload to main")
    p.add_argument("--promote-main", action="store_true", help="Also promote this checkpoint to main")
    p.add_argument("--private", action="store_true", help="Create repo as private if it does not yet exist")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    api = HfApi()

    if args.manifest:
        spec = json.loads(args.manifest.read_text(encoding="utf-8"))
        repo_id = spec["repo_id"]
        private = bool(spec.get("private", False))
        readme = Path(spec["readme"]) if spec.get("readme") else None
        main_branch = spec["main_branch"]
        branches = spec["branches"]

        if not args.dry_run:
            api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

        # 1. Always upload main_branch first so all other branches fork cleanly from main (inheriting README.md)
        main_entry = next(b for b in branches if b["branch"] == main_branch)
        upload_checkpoint(
            api,
            repo_id,
            main_entry["branch"],
            Path(main_entry["path"]),
            readme=readme,
            promote_main=True,
            dry_run=args.dry_run,
        )

        # 2. Upload all remaining branches
        for entry in branches:
            if entry["branch"] == main_branch:
                continue
            upload_checkpoint(
                api,
                repo_id,
                entry["branch"],
                Path(entry["path"]),
                dry_run=args.dry_run,
            )

        # 3. Ensure README.md on main is up to date even if main weights were skipped
        if readme is not None and not args.dry_run:
            api.upload_file(
                path_or_fileobj=str(readme),
                path_in_repo="README.md",
                repo_id=repo_id,
                revision="main",
                commit_message=f"Refresh model card README.md (main={main_branch})",
            )
        print(f"ALL DONE for {repo_id} ({len(branches)} branches + main={main_branch})", flush=True)
        return

    if not (args.repo and args.branch and args.path):
        p.error("Provide either --manifest or (--repo, --branch, --path)")

    if not args.dry_run:
        api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    upload_checkpoint(
        api,
        args.repo,
        args.branch,
        args.path,
        readme=args.readme,
        promote_main=args.promote_main,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
