#!/usr/bin/env python3
"""Upload Faroese Prelude CPT or SFT checkpoints as branches on Hugging Face Hub.

Standard repositories & branch naming convention:
  - Base / CPT (`openeurollm/prelude-fo-base`):
      <corpus>[-<variant>]-lr<lr>-<duration>
      e.g. `openeurollm-faroese-lr1e5-3ep`, `hplt4-lr1e5-1ep`, `hplt4-mix15-lr1e5-1ep`
  - Post-trained / SFT (`openeurollm/prelude-fo-sft`):
      <mix-or-dataset>-lr<lr>[-ep<N>][-gbs<B>][-<sched>][-<parent>]
      e.g. `mix-en99p5-fo0p5-lr1e5`, `fo-std-lr1e5-ep3-gbs8-lin`, `mix-en99p5-fo0p5-lr1e5-oellm3ep`

Smoke checkpoints (`*smoke*`) are rejected by default to keep repos clean.
The `main` branch always tracks the current best evaluated checkpoint (promoted
explicitly with `--promote-main` alongside an updated `--readme`).

Usage:
  # Archive a validated checkpoint branch (+ optional eval summary)
  python scripts/upload_hf_ablation.py \
    --repo openeurollm/prelude-fo-base \
    --branch hplt4-mix15-lr1e5-1ep \
    --path /path/to/hf \
    --eval-summary /path/to/summary.json

  # Promote a new best checkpoint to main + refresh model card
  python scripts/upload_hf_ablation.py \
    --repo openeurollm/prelude-fo-base \
    --branch openeurollm-faroese-lr1e5-3ep \
    --path /path/to/hf \
    --promote-main --readme /path/to/README.md

  # Batch manifest upload
  python scripts/upload_hf_ablation.py --manifest upload-manifest.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from huggingface_hub import HfApi

BRANCH_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def validate_branch_name(branch: str, *, allow_smoke: bool = False) -> None:
    if branch == "main":
        raise ValueError("Pass an explicit descriptive branch name (use --promote-main to also update main).")
    if not BRANCH_RE.match(branch):
        raise ValueError(
            f"Invalid branch name {branch!r}: must be lowercase kebab-case matching {BRANCH_RE.pattern}"
        )
    if not allow_smoke and "smoke" in branch:
        raise ValueError(
            f"Refusing to archive smoke checkpoint {branch!r} (pass --allow-smoke to override)."
        )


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
    eval_summary: Path | None = None,
    tag: str | None = None,
    promote_main: bool = False,
    allow_smoke: bool = False,
    dry_run: bool = False,
) -> None:
    validate_branch_name(branch, allow_smoke=allow_smoke)
    if not folder.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {folder}")
    if not (folder / "config.json").exists():
        raise FileNotFoundError(f"Missing config.json in {folder}")
    if eval_summary is not None and not eval_summary.is_file():
        raise FileNotFoundError(f"Eval summary not found: {eval_summary}")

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

        if eval_summary is not None:
            print(f"[EVAL] Attaching eval-summary.json on {repo_id}@main", flush=True)
            if not dry_run:
                api.upload_file(
                    path_or_fileobj=str(eval_summary),
                    path_in_repo="eval-summary.json",
                    repo_id=repo_id,
                    revision="main",
                    commit_message=f"Attach eval-summary.json for {marker}",
                )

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
        if tag and not dry_run:
            api.create_tag(repo_id=repo_id, tag=tag, revision=branch, exist_ok=True)
        return

    if branch_has_marker(api, repo_id, branch, marker):
        print(f"[SKIP] {repo_id}@{branch} already contains {marker}", flush=True)
    else:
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

    if eval_summary is not None:
        print(f"[EVAL] Attaching eval-summary.json on {repo_id}@{branch}", flush=True)
        if not dry_run:
            api.upload_file(
                path_or_fileobj=str(eval_summary),
                path_in_repo="eval-summary.json",
                repo_id=repo_id,
                revision=branch,
                commit_message=f"Attach eval-summary.json for {marker}",
            )

    if tag and not dry_run:
        api.create_tag(repo_id=repo_id, tag=tag, revision=branch, exist_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, help="JSON manifest describing repo, readme, main_branch, and branches[]")
    p.add_argument("--repo", help="HF repo ID (e.g. openeurollm/prelude-fo-base)")
    p.add_argument("--branch", help="Target branch name (lowercase kebab-case)")
    p.add_argument("--path", type=Path, help="Local HF checkpoint directory")
    p.add_argument("--eval-summary", type=Path, default=None, help="Optional summary.json to attach as eval-summary.json")
    p.add_argument("--readme", type=Path, default=None, help="Optional README.md to upload to main")
    p.add_argument("--tag", default=None, help="Optional Git tag to pin on the uploaded branch")
    p.add_argument("--promote-main", action="store_true", help="Also promote this checkpoint to main")
    p.add_argument("--allow-smoke", action="store_true", help="Allow uploading a branch whose name contains 'smoke'")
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

        main_entry = next(b for b in branches if b["branch"] == main_branch)
        upload_checkpoint(
            api,
            repo_id,
            main_entry["branch"],
            Path(main_entry["path"]),
            readme=readme,
            eval_summary=Path(main_entry["eval_summary"]) if main_entry.get("eval_summary") else None,
            tag=main_entry.get("tag"),
            promote_main=True,
            allow_smoke=args.allow_smoke,
            dry_run=args.dry_run,
        )

        for entry in branches:
            if entry["branch"] == main_branch:
                continue
            upload_checkpoint(
                api,
                repo_id,
                entry["branch"],
                Path(entry["path"]),
                eval_summary=Path(entry["eval_summary"]) if entry.get("eval_summary") else None,
                tag=entry.get("tag"),
                allow_smoke=args.allow_smoke,
                dry_run=args.dry_run,
            )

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
        eval_summary=args.eval_summary,
        tag=args.tag,
        promote_main=args.promote_main,
        allow_smoke=args.allow_smoke,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
