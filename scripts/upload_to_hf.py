#!/usr/bin/env python3
"""
One-command HuggingFace Hub Dataset uploader for Leonida-4D.
Requires `pip install huggingface_hub` and `HF_TOKEN` env var (or `huggingface-cli login`).
"""
import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Upload staged Leonida-4D dataset to HuggingFace Hub")
    ap.add_argument("--repo-id", required=True, help="e.g. yourname/Leonida-4D-SMPLX")
    ap.add_argument("--local-dir", type=Path, required=True, help="Path to staged dataset folder")
    ap.add_argument("--private", action="store_true", help="Create as private/gated repo first for review")
    ap.add_argument("--dry-run", action="store_true", help="List files without uploading")
    args = ap.parse_args()

    if not args.local_dir.exists():
        raise SystemExit(f"Directory not found: {args.local_dir}")

    files = [p for p in args.local_dir.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 ** 2)
    print(f"Target HF Repo: https://huggingface.co/datasets/{args.repo_id}")
    print(f"Source Folder : {args.local_dir} ({len(files)} files, {total_mb:.2f} MB)")
    if args.dry_run:
        for p in files[:25]:
            print("  ", p.relative_to(args.local_dir))
        if len(files) > 25:
            print(f"  ... (+{len(files)-25} more files)")
        return 0

    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.local_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Upload Leonida-4D dataset release",
    )
    print(f"[UPLOAD COMPLETE] https://huggingface.co/datasets/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
