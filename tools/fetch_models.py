#!/usr/bin/env python3
"""
LifeLM Model Fetch Tool (Operator CLI only)

Downloads models from Hugging Face Hub to local model directory.
Reads registry.lock.json for repo + pinned commit SHA.
Never called by the running application.
"""

import argparse
import hashlib
import json
import os
import sys
import fcntl
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelFetcher:
    def __init__(self, lock_path: Path, model_dir: Path, hf_token: str | None = None):
        self.lock_path = lock_path
        self.model_dir = model_dir.resolve()
        self.hf_token = hf_token
        self._lock_data: dict[str, Any] = {}
        self._load_lock()

    def _load_lock(self) -> None:
        if self.lock_path.exists():
            with self.lock_path.open() as f:
                self._lock_data = json.load(f)

    def _save_lock(self) -> None:
        lock_file = self.lock_path.with_suffix(".lock")
        with lock_file.open("w") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                tmp = self.lock_path.with_suffix(".tmp")
                with tmp.open("w") as tf:
                    json.dump(self._lock_data, tf, indent=2)
                os.replace(tmp, self.lock_path)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def fetch_all(self, registry_path: Path) -> dict[str, str]:
        """Download all models in registry that have hf_repo and hf_revision set."""
        with registry_path.open() as f:
            registry = json.load(f)

        repo = self._lock_data.get("hf_repo")
        revision = self._lock_data.get("hf_revision")
        if not repo or not revision:
            raise RuntimeError("HF repo or revision not set in registry.lock.json")

        results = {}
        for model in registry["models"]:
            artifact = model.get("artifact", {})
            hf_repo = artifact.get("hf_repo") or repo
            hf_revision = artifact.get("hf_revision") or revision
            filename = artifact.get("filename")
            expected_sha256 = artifact.get("sha256")

            if not filename:
                results[model["model_id"]] = "no_filename"
                continue

            dest = self.model_dir / filename
            if dest.exists():
                actual_sha256 = file_sha256(dest)
                if expected_sha256 and actual_sha256 != expected_sha256:
                    raise RuntimeError(f"Existing file {filename} has wrong hash: expected {expected_sha256}, got {actual_sha256}")
                results[model["model_id"]] = "exists"
                print(f"  {model['model_id']}: {filename} already exists (verified)")
                continue

            # Check disk space
            free = os.statvfs(self.model_dir).f_bavail * os.statvfs(self.model_dir).f_frsize
            if free < 1024 * 1024 * 1024:  # 1 GB minimum
                raise RuntimeError(f"Insufficient disk space: {free / (1024**3):.1f} GB free")

            print(f"  Downloading {model['model_id']}: {filename} from {hf_repo}@{hf_revision}...")
            try:
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=filename,
                    revision=hf_revision,
                    local_dir=self.model_dir,
                    local_dir_use_symlinks=False,
                    token=self.hf_token,
                )
                actual_sha256 = file_sha256(dest)
                if expected_sha256 and actual_sha256 != expected_sha256:
                    dest.unlink(missing_ok=True)
                    raise RuntimeError(f"Downloaded {filename} hash mismatch: expected {expected_sha256}, got {actual_sha256}")
                results[model["model_id"]] = "downloaded"
                print(f"    OK: {filename} ({actual_sha256[:16]}...)")
            except Exception as e:
                raise RuntimeError(f"Failed to download {filename}: {e}")

        return results


def main():
    parser = argparse.ArgumentParser(description="LifeLM Model Fetch Tool (Operator Only)")
    parser.add_argument("--lock", required=True, help="Path to registry.lock.json")
    parser.add_argument("--registry", required=True, help="Path to registry.json")
    parser.add_argument("--model-dir", required=True, help="Model directory")
    parser.add_argument("--hf-token", help="Hugging Face token (or set HF_TOKEN env var)")
    args = parser.parse_args()

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        print("Warning: No HF_TOKEN provided; will attempt unauthenticated download", file=sys.stderr)

    fetcher = ModelFetcher(
        lock_path=Path(args.lock),
        model_dir=Path(args.model_dir),
        hf_token=hf_token,
    )

    try:
        results = fetcher.fetch_all(Path(args.registry))
        print("\nFetch results:")
        for model_id, status in results.items():
            print(f"  {model_id}: {status}")
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()