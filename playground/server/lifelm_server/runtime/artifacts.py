import hashlib
import json
import os
import fcntl
from pathlib import Path
from typing import Any
from dataclasses import dataclass

from .protocol import RuntimeError_


class ArtifactError(RuntimeError_):
    code = "artifact_error"


@dataclass(frozen=True)
class ArtifactInfo:
    path: Path
    size_bytes: int
    sha256: str


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_path_under_root(path: Path, root: Path) -> Path:
    try:
        resolved = path.resolve()
        root_resolved = root.resolve()
        resolved.relative_to(root_resolved)
    except (ValueError, OSError):
        raise ArtifactError("Path traversal or escape attempt")
    if resolved.is_symlink():
        raise ArtifactError("Symlinks not allowed")
    return resolved


class ArtifactStore:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).resolve()
        self.verified_cache_path = self.model_dir / "verified.json"
        self._verified_cache: dict[str, dict[str, Any]] = {}
        self._load_verified_cache()

    def _load_verified_cache(self) -> None:
        if self.verified_cache_path.exists():
            try:
                with self.verified_cache_path.open() as f:
                    self._verified_cache = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._verified_cache = {}

    def _cache_key(self, path: Path) -> str:
        stat = path.stat()
        return f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}"

    def resolve(self, filename: str) -> ArtifactInfo:
        """Resolve filename under model_dir, verify size and SHA-256."""
        if not filename or filename.startswith("/") or ".." in filename:
            raise ArtifactError("Invalid filename")

        path = self.model_dir / filename
        resolved = _verify_path_under_root(path, self.model_dir)

        if not resolved.exists():
            raise ArtifactError(f"File not found: {filename}")

        if not (resolved.suffix == ".safetensors" or resolved.name == "tokenizer.json"):
            raise ArtifactError(f"Unsupported file format: {filename}")

        size = resolved.stat().st_size
        cache_key = self._cache_key(resolved)
        cached = self._verified_cache.get(cache_key)

        if cached and cached.get("sha256"):
            sha256 = cached["sha256"]
        else:
            sha256 = _file_sha256(resolved)

        return ArtifactInfo(path=resolved, size_bytes=size, sha256=sha256)

    def verify(self, filename: str, expected_sha256: str, expected_size: int | None = None) -> ArtifactInfo:
        """Verify artifact matches expected hash and optionally size."""
        info = self.resolve(filename)
        if info.sha256 != expected_sha256:
            raise ArtifactError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha256}, got {info.sha256}"
            )
        if expected_size is not None and info.size_bytes != expected_size:
            raise ArtifactError(
                f"Size mismatch for {filename}: expected {expected_size}, got {info.size_bytes}"
            )
        return info


class FetchModels:
    """Operator-only CLI for downloading models from HF Hub. Never called by running app."""

    def __init__(self, lock_path: str | Path, model_dir: str | Path, hf_token: str | None = None):
        self.lock_path = Path(lock_path)
        self.model_dir = Path(model_dir).resolve()
        self.hf_token = hf_token
        self._lock_data: dict[str, Any] = {}
        self._load_lock()

    def _load_lock(self) -> None:
        if self.lock_path.exists():
            with self.lock_path.open() as f:
                self._lock_data = json.load(f)

    def _save_lock(self) -> None:
        # Atomic write with file lock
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

    def fetch_all(self, registry_models: list[dict[str, Any]]) -> dict[str, str]:
        """Download all models in registry that have hf_repo and hf_revision set."""
        from huggingface_hub import hf_hub_download

        results = {}
        repo = self._lock_data.get("hf_repo")
        revision = self._lock_data.get("hf_revision")
        if not repo or not revision:
            raise ArtifactError("HF repo or revision not set in registry.lock.json")

        for model in registry_models:
            artifact = model.get("artifact", {})
            hf_repo = artifact.get("hf_repo") or repo
            hf_revision = artifact.get("hf_revision") or revision
            filename = artifact.get("filename")
            expected_sha256 = artifact.get("sha256")

            if not filename:
                continue

            dest = self.model_dir / filename
            if dest.exists():
                # Verify existing
                actual_sha256 = _file_sha256(dest)
                if expected_sha256 and actual_sha256 != expected_sha256:
                    raise ArtifactError(f"Existing file {filename} has wrong hash")
                results[model["model_id"]] = "exists"
                continue

            # Check disk space
            free = os.statvfs(self.model_dir).f_bavail * os.statvfs(self.model_dir).f_frsize
            if free < 1024 * 1024 * 1024:  # 1 GB minimum
                raise ArtifactError("Insufficient disk space")

            # Download to temp, verify, atomic move
            tmp = dest.with_suffix(".tmp")
            try:
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=filename,
                    revision=hf_revision,
                    local_dir=self.model_dir,
                    local_dir_use_symlinks=False,
                    token=self.hf_token,
                )
                # hf_hub_download saves directly to local_dir/filename
                # Move from temp if needed
                if tmp.exists():
                    os.replace(tmp, dest)
                actual_sha256 = _file_sha256(dest)
                if expected_sha256 and actual_sha256 != expected_sha256:
                    dest.unlink(missing_ok=True)
                    raise ArtifactError(f"Downloaded {filename} hash mismatch")
                results[model["model_id"]] = "downloaded"
            except Exception as e:
                tmp.unlink(missing_ok=True)
                raise ArtifactError(f"Failed to download {filename}: {e}")

        return results