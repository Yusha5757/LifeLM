"""Assemble and fully hash-verify the local private Kaggle input ZIP."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, TOKENIZER_SHA256, file_sha256, verify_sha256

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "artifacts_v02/posttrain_v1_20261210"


def files(base):
    sources = sorted((ROOT / "lifelm_posttrain_v1").glob("*.py"))
    runtime = ROOT / "lifelm_v02_week_3"
    sources += [runtime / name for name in ("__init__.py", "train_sft.py", "transformer.py")]
    sources += sorted((runtime / "inference").glob("*.py"))
    entries = {str(path.relative_to(ROOT)): path for path in sources}
    tokenizer = runtime / "data/bpe_16k/tokenizer.json"
    verify_sha256(tokenizer, TOKENIZER_SHA256)
    entries[str(tokenizer.relative_to(ROOT))] = tokenizer
    manifest = RELEASE / "data/manifest.json"
    content = json.loads(manifest.read_text())
    entries["data/manifest.json"] = manifest
    for name, row in content["files"].items():
        path = manifest.parent / name
        verify_sha256(path, row["sha256"])
        entries[f"data/{name}"] = path
    for path in sorted((RELEASE / "configs").glob("*.json")):
        entries[f"configs/{path.name}"] = path
    verify_sha256(base, CHECKPOINT_SHA256)
    entries["weights/best_model.pt"] = base
    return entries


def build(destination, base):
    entries = files(base)
    checksums = {name: file_sha256(path) for name, path in entries.items()}
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as file, ZipFile(file, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name, path in entries.items():
                archive.write(path, name)
            archive.writestr("bundle_receipt.json", json.dumps(checksums, indent=2))
        with ZipFile(destination) as archive:
            if set(archive.namelist()) != checksums.keys() | {"bundle_receipt.json"}:
                raise ValueError("Wrong ZIP members")
            for name, digest in checksums.items():
                with archive.open(name) as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                        raise ValueError(f"Bundle changed or corrupted {name}")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return {"archive": str(destination), "bytes": destination.stat().st_size,
            "sha256": file_sha256(destination), "verified_members": len(checksums),
            "base_sha256": checksums["weights/best_model.pt"],
            "manifest_sha256": checksums["data/manifest.json"], "verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.base), indent=2))
