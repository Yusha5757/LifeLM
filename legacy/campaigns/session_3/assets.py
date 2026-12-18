"""Integrity checks for the private dataset and native state."""

import hashlib
import json
from pathlib import Path

from lifelm_v02_week_3.inference.load_model import file_sha256, verify_sha256

MANIFEST = "input-manifest.json"
BUNDLE_NAMES = {"parent.pt", "tokenizer.json", "task.json", "replay.npy", "frozen.json"}
PARENT_TENSOR = "ddb5ba65e5836f34f370fbff77db30a1bdc2b1973865b7bebaaa04f220caa7f0"
RAMP_SHA = "a0689f50e8fe6d1ff55891f87d6cd939169d9224e0b807d1367990e79a19bd1d"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_inputs(folder, expected):
    path = folder / MANIFEST
    verify_sha256(path, expected)
    manifest = json.loads(path.read_text())
    if manifest["format"] != "lifelm-session3-input-v1" or set(manifest["files"]) != BUNDLE_NAMES:
        raise ValueError("Unrecognized input manifest schema")
    for name, expected_sha in manifest["files"].items():
        verify_sha256(folder / name, expected_sha)
    return manifest


def read_json(path):
    return json.loads(Path(path).read_text())
