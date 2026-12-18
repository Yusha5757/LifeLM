"""Apply the historical human-reviewed 64-prompt gate to a native checkpoint."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from fcl03.checkpointing import file_sha256, weights_digest
from fcl03.historical import score_behavioral_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("raw_generation", type=Path)
    parser.add_argument("human_review", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.raw_generation.read_text())
    review = json.loads(args.human_review.read_text())
    if file_sha256(args.checkpoint) != review["checkpoint_sha256"]:
        raise ValueError("Human review checkpoint SHA-256 mismatch")
    if file_sha256(args.raw_generation) != review["raw_generation_sha256"]:
        raise ValueError("Human review raw-results SHA-256 mismatch")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if weights_digest(payload["model"]) != raw["weights_sha256"]:
        raise ValueError("Raw generation was produced by different model weights")
    result = score_behavioral_gate(raw["behavioral_64"], review, raw["formal_drift"])
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
