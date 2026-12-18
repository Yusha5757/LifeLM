"""Evaluate existing or interpolated weights on independent, local monitoring panels."""

import argparse
import json
from pathlib import Path

import torch

from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256
from .checkpoint import atomic_json, starting_weights
from .data import load_instructions, load_manifest, load_replay, load_tokenizer
from .trainer import Config, load_model, monitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--alpha", type=float, default=1.)
    parser.add_argument("--per-family", default=4, type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or not 1 <= args.per_family <= 8 or (
            args.candidate is not None and args.candidate_sha256 is None):
        parser.error("Require alpha in [0, 1], 1–8 cases per family and a verified candidate SHA-256")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    config = Config(precision="fp32", monitor_per_family=args.per_family, replay_monitor_windows=12)
    if args.candidate is None:
        weights = starting_weights(args.base, CHECKPOINT_SHA256, False)
    else:
        weights = starting_weights(args.candidate, args.candidate_sha256, True)
        if args.alpha != 1.:
            anchor = starting_weights(args.base, CHECKPOINT_SHA256, False)
            weights = {key: torch.lerp(anchor[key], value, args.alpha) for key, value in weights.items()}
    model = load_model(weights, config, device).eval()
    del weights
    manifest = load_manifest(args.manifest, args.manifest_sha256)
    directory = args.manifest.parent
    tokenizer = load_tokenizer(args.tokenizer)
    records = load_instructions(directory, manifest, "monitor.jsonl", tokenizer, "monitor")
    replay = load_replay(directory, manifest, "monitor")
    result = monitor(model, tokenizer, records, replay, device, config)
    atomic_json(args.out, {"source_sha256": args.candidate_sha256 or CHECKPOINT_SHA256,
                           "alpha": args.alpha, "torch": str(torch.__version__), **result})


if __name__ == "__main__":
    main()
