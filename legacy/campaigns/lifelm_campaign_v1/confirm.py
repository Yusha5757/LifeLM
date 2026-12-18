"""Score the unused examples in the new campaign monitor without feeding decisions back."""

import argparse
from pathlib import Path

import torch

from lifelm_posttrain_v1 import checkpoint, data, trainer
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256
from .policy import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "tokenizer", "base", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidate", nargs=3, action="append", default=[], metavar=("KEY", "FILE", "SHA"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    manifest = data.load_manifest(args.manifest, args.manifest_sha256)
    tokenizer = data.load_tokenizer(args.tokenizer)
    root = args.manifest.parent
    cases = data.load_instructions(root, manifest, "confirmation.jsonl", tokenizer, "confirmation")
    if len(cases) != 80:
        raise ValueError("Expected 80 reserved confirmation cases")
    lookup = {x.row["id"]: x.row for x in cases}
    replay = {domain: windows[12:24] for domain, windows in data.load_replay(root, manifest, "monitor").items()}
    config = trainer.Config(precision="fp32", monitor_per_family=8, replay_monitor_windows=12)

    def score(path, digest, candidate):
        weights = checkpoint.starting_weights(path, digest, candidate)
        model = trainer.load_model(weights, config, device).eval()
        del weights
        result = trainer.monitor(model, tokenizer, cases, replay, device, config)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    base = score(args.base, CHECKPOINT_SHA256, False)
    results = {"base": summarize(base, base, lookup)}
    for key, file, digest in args.candidate:
        results[key] = summarize(score(Path(file), digest, True), base, lookup)
    checkpoint.atomic_json(args.out, {"scope": "unused cases of adaptive families only; original gates are local",
                                     "results": results})


if __name__ == "__main__":
    main()
