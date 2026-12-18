#!/usr/bin/env python3
"""Compare Q/A and User/Assistant serialization on the frozen 24-prompt panel."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.ROOT / "raw_generations"


def to_user_assistant(prompt):
    if prompt.startswith("Context: "):
        ctx, rest = prompt.split("\n", 1)
        if not rest.startswith("Question: "):
            raise ValueError("unexpected crossed prompt format")
        question = rest[len("Question: "):]
        if not question.endswith("\nAnswer:"):
            raise ValueError("unexpected crossed prompt ending")
        question = question[:-len("\nAnswer:")]
        return f"{ctx}\nUser: {question}\nAssistant:"
    if prompt.startswith("Question: ") and prompt.endswith("\nAnswer:"):
        question = prompt[len("Question: "):-len("\nAnswer:")]
        return f"User: {question}\nAssistant:"
    raise ValueError("unrecognized prompt format")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(C.CHECKPOINTS))
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = C.get_tokenizer()
    panel = C.load_panel()
    OUT.mkdir(parents=True, exist_ok=True)

    for name in args.models:
        path = C.CHECKPOINTS[name]
        model = C.load_model(path)
        for ser in ("qa", "ua"):
            out = OUT / f"{name}_{ser}.jsonl"
            if out.exists() and not args.overwrite:
                continue
            meta = {"model": name, "serialization": ser, "checkpoint": path,
                    "checkpoint_sha256": C.sha256(path), "panel_sha256": C.sha256(C.PANEL),
                    "max_new_tokens": args.max_new, "decoding": "greedy"}
            with open(out, "w") as f:
                for rec in panel:
                    prompt = rec["prompt"] if ser == "qa" else to_user_assistant(rec["prompt"])
                    g = C.generate_cached(model, tok, prompt, max_new=args.max_new)
                    row = {**rec, "serialization": ser, "serialized_prompt": prompt,
                           "generation": g["text"], "generated_token_ids": g["ids"],
                           "n_generated": g["n_generated"], "stopped_on_eos": g["stopped_on_eos"],
                           "gen_seconds": g["seconds"], **meta}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            (OUT / f"{name}_{ser}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"DONE {name} {ser}", flush=True)


if __name__ == "__main__":
    main()
