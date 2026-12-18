#!/usr/bin/env python3
"""Matched quick retention check on the original three domains.

Uses disjoint validation streams from the pretraining corpus (never trained on
in FCL-02). Deterministic fixed chunks, native context 256, teacher-forced CE.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG

ROOT = Path("independent-research/FCL-02")
DIR = Path("lifelm_v02_week_3/data/tokenized_v02")
DOMAINS = ["math", "ml", "english"]


def load(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = LifeLMGPT(payload.get("model_config", MODEL_CONFIG))
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()


def score(model, domain, n_chunks=24, ctx=256, stride=100_000):
    arr = np.memmap(DIR / domain / "validation.bin", dtype=np.uint16, mode="r")
    total, count = 0.0, 0
    with torch.inference_mode():
        for i in range(n_chunks):
            start = (i * stride) % max(1, arr.size - ctx - 1)
            toks = torch.from_numpy(np.asarray(arr[start:start + ctx], dtype=np.int64)).unsqueeze(0)
            logits = model(toks)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                toks[:, 1:].reshape(-1), reduction="sum")
            total += float(loss)
            count += toks.size(1) - 1
    return {"nll_per_token": total / count, "tokens": count, "chunks": n_chunks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True,
                    help="name=path pairs")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    out = {}
    for pair in args.model:
        name, path = pair.split("=", 1)
        model = load(Path(path), device)
        out[name] = {d: score(model, d) for d in DOMAINS}
        print(name, {d: round(out[name][d]["nll_per_token"], 4) for d in DOMAINS}, flush=True)

    base = out.get("base")
    if base:
        out["drift_vs_base"] = {
            m: {d: round(v[d]["nll_per_token"] - base[d]["nll_per_token"], 4) for d in DOMAINS}
            for m, v in out.items() if m not in ("base", "drift_vs_base") and isinstance(v, dict)
        }
    (ROOT / "evaluations" / "retention_quick.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out.get("drift_vs_base", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
