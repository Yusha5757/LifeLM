#!/usr/bin/env python3
"""FCL-02 frozen-panel screening evaluation.

Greedy decoding, max 64 new tokens, identical conditions for every model.
Writes raw generations incrementally so partial results survive interruption.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG

ROOT = Path("independent-research/FCL-02")
PANEL = ROOT / "panels" / "screening_panel_v1.jsonl"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(path: Path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = payload.get("model_config", MODEL_CONFIG)
    # FCL-01 checkpoints recorded context_length=256 but contain no RoPE buffers;
    # architecture weights are identical, so evaluate with native 2048 RoPE tables.
    arch = {k: v for k, v in cfg.items() if k != "context_length"}
    expected_arch = {k: v for k, v in MODEL_CONFIG.items() if k != "context_length"}
    if arch != expected_arch:
        raise ValueError(f"Unexpected model architecture in {path}: {cfg}")
    model = LifeLMGPT(MODEL_CONFIG)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new=64, device="cpu"):
    ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([ids], device=device)
    generated = []
    cache = None
    stopped = False
    t0 = time.time()
    for _ in range(max_new):
        if cache is None:
            logits, cache = model(input_ids, use_cache=True)
        else:
            logits, cache = model(torch.tensor([[next_id]], device=device), use_cache=True, kv_cache=cache)
        next_id = int(torch.argmax(logits[0, -1, :]).item())
        if next_id == 0:
            stopped = True
            break
        generated.append(next_id)
    return {
        "generation": tokenizer.decode(generated),
        "generated_token_ids": generated,
        "n_generated": len(generated),
        "stopped_on_eos": stopped,
        "gen_seconds": round(time.time() - t0, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    panel = [json.loads(l) for l in open(PANEL)]

    out_dir = ROOT / "raw_generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}.jsonl"

    done = set()
    if out_path.exists() and not args.overwrite:
        for line in open(out_path):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass

    ckpt = Path(args.checkpoint)
    meta = {
        "model": args.model,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": file_sha256(ckpt),
        "panel_sha256": file_sha256(PANEL),
        "max_new_tokens": args.max_new,
        "decoding": "greedy",
    }
    print(json.dumps(meta), flush=True)

    model = load_model(ckpt, device)
    nparams = sum(p.numel() for p in model.parameters())
    meta["n_parameters"] = nparams
    print("params", nparams, flush=True)

    mode = "a" if (out_path.exists() and not args.overwrite) else "w"
    with open(out_path, mode) as f:
        for rec in panel:
            if rec["id"] in done:
                continue
            g = generate(model, tokenizer, rec["prompt"], max_new=args.max_new, device=device)
            row = {
                **{k: rec[k] for k in ("id", "category", "group", "variant", "prompt", "gold")},
                **meta,
                **g,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{rec['id']:28s} {g['n_generated']:3d} tok {g['gen_seconds']:6.2f}s {g['generation'][:80]!r}", flush=True)

    n = sum(1 for _ in open(out_path))
    print(f"DONE {args.model}: {n} rows -> {out_path}", flush=True)
    (out_dir / f"{args.model}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
