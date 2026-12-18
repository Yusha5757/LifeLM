#!/usr/bin/env python3
"""Cached vs uncached greedy generation parity on representative prompts."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ROOT = C.ROOT
PROMPT_IDS = ["x1_preprocessing_a_q_a_first", "x2_metric_b_q_b_first", "ml1", "cv4"]


def main():
    torch.set_num_threads(8)
    tok = C.get_tokenizer()
    panel = {r["id"]: r for r in C.load_panel()}
    rows = []
    for name in ("base", "sft64"):
        model = C.load_model(C.CHECKPOINTS[name])
        for pid in PROMPT_IDS:
            prompt = panel[pid]["prompt"]
            cached = C.generate_cached(model, tok, prompt, max_new=32)
            uncached = C.generate_uncached(model, tok, prompt, max_new=32)
            rows.append({
                "model": name, "id": pid, "prompt": prompt,
                "cached_ids": cached["ids"], "uncached_ids": uncached["ids"],
                "cached_text": cached["text"], "uncached_text": uncached["text"],
                "exact_parity": cached["ids"] == uncached["ids"],
                "cached_seconds": cached["seconds"], "uncached_seconds": uncached["seconds"],
            })
            print(name, pid, "PARITY" if rows[-1]["exact_parity"] else "MISMATCH",
                  len(cached["ids"]), f"{cached['seconds']:.2f}s/{uncached['seconds']:.2f}s", flush=True)
    (ROOT / "evaluations" / "cache_parity.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"all_exact_parity": all(r["exact_parity"] for r in rows),
                      "checks": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
