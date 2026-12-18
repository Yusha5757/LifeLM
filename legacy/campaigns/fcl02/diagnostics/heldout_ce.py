#!/usr/bin/env python3
"""Measure normalized answer-content CE and separate EOS CE on held-out data."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ROOT = C.ROOT


def agg(rows):
    a_tokens = sum(r["answer_tokens"] for r in rows)
    a_sum = sum(r["answer_ce_sum"] for r in rows)
    eos_sum = sum(r["eos_ce"] for r in rows)
    return {
        "examples": len(rows),
        "answer_tokens": a_tokens,
        "answer_ce_token_weighted": a_sum / a_tokens if a_tokens else None,
        "answer_ce_example_mean": sum(r["answer_ce_mean"] for r in rows) / len(rows) if rows else None,
        "eos_ce_mean": eos_sum / len(rows) if rows else None,
        "eos_ce_sum": eos_sum,
        "first_answer_rank_median": sorted(r["first_answer_rank"] for r in rows)[len(rows) // 2] if rows else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base", "sft64"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tok = C.get_tokenizer()
    examples = [json.loads(l) for l in open(ROOT / "data" / "heldout_source_disjoint_v1.jsonl")]
    evaldir = ROOT / "evaluations"
    evaldir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for name in args.models:
        model = C.load_model(C.CHECKPOINTS[name])
        rows = []
        for ex in examples:
            r = C.token_ce(model, tok, ex["prompt"], ex["answer"])
            rows.append({**ex, **r})
        with open(evaldir / f"heldout_ce_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[name] = {
            "overall": agg(rows),
            "by_source": {s: agg([r for r in rows if r["source"] == s])
                          for s in sorted({r["source"] for r in rows})},
            "by_capability": {c: agg([r for r in rows if r["capability"] == c])
                              for c in sorted({r["capability"] for r in rows})},
        }
        print(name, json.dumps(summary[name]["overall"]), flush=True)

    if "base" in summary and "sft64" in summary:
        summary["delta_sft64_minus_base"] = {
            "overall": {
                "answer_ce_token_weighted": summary["sft64"]["overall"]["answer_ce_token_weighted"]
                - summary["base"]["overall"]["answer_ce_token_weighted"],
                "eos_ce_mean": summary["sft64"]["overall"]["eos_ce_mean"]
                - summary["base"]["overall"]["eos_ce_mean"],
            },
            "by_capability": {c: {
                "answer_ce_token_weighted": summary["sft64"]["by_capability"][c]["answer_ce_token_weighted"]
                - summary["base"]["by_capability"][c]["answer_ce_token_weighted"],
                "eos_ce_mean": summary["sft64"]["by_capability"][c]["eos_ce_mean"]
                - summary["base"]["by_capability"][c]["eos_ce_mean"],
            } for c in summary["base"]["by_capability"]},
        }
    (evaldir / "heldout_ce_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
