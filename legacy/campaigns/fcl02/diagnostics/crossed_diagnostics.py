#!/usr/bin/env python3
"""Crossed-query likelihood, first-token rank, and assignment-sensitivity diagnostics."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ROOT = C.ROOT


def entity_answers(panel):
    groups = {}
    for r in panel:
        if r["category"] != "crossed_comprehension":
            continue
        g = groups.setdefault(r["group"], {})
        g[r["queried_entity"]] = r["gold"]
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(C.CHECKPOINTS))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tok = C.get_tokenizer()
    panel = [r for r in C.load_panel() if r["category"] == "crossed_comprehension"]
    groups = entity_answers(panel)
    free = json.loads(Path("independent-research/FCL-02/FCL-02-RESULTS/evaluations/manual_scores.json").read_text())

    all_rows, summary = [], {}
    for name in args.models:
        model = C.load_model(C.CHECKPOINTS[name])
        rows = []
        for rec in panel:
            others = [v for k, v in groups[rec["group"]].items() if k != rec["queried_entity"]]
            distractor = others[0]
            gold = C.token_ce(model, tok, rec["prompt"], rec["gold"])
            dist = C.token_ce(model, tok, rec["prompt"], distractor)
            margin = gold["answer_logprob_sum"] - dist["answer_logprob_sum"]
            row = {
                "model": name, "id": rec["id"], "group": rec["group"],
                "variant": rec["variant"], "queried_entity": rec["queried_entity"],
                "evidence_order": rec["evidence_order"], "gold": rec["gold"],
                "distractor": distractor,
                "gold_logprob_sum": gold["answer_logprob_sum"],
                "distractor_logprob_sum": dist["answer_logprob_sum"],
                "gold_logprob_per_token": gold["answer_logprob_sum"] / gold["answer_tokens"],
                "distractor_logprob_per_token": dist["answer_logprob_sum"] / dist["answer_tokens"],
                "margin_sum": margin,
                "forced_choice_sequence_correct": margin > 0,
                "forced_choice_first_token_correct": gold["first_answer_rank"] == 1,
                "gold_first_token_rank": gold["first_answer_rank"],
                "distractor_first_token_rank": dist["first_answer_rank"],
                "gold_answer_tokens": gold["answer_tokens"],
            }
            rows.append(row)
        # Query-swap sensitivity: within fixed evidence order, compare margin sign.
        pairs = []
        by_key = {(r["group"], r["evidence_order"], r["queried_entity"]): r for r in rows}
        for g in sorted({r["group"] for r in rows}):
            for order in ("a_first", "b_first"):
                a = next((r for r in rows if r["group"] == g and r["evidence_order"] == order
                          and r["queried_entity"].endswith(("Aurora", "Kestrel", "fraud team", "language team"))), None)
                b = next((r for r in rows if r["group"] == g and r["evidence_order"] == order
                          and a is not None and r["queried_entity"] != a["queried_entity"]), None)
                if a and b:
                    pairs.append({"group": g, "evidence_order": order,
                                  "entity_1": a["queried_entity"], "entity_2": b["queried_entity"],
                                  "margin_1": a["margin_sum"], "margin_2": b["margin_sum"],
                                  "margin_sign_flipped": (a["margin_sum"] > 0) != (b["margin_sum"] > 0),
                                  "gold_lp_change_1_to_2": b["gold_logprob_sum"] - a["gold_logprob_sum"]})
        free_correct = free["summary"][name]["crossed_correct"] if name in free["summary"] else None
        summary[name] = {
            "forced_choice_sequence_correct": sum(r["forced_choice_sequence_correct"] for r in rows),
            "forced_choice_first_token_correct": sum(r["forced_choice_first_token_correct"] for r in rows),
            "total": len(rows),
            "mean_gold_first_token_rank": sum(r["gold_first_token_rank"] for r in rows) / len(rows),
            "median_gold_first_token_rank": sorted(r["gold_first_token_rank"] for r in rows)[len(rows) // 2],
            "mean_margin_sum": sum(r["margin_sum"] for r in rows) / len(rows),
            "query_swap_pairs": pairs,
            "free_generation_crossed_correct": free_correct,
        }
        all_rows.extend(rows)
        print(name, json.dumps({k: v for k, v in summary[name].items() if k != "query_swap_pairs"}), flush=True)

    with open(ROOT / "evaluations" / "crossed_likelihood.jsonl", "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    (ROOT / "evaluations" / "crossed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
