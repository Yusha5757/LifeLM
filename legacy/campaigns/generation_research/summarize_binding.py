"""Summarize exact groups, false abstentions and BPE length strata from raw pilot outputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics

from research.lifelm_generation_phase_a.pilot import save_json


def norm(text):
    return " ".join(text.casefold().strip().rstrip(".!?").split())


def summarize(path):
    data = json.loads(path.read_text())
    pairs = defaultdict(list)
    lengths = defaultdict(lambda: dict(items=0, exact=0, first_ranked=0))
    missing = 0
    for item in data["outputs"]:
        if item["query"] == 2:
            continue
        text = norm(item["text"])
        missing += int(bool(re.fullmatch(r"(unknown|not provided|not stated|not specified)", text)))
        pairs[item["group"], item["order"]].append((text, item["exact"]))
        length = lengths[len(item["answer"])]
        length["items"] += 1
        length["exact"] += item["exact"]
        length["first_ranked"] += item["forced"]["gap"] > 0
    return dict(**data["summary"], false_abstentions=missing, query_swaps=len(pairs),
                same_output_under_query_swap=sum(len({p[0] for p in pair}) == 1 for pair in pairs.values()),
                both_queries_correct=sum(all(item[1] for item in pair) for pair in pairs.values()),
                by_answer_bpe_length=dict(lengths))


def summarize_updates(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summary = {"updates": len(rows), "wall": rows[-1]["elapsed_seconds"]}
    for key in ("input_tokens", "answer_tokens", "eos_targets"):
        summary[key] = sum(r[key] for r in rows)
    for field in ("answer_ce", "route_ce", "replay_ce", "grad_norm"):
        summary[field + "_first20"] = statistics.fmean(r[field] for r in rows[:20])
        summary[field + "_last20"] = statistics.fmean(r[field] for r in rows[-20:])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for folder in sorted(args.folder.glob("binding-*")):
        if not (folder / "report.json").is_file():
            continue
        pieces = {}
        for name in ("dev", "confirm", "step-080-dev"):
            file = folder / (name + ".json")
            if file.is_file():
                pieces[name] = summarize(file)
        journal = folder / "updates.jsonl"
        if journal.is_file():
            pieces["training"] = summarize_updates(journal)
        results[folder.name] = pieces
    save_json(args.output, results)


if __name__ == "__main__":
    main()
