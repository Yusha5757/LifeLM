"""One-time author-disjoint free-generation confirmation for trained endpoints."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, verify_sha256
from research.lifelm_generation_final.binding_pilot import PARENTS, start_model
from research.lifelm_generation_phase_a.pilot import TOKENIZER, encode, generate, load, save_json


FIXTURES = Path(__file__).resolve().parent / "data/independent_confirmation.json"
FIXTURES_SHA = "0e20ae12bb58ee99a6d83c51cacd7f5f4224a6fac4c055ce70dbdaf5e6c86d1b"


def rendered(fixture, instruction, swap, query, order, distractor_key):
    keys = fixture["records"]
    values = fixture["values"]
    facts = [key.format(value=values[index ^ swap]) for index, key in enumerate(keys)]
    if order:
        facts.reverse()
    question = fixture["questions"][query]
    prompt = " ".join([fixture["intro"], facts[0], fixture[distractor_key], facts[1],
                       "\n" + question, instruction])
    target = values[query ^ swap] if query != 2 else "unknown"
    rival = values[query ^ swap ^ 1] if query != 2 else values[0]
    return prompt, target, rival


def cases(tokenizer):
    verify_sha256(FIXTURES, FIXTURES_SHA)
    spec = json.loads(FIXTURES.read_text())
    for fixture in spec["fixtures"]:
        conditions = [("full", swap, query, order, "distractor")
                      for swap, query, order in product((0, 1), repeat=3)]
        conditions.append(("missing", 0, 2, 0, "distractor"))
        if "changed_distractor" in fixture:
            conditions.extend(("distractor-swap", 0, query, 0, "changed_distractor") for query in (0, 1))
        for kind, swap, query, order, distractor in conditions:
            prompt, target, rival = rendered(fixture, spec["instruction"], swap, query, order, distractor)
            yield dict(encode(tokenizer, (fixture["id"], prompt, target, rival)),
                       kind=kind, swap=swap, query=query, order=order, criterion=fixture["criterion"])


def normalize(text):
    return " ".join(text.casefold().strip().rstrip(".!?").split())


def outcome(rows):
    groups = defaultdict(list)
    for row in rows:
        row["exact"] = normalize(row["text"]) == normalize(row["expected"])
        groups[row["family"]].append(row)
    return {
        "exact_items": sum(row["exact"] for row in rows), "items": len(rows),
        "complete_groups": sum(all(row["exact"] for row in group) for group in groups.values()),
        "groups": len(groups), "eos": sum(row["eos"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="blend", choices=PARENTS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.sha256):
        parser.error("Supply both --checkpoint and --sha256")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    verify_sha256(TOKENIZER, TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    model, digest = (load(args.checkpoint, args.sha256) if args.checkpoint else start_model(args.parent))
    rows = list(cases(tokenizer))
    assert len({row["question"] for row in rows}) == len(rows)
    results = generate(model, tokenizer, rows, cap=10, collect_choice=True)
    summary = {kind: outcome([row for row in results if row["kind"] == kind])
               for kind in ("full", "missing", "distractor-swap")}
    save_json(args.out, dict(checkpoint=digest, fixture_sha256=FIXTURES_SHA, summary=summary, outputs=results))
    print(digest, summary, flush=True)


if __name__ == "__main__":
    main()
