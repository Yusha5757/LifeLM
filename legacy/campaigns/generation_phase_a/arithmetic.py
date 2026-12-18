"""Arithmetic response diagnostic with paired rivals and natural or spaced digits."""

import argparse
import json
from pathlib import Path
import re

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256
from lifelm_v02_week_3.inference.prompting import format_prompt

from .pilot import BASE, RESULTS, TOKENIZER, generate, load, save_json


TASKS = (
    ("+", 14, 29, 19),
    ("+", 25, 38, 37),
    ("-", 29, 43, 33),
    ("-", 67, 28, 29),
    ("+", -13, 26, 16),
    ("-", -16, 25, 15),
    ("*", 13, 4, 5),
    ("*", 2, -17, 17),
)


def result(op, a, b):
    return {"+": a + b, "-": a - b, "*": a * b}[op]


def make_prompt(form, op, a, b):
    word = {"+": "plus", "-": "minus", "*": "times"}[op]
    sign = "×" if op == "*" else op
    if form == "natural":
        return f"What is {a} {word} {b}?"
    if form == "symbolic":
        return f"Calculate {a} {sign} ({b})."
    return f"Compute {' '.join(str(a))} {sign} {' '.join(str(b))}. The digits of each number are separated by spaces."


@torch.inference_mode()
def score(model, tokenizer, prompt, answer):
    prefix = tokenizer.encode(prompt).ids
    ids = tokenizer.encode(prompt + " " + str(answer)).ids
    assert prefix == ids[:len(prefix)]
    inp = torch.tensor([ids[:-1]])
    select = torch.arange(len(prefix) - 1, len(ids) - 1)
    logits = model.supervised_logits(inp, select)
    values = logits.log_softmax(-1).gather(1, torch.tensor(ids[len(prefix):])[:, None])
    return float(values.sum()), tokenizer.encode(prompt + " " + str(answer)).tokens[len(prefix):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--sha256", default=CHECKPOINT_SHA256)
    parser.add_argument("--label", default="base", choices=("base", "ramp"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model, identity = load(args.checkpoint, args.sha256)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    neutral = format_prompt("Give an integer.", "qa")
    rows = []
    for form in ("natural", "symbolic", "spaced"):
        for pair, (op, a, b, c) in enumerate(TASKS):
            for side, (x, y) in enumerate(((b, c), (c, b))):
                question = make_prompt(form, op, a, x)
                prompt = format_prompt(question, "qa")
                gold, wrong = result(op, a, x), result(op, a, y)
                gold_logp, tokens = score(model, tokenizer, prompt, gold)
                foil_logp, _ = score(model, tokenizer, prompt, wrong)
                neutral_gap = score(model, tokenizer, neutral, gold)[0] - score(model, tokenizer, neutral, wrong)[0]
                rows.append(dict(form=form, pair=pair, side=side, expected=gold, rival=wrong,
                                 prompt=tokenizer.encode(prompt).ids, question=question,
                                 operands=[tokenizer.encode(" " + str(z)).tokens for z in (a, x)],
                                 answer_tokens=tokens, forced_gap=gold_logp - foil_logp,
                                 calibrated_gap=gold_logp - foil_logp - neutral_gap))
    raw = generate(model, tokenizer, rows, cap=16, collect_choice=False)
    for row in raw:
        leading = re.match(r"^\s*(-?\d+)\b", row["text"])
        exact = re.fullmatch(r"\s*(-?\d+)[.!]?\s*", row["text"])
        row["leading_correct"] = bool(leading and int(leading[1]) == row["expected"])
        row["exact"] = bool(exact and int(exact[1]) == row["expected"])
    result_summary = {}
    for form in ("natural", "symbolic", "spaced"):
        items = [item for item in raw if item["form"] == form]
        result_summary[form] = {
            name: dict(items=sum(test(row) for row in items),
                       pairs=sum(all(test(item) for item in items if item["pair"] == pair) for pair in range(len(TASKS))))
            for name, test in (("exact", lambda item: item["exact"]),
                               ("leading", lambda item: item["leading_correct"]),
                               ("forced", lambda item: item["forced_gap"] > 0),
                               ("calibrated", lambda item: item["calibrated_gap"] > 0))
        }
    save_json(RESULTS / f"arithmetic-{args.label}.json",
              dict(sha256=identity, summary=result_summary, outputs=raw))
    print(json.dumps(result_summary), flush=True)


if __name__ == "__main__":
    main()
