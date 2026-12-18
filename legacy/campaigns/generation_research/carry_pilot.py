"""Train one exact place-value action alongside direct addition on native CPU."""

import argparse
from collections import defaultdict
from itertools import combinations_with_replacement
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, verify_sha256
from research.lifelm_generation_final.binding_pilot import record_model, start_model
from research.lifelm_generation_phase_a.explanations import CORPUS, corpus_streams, lm_loss, retention, windows
from research.lifelm_generation_phase_a.pilot import TOKENIZER, encode, examples_to_batch, generate, save_json


STEPS = 48
WARMUP = 6
SEED = 472719
RATE = 3e-5


def digit_key(a, b):
    return tuple(sorted((a % 10, b % 10)))


def carry(a, b):
    return (a % 10 + b % 10) // 10


def split():
    rng = random.Random(SEED)
    units = list(combinations_with_replacement(range(10), 2))
    held = set()
    for remainder in (1, 2, 4, 6):
        alternatives = []
        for offset in (0, 10):
            alternatives.append(rng.choice([key for key in units if sum(key) == remainder + offset]))
        held.update(alternatives)
    train = {0: [], 1: []}
    checks = defaultdict(lambda: {0: [], 1: []})
    for a, b in combinations_with_replacement(range(10, 90), 2):
        if 40 <= a + b <= 98:
            flag = carry(a, b)
            if digit_key(a, b) in held:
                checks[(a // 10, b // 10, (a + b) % 10)][flag].append((a, b))
            else:
                train[flag].append((a, b))
    for rows in train.values():
        rng.shuffle(rows)
    schedule = [case for pair in zip(train[0][:STEPS * 2], train[1][:STEPS * 2], strict=True)
                for case in pair]
    rng.shuffle(schedule)
    cases = [[rng.choice(sides[label]) for label in (0, 1)]
             for sides in checks.values() if all(sides.values())]
    rng.shuffle(cases)
    test = cases[:24]
    assert len(test) == 24 and len(schedule) == STEPS * 4 and len(set(schedule)) == len(schedule)
    assert all(carry(*left) == 0 and carry(*right) == 1 and sum(right) - sum(left) == 10
               for left, right in test)
    assert not ({digit_key(*pair) for pair in schedule} & held)
    return schedule, test, sorted(held)


def training_rows(tokenizer, pair, arm):
    a, b = pair
    total = str(a + b)
    fake = str((a + b) - 10 if carry(a, b) else (a + b) + 10)
    yield encode(tokenizer, ("direct", f"Add {a} and {b}. Reply with just their sum.", total, fake))
    if arm == "action":
        question = f"Add {a} and {b}. Is there a carry out of the ones place? Reply with 1 for a carry or 0."
        yield encode(tokenizer, ("action", question, str(carry(a, b)), str(1 - carry(a, b))))
    else:
        question = f"What is the total for {a} plus {b}? Compute it and give only the number."
        yield encode(tokenizer, ("rephrased-direct", question, total, fake))


@torch.inference_mode()
def evaluate(model, tokenizer, pairs):
    model.eval()
    summary, outputs = {}, {}
    for name in ("direct", "story", "action"):
        rows = []
        for group, pair in enumerate(pairs):
            for a, b in pair:
                if name == "direct":
                    question = f"What do you get from {b} + {a}? Give the result alone."
                elif name == "story":
                    question = f"A box contains {a} tiles. Another box contains {b} tiles. How many tiles altogether? Reply with the number."
                else:
                    question = f"For {b} plus {a}, write the number of tens carried from the units column. Use 0 or 1."
                if name == "action":
                    target, foil = carry(a, b), 1 - carry(a, b)
                else:
                    target = a + b
                    foil = sum(pair[0]) if carry(a, b) else sum(pair[1])
                encoded = encode(tokenizer, (name, question, str(target), str(foil)))
                rows.append(dict(encoded, group=group, carry=carry(a, b), operands=[a, b]))
        generated = generate(model, tokenizer, rows, cap=10, collect_choice=True)
        full, ranked, exact, eos = [], [], [], []
        for row in generated:
            row["exact"] = row["text"].strip().rstrip(".!?") == row["expected"]
            exact.append(row["exact"])
            ranked.append(row["forced"]["gap"] > 0)
            eos.append(row["eos"])
        full = [left and right for left, right in zip(exact[::2], exact[1::2], strict=True)]
        summary[name] = dict(items=len(exact), exact=sum(exact), exact_pairs=sum(full), eos=sum(eos),
                             first_rank=sum(ranked), pairs=len(pairs))
        outputs[name] = generated
    return dict(summary=summary, outputs=outputs)


def run_training(model, tokenizer, schedule, arm, directory):
    replay = corpus_streams(CORPUS, "train")
    replay_rng = random.Random(812)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    with (directory / "updates.jsonl").open("x", buffering=1) as journal:
        for index in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = RATE * min((index + 1) / WARMUP, 1)
            batch = [r for pair in schedule[index * 4:(index + 1) * 4]
                     for r in training_rows(tokenizer, pair, arm)]
            inputs, indices, targets, weights, _ = examples_to_batch(batch)
            logits = model.supervised_logits(inputs, indices)
            token_losses = F.cross_entropy(logits, targets, reduction="none")
            # Give each example equal influence even when a native label is split by BPE.
            counts = [len(row["answer"]) + 1 for row in batch]
            task = torch.stack([(loss * w).sum() / w.sum() for loss, w in
                                zip(token_losses.split(counts), weights.split(counts), strict=True)]).mean()
            data, offsets = windows(replay, replay_rng, 48)
            original = lm_loss(model, data)
            loss = task + 0.25 * original
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            journal.write(json.dumps(dict(step=index + 1, task_ce=float(task.detach()),
                                          replay_ce=float(original.detach()), lr=optimizer.param_groups[0]["lr"],
                                          norm=float(norm), input_tokens=sum(len(r["prompt"]) for r in batch),
                                          answer_tokens=int((targets != 0).sum()), replay_offsets=offsets)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("base", "matched", "action"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    verify_sha256(TOKENIZER, TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    schedule, pairs, held = split()
    model, identity = start_model("base")
    args.out.mkdir(parents=True, exist_ok=True)
    digest = identity
    if args.arm != "base":
        model.train()
        run_training(model, tokenizer, schedule, args.arm, args.out)
        digest = record_model(model, identity, args.out, STEPS)
    result = evaluate(model, tokenizer, pairs)
    result.update(arm=args.arm, identity=digest, base_sha256=identity, held_ones_pairs=held,
                  schedule=schedule, tokenizer_sha256=TOKENIZER_SHA256,
                  retention=retention(model, corpus_streams(CORPUS, "validation")))
    save_json(args.out / "report.json", result)
    print(args.arm, result["summary"], flush=True)


if __name__ == "__main__":
    main()
