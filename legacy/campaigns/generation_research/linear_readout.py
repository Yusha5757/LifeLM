"""Test whether frozen answer-boundary features carry query-matched source order."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from research.lifelm_generation_final.binding_pilot import PARENTS, prepare, start_model
from research.lifelm_generation_phase_a.pilot import TOKENIZER, save_json


LAYERS = (3, 7, 11, 15)


@torch.inference_mode()
def features(model, rows):
    table = model.rope_cos, model.rope_sin
    indexed = defaultdict(dict)
    for start in range(0, len(rows), 16):
        chunk = rows[start:start + 16]
        lengths = [len(row["prompt"]) for row in chunk]
        positions = torch.tensor(lengths) - 1
        inputs = torch.zeros((len(chunk), max(lengths)), dtype=torch.long)
        for i, row in enumerate(chunk):
            inputs[i, :lengths[i]] = torch.tensor(row["prompt"])
        h = model.token_embedding(inputs)
        parts = []
        for layer, block in enumerate(model.blocks):
            h = block(h, rope_tables=table)
            if layer in LAYERS:
                parts.append(h[torch.arange(len(chunk)), positions])
        for i, row in enumerate(chunk):
            indexed[(row["group"], row["order"])][row["query"]] = torch.stack([part[i] for part in parts])
    pairs = sorted(indexed)
    labels = torch.tensor([1.0 if order == 0 else -1.0 for _, order in pairs])
    difference = torch.stack([indexed[pair][0] - indexed[pair][1] for pair in pairs])
    return pairs, difference.transpose(0, 1), labels


def outcome(scores, truth, groups):
    correct = (scores * truth > 0).tolist()
    hits = defaultdict(list)
    for (group, _), result in zip(groups, correct, strict=True):
        hits[group].append(result)
    return dict(correct=sum(correct), count=len(correct), full_groups=sum(all(ok) for ok in hits.values()),
                groups=len(hits))


def fit(train, alternatives):
    _, x, y = train
    # Scenario pairing removes the need for a free intercept. The fixed ridge
    # controls variance in the underdetermined feature space.
    gram = x @ x.transpose(-2, -1)
    diagonal = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(gram.shape[-1])
    system = gram + (diagonal * 0.10)[:, None, None] * eye
    scores = {}
    for control in ("true", "shuffled"):
        target = y.clone()
        if control == "shuffled":
            rng = random.Random(2019)
            signs = torch.tensor([rng.choice((-1, 1)) for _ in range(len(y) // 2)]).repeat_interleave(2)
            target *= signs
        dual = torch.linalg.solve(system, target.expand(len(LAYERS), -1).unsqueeze(-1))
        w = (x.transpose(-2, -1) @ dual).squeeze(-1)
        scores[control] = {
            name: {str(layer + 1): outcome(test_x[index] @ w[index], test_y, groups)
                   for index, layer in enumerate(LAYERS)}
            for name, (groups, test_x, test_y) in alternatives.items()
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=PARENTS, default="blend")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    model, digest = start_model(args.parent)
    train_groups = set(random.Random(91377).sample(range(320), 64))
    splits = {}
    for name in ("train", "dev", "confirm"):
        rows = [row for row in prepare(tokenizer, name) if row["query"] < 2
                and (name != "train" or row["group"] in train_groups)]
        splits[name] = features(model, rows)
    scores = fit(splits["train"], splits)
    save_json(args.out, dict(checkpoint=digest, train_groups=sorted(train_groups), layers=LAYERS, results=scores))
    print(scores, flush=True)


if __name__ == "__main__":
    main()
