"""Run a bounded native-weight LifeLM transfer pilot on CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lifelm_posttrain_v1.objectives import TrainingModel
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, TOKENIZER_SHA256, verify_sha256
from lifelm_v02_week_3.inference.prompting import format_prompt

from .notes_data import PROBES, RETENTION_TEXT, data


ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
BASE = Path.home() / ("Downloads/LIFE_LM TRAINING/KAGGLE_FINAL_Training_for_real_this_Time/"
                      "FINAL_KAGGLE_TRAINING_11hr/best_model.pt")
TOKENIZER = ROOT / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"


def load(checkpoint, expected_hash):
    sha = verify_sha256(checkpoint, expected_hash)
    artifact = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    model = TrainingModel(artifact["model_config"])
    model.load_state_dict(artifact["model"], strict=True)
    return model.eval(), sha


def encode(tokenizer, row):
    family, question, expected, rival = row
    prefix = format_prompt(question, "qa")
    prompt = tokenizer.encode(prefix).ids
    combined = tokenizer.encode(prefix + " " + expected).ids
    alternative = tokenizer.encode(prefix + " " + rival).ids
    assert prompt == combined[:len(prompt)] == alternative[:len(prompt)], row
    answer, foil = combined[len(prompt):], alternative[len(prompt):]
    assert answer and foil and 0 not in prompt + answer + foil
    return dict(family=family, prompt=prompt, question=question, expected=expected, rival=rival,
                answer=answer, foil=foil)


def flatten(tokenizer, pairs):
    return [dict(encode(tokenizer, row), pair=i, side=j)
            for i, pair in enumerate(pairs) for j, row in enumerate(pair)]


def examples_to_batch(rows, with_prompt=False):
    ids = [row["prompt"] + row["answer"] for row in rows]
    width = max(map(len, ids))
    inputs = torch.zeros((len(ids), width), dtype=torch.long)
    select, targets, weights, prompt_select, prompt_targets = [], [], [], [], []
    for i, (tokens, row) in enumerate(zip(ids, rows)):
        inputs[i, :len(tokens)] = torch.tensor(tokens)
        start = len(row["prompt"]) - 1
        end = len(tokens)
        select.extend(range(i * width + start, i * width + end))
        targets.extend(tokens[start + 1:] + [0])
        weights.extend([1.0] * len(row["answer"]) + [0.5])
        if with_prompt:
            prompt_select.extend(range(i * width, i * width + start))
            prompt_targets.extend(tokens[1:start + 1])
    return inputs, *(torch.tensor(items, dtype=dtype) for items, dtype in (
        (select + prompt_select, torch.long), (targets, torch.long), (weights, torch.float32),
        (prompt_targets, torch.long)))


@torch.inference_mode()
def verify_forward(model, rows):
    inputs, select, targets, _, prompt_targets = examples_to_batch(rows, with_prompt=True)
    projected = model.supervised_logits(inputs, select)
    native = model(inputs, use_precomputed_rope=True).flatten(0, 1)[select]
    torch.testing.assert_close(projected, native, atol=4e-5, rtol=5e-5)
    for row in rows:
        ids = torch.tensor([row["prompt"]])
        logits = model(ids, last_token_only=True, use_precomputed_rope=True)
        cached, _ = model(ids, last_token_only=True, use_cache=True)
        torch.testing.assert_close(logits, cached, atol=5e-5, rtol=5e-5)
    assert (targets == 0).sum().item() == len(rows)
    assert not (prompt_targets == 0).any()
    for i, row in enumerate(rows):
        j = sum(len(other["answer"]) + 1 for other in rows[:i])
        single = model(torch.tensor([row["prompt"] + row["answer"]]),
                       use_precomputed_rope=True)[0, len(row["prompt"]) - 1:]
        torch.testing.assert_close(projected[j:j + len(single)], single, atol=7e-5, rtol=7e-5)
        assert targets[j:j + len(single)].tolist() == row["answer"] + [0]


@torch.inference_mode()
def generate(model, tokenizer, rows, cap, collect_choice):
    outputs = []
    for offset in range(0, len(rows), 12):
        items = rows[offset:offset + 12]
        sequences = [row["prompt"].copy() for row in items]
        stopped = [False] * len(items)
        choice = [None] * len(items)
        for step in range(cap):
            width = max(map(len, sequences))
            inputs = torch.zeros((len(items), width), dtype=torch.long)
            last = []
            for i, ids in enumerate(sequences):
                inputs[i, :len(ids)] = torch.tensor(ids)
                last.append(i * width + len(ids) - 1)
            logits = model.supervised_logits(inputs, torch.tensor(last))
            assert torch.isfinite(logits).all()
            if step == 0 and collect_choice:
                for i, row in enumerate(items):
                    answer, foil = row["answer"][0], row["foil"][0]
                    log_probs = logits[i].log_softmax(-1)
                    choice[i] = dict(gap=float(logits[i, answer] - logits[i, foil]),
                                     answer_logp=float(log_probs[answer]),
                                     eos_logp=float(log_probs[0]),
                                     answer_rank=int((logits[i] > logits[i, answer]).sum()) + 1)
            for i, token in enumerate(logits.argmax(-1).tolist()):
                if not stopped[i]:
                    if token == 0:
                        stopped[i] = True
                    else:
                        sequences[i].append(token)
            if all(stopped):
                break
        for row, ids, eos, forced in zip(items, sequences, stopped, choice):
            new_ids = ids[len(row["prompt"]):]
            outputs.append(dict(row, text=tokenizer.decode(new_ids), eos=eos,
                                new_ids=new_ids, forced=forced))
    return outputs


def metrics(generations):
    groups = defaultdict(list)
    for row in generations:
        row["exact"] = row["text"].strip().casefold().strip(".!?") == row["expected"].casefold()
        words = re.findall(r"\b\w+\b", row["text"].casefold())
        row["content"] = row["expected"].casefold() in words and row["rival"].casefold() not in words
        row["forced_correct"] = row["forced"]["gap"] > 0
        row["first_token"] = bool(row["new_ids"] and row["new_ids"][0] == row["answer"][0])
        groups[row["pair"]].append(row)
    summary = {}
    for group in ("all", *sorted({row["family"] for row in generations})):
        pairs = [pair for pair in groups.values() if group == "all" or pair[0]["family"] == group]
        assert all(len(pair) == 2 for pair in pairs)
        rows = [row for pair in pairs for row in pair]
        summary[group] = dict(pairs=len(pairs), items=len(rows), eos=sum(row["eos"] for row in rows),
                              avg_gold_logp=sum(row["forced"]["answer_logp"] for row in rows) / len(rows))
        for key in ("exact", "content", "first_token", "forced_correct"):
            summary[group][key + "_items"] = sum(row[key] for row in rows)
            summary[group][key + "_pairs"] = sum(all(row[key] for row in pair) for pair in pairs)
    return summary


@torch.inference_mode()
def retention(model, tokenizer):
    total = count = 0
    for line in RETENTION_TEXT:
        ids = torch.tensor([tokenizer.encode(line).ids])
        logits = model(ids[:, :-1], use_precomputed_rope=True)
        total += float(F.cross_entropy(logits[0], ids[0, 1:], reduction="sum"))
        count += ids.numel() - 1
    return dict(nll=total / count, tokens=count)


def save_json(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")


def evaluation(model, tokenizer, rows, destination, step, include_probes=False):
    before = time.monotonic()
    model.eval()
    outputs = generate(model, tokenizer, rows, cap=10, collect_choice=True)
    summary = metrics(outputs)
    result = dict(step=step, summary=summary, outputs=outputs)
    if include_probes:
        probes = [dict(family=kind, question=prompt, expected=answer,
                       prompt=tokenizer.encode(format_prompt(prompt, "qa")).ids)
                  for kind, prompt, answer in PROBES]
        result.update(retention=retention(model, tokenizer),
                      probes=generate(model, tokenizer, probes, cap=42, collect_choice=False))
    result["seconds"] = round(time.monotonic() - before, 3)
    save_json(destination, result)
    print(json.dumps(dict(result=destination.name, summary=summary["all"], seconds=result["seconds"])), flush=True)


def adaptation(model, tokenizer, train, dev, confirm, params, args, folder):
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=True)
    rng = random.Random(11913)
    group_size = 4 if args.arm == "crossed" else 2
    indices = list(range(len(train) // group_size))
    batch_size = 8 // group_size
    step, exposures, padded = 0, 0, 0
    with (folder / "train.jsonl").open("x") as log:
        while step < args.steps:
            rng.shuffle(indices)
            for offset in range(0, len(indices), batch_size):
                pair_ids = indices[offset:offset + batch_size]
                records = [train[group_size * i + side] for i in pair_ids for side in range(group_size)]
                model.train()
                before = time.monotonic()
                inputs, mask, targets, weights, prompt_targets = examples_to_batch(
                    records, with_prompt=args.arm == "joint")
                optimizer.zero_grad(set_to_none=True)
                logits = model.supervised_logits(inputs, mask)
                per_target = F.cross_entropy(logits[:len(targets)], targets, reduction="none")
                ce = (per_target * weights).sum() / weights.sum()
                prompt_ce = F.cross_entropy(logits[len(targets):], prompt_targets) if len(prompt_targets) else None
                loss = ce + 0.25 * prompt_ce if prompt_ce is not None else ce
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                tokens = sum(len(row["prompt"]) + len(row["answer"]) for row in records)
                exposures += tokens
                padded += inputs.numel()
                result = dict(step=step, answer_ce=float(ce.detach()),
                              content_ce=float(per_target[targets != 0].detach().mean()),
                              eos_ce=float(per_target[targets == 0].detach().mean()),
                              prompt_ce=float(prompt_ce.detach()) if prompt_ce is not None else None,
                              grad_norm=float(gradient), seconds=time.monotonic() - before,
                              input_tokens=tokens, prompt_targets=len(prompt_targets), pair_ids=pair_ids)
                log.write(json.dumps(result) + "\n")
                log.flush()
                if step in (32, 64, args.steps):
                    evaluation(model, tokenizer, dev, folder / f"dev-{step}.json", step)
                if step == args.steps:
                    break
    evaluation(model, tokenizer, confirm, folder / f"confirm-{step}.json", step, include_probes=True)
    sample = train[:32]
    evaluation(model, tokenizer, sample, folder / f"train-generation-{step}.json", step)
    adapted = {name: p.detach() for name, p in model.named_parameters() if p.requires_grad}
    torch.save(dict(updated=adapted, config=model.config, parent_sha256=args.sha256, step=step),
               folder / "trainable.pt")
    return dict(steps=step, exposures=exposures, padded_positions=padded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("baseline", "ce", "joint", "broad", "crossed"))
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--sha256", default=CHECKPOINT_SHA256)
    parser.add_argument("--label", default="")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1 or not re.fullmatch(r"[a-zA-Z0-9_-]*", args.label):
        parser.error("Invalid run configuration")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6814)
    folder = RESULTS / (args.arm + ("-" + args.label if args.label else ""))
    folder.mkdir()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    verify_sha256(TOKENIZER, TOKENIZER_SHA256)
    model, sha = load(args.checkpoint, args.sha256)
    extra_holdout = ()
    if args.arm == "crossed":
        from .crossed_notes import CASES
        extra_holdout = [word for _, _, _, left, right in CASES for word in (left, right)]
    train, dev, confirm = [flatten(tokenizer, split) for split in data(
        tokenizer, broad=args.arm in ("broad", "crossed"), crossed=args.arm == "crossed", extra_holdout=extra_holdout)]
    verify_forward(model, train[:5])
    model.requires_grad_(False)
    for module in (*model.blocks[-4:], model.final_norm, model.lm_head):
        module.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    stats = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha, tokenizer_sha256=TOKENIZER_SHA256,
                 arm=args.arm, steps=args.steps, lr=args.lr, seed=6814, thread_count=args.threads,
                 model_config=model.config, total_parameters=sum(p.numel() for p in model.parameters()),
                 trainable_parameters=sum(p.numel() for p in params) if args.arm != "baseline" else 0,
                 split_sizes={name: len(rows) for name, rows in (("train", train), ("dev", dev), ("confirm", confirm))},
                 torch=torch.__version__)
    save_json(folder / "config.json", stats)
    print(json.dumps(stats), flush=True)
    if args.arm == "baseline":
        evaluation(model, tokenizer, dev, folder / "dev-0.json", 0)
        evaluation(model, tokenizer, confirm, folder / "confirm-0.json", 0, include_probes=True)
        evaluation(model, tokenizer, train[:32], folder / "train-generation-0.json", 0)
    else:
        summary = adaptation(model, tokenizer, train, dev, confirm, params, args, folder)
        save_json(folder / "summary.json", summary)


if __name__ == "__main__":
    main()
