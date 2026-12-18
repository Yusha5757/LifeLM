"""Matched original-domain replay test on paired ML explanations."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, TOKENIZER_SHA256, verify_sha256
from lifelm_v02_week_3.inference.prompting import format_prompt

from .explanations_data import CONFIRM, DEV, evaluation_rows, training_rows
from . import metrics_data
from .pilot import BASE, RESULTS, ROOT, TOKENIZER, examples_to_batch, generate, load, save_json, verify_forward


DOMAINS = ("english", "ml", "math")
CORPUS = ROOT / "lifelm_v02_week_3/data/tokenized_v02"


def corpus_streams(path, split):
    return {domain: np.memmap(path / domain / (split + ".bin"), dtype="<u2", mode="r")
            for domain in DOMAINS}


def windows(streams, rng, length, per_domain=1):
    rows, starts = [], {}
    for domain, stream in streams.items():
        starts[domain] = [rng.randrange(len(stream) - length) for _ in range(per_domain)]
        for index in starts[domain]:
            rows.append(np.asarray(stream[index:index + length + 1], dtype=np.int64))
    return torch.from_numpy(np.stack(rows)), starts


def lm_loss(model, ids):
    logits = model(ids[:, :-1], use_precomputed_rope=True)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))


@torch.inference_mode()
def retention(model, streams):
    all_ids, starts = windows(streams, random.Random(29071), 96, 12)
    out = {}
    for i, domain in enumerate(streams):
        rows = all_ids[i * 12:(i + 1) * 12]
        parts = [float(lm_loss(model, part)) for part in rows.split(4)]
        out[domain] = dict(nll=sum(parts) / len(parts), targets=rows.size(0) * (rows.size(1) - 1),
                           offsets=starts[domain])
    return out


def encode_text(tokenizer, row):
    family, question, expected = row
    prefix = format_prompt(question, "qa")
    ids = tokenizer.encode(prefix).ids
    full = tokenizer.encode(prefix + " " + expected).ids
    assert full[:len(ids)] == ids and len(full) > len(ids)
    assert 0 not in full
    return dict(family=family, question=question, prompt=ids, expected=expected, answer=full[len(ids):])


def sibling_margin(logits, batch):
    margins = []
    cursor = 0
    for index, row in enumerate(batch):
        correct, rival = row["answer"], batch[index ^ 1]["answer"]
        for j, (positive, negative) in enumerate(zip(correct, rival)):
            if positive != negative:
                margins.append(logits[cursor + j, positive] - logits[cursor + j, negative])
                break
        cursor += len(correct) + 1
    assert len(margins) == len(batch)
    return F.softplus(0.5 - torch.stack(margins)).mean()


def evaluation(model, tokenizer, rows, path, validation=None):
    before = time.monotonic()
    model.eval()
    tasks = [dict(encode_text(tokenizer, (family, question, expected)), pair=pair, side=side)
             for pair, side, family, question, expected in rows]
    output = dict(outputs=generate(model, tokenizer, tasks, cap=48, collect_choice=False))
    if validation is not None:
        output["retention"] = retention(model, validation)
    output["seconds"] = time.monotonic() - before
    save_json(path, output)
    print(path.name, output.get("retention", ""), round(output["seconds"], 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("baseline", "ce", "replay"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--sha256", default=CHECKPOINT_SHA256)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--margin", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1:
        parser.error("steps and threads must be positive")
    if args.margin and not (args.arm == "replay" and args.metrics_only):
        parser.error("The paired margin is bounded to the metrics-only matched replay comparison")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(3105)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    verify_sha256(TOKENIZER, TOKENIZER_SHA256)
    train_source = training_rows()
    dev_source, confirm_source = DEV, CONFIRM
    if args.metrics_only:
        train_source = [(family, scenario + " " + question, answer)
                        for family, question, *alternatives in metrics_data.TRAIN
                        for scenario, answer in zip(alternatives[::2], alternatives[1::2])]
        dev_source = metrics_data.evaluate_cases(metrics_data.DEV_PAIRS)
        confirm_source = metrics_data.evaluate_cases(metrics_data.CONFIRM_PAIRS)
    all_train = [encode_text(tokenizer, row) for row in train_source]
    assert len({row["question"] for row in all_train}) == len(all_train)
    dev, confirm = evaluation_rows(dev_source), evaluation_rows(confirm_source)
    assert not ({row["question"] for row in all_train} & {row[3] for row in (*dev, *confirm)})
    model, identity = load(args.checkpoint, args.sha256)
    verify_forward(model, all_train[:4])
    model.requires_grad_(False)
    for module in (*model.blocks[-4:], model.final_norm, model.lm_head):
        module.requires_grad_(True)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    validation = corpus_streams(args.corpus, "validation")
    out = RESULTS / ("explanations-" + args.arm + ("-metrics" if args.metrics_only else "")
                     + ("-margin" if args.margin else ""))
    out.mkdir()
    count = sum(len(row["answer"]) for row in all_train)
    save_json(out / "config.json", dict(arm=args.arm, base_sha256=identity, model_config=model.config,
              tokenizer_sha256=TOKENIZER_SHA256, corpus_path=str(args.corpus), lr=6e-5, steps=args.steps,
              batch=4, replay_weight=0.3 if args.arm == "replay" else 0.0, steps_seed=57341,
              replay_seed=17043, threads=args.threads, train_examples=len(all_train), target_tokens=count,
              dev_examples=len(dev), confirmation_examples=len(confirm), metrics_only=args.metrics_only,
              sibling_margin_weight=0.4 if args.margin else 0.0,
              train_prompts_sha256=hashlib.sha256(json.dumps(all_train, sort_keys=True).encode()).hexdigest()))
    if args.arm == "baseline":
        evaluation(model, tokenizer, dev, out / "dev-0.json")
        evaluation(model, tokenizer, confirm, out / "confirm-0.json", validation)
        return

    optimizer = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.0, foreach=True)
    replay = corpus_streams(args.corpus, "train") if args.arm == "replay" else {}
    order = list(range(len(all_train) // 2))
    draw, draw_replay = random.Random(57341), random.Random(17043)
    step = 0
    with (out / "train.jsonl").open("x") as log:
        while step < args.steps:
            draw.shuffle(order)
            for i in range(0, len(order), 2):
                pairs = order[i:i + 2]
                batch = [all_train[2 * index + side] for index in pairs for side in (0, 1)]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                before = time.monotonic()
                inputs, select, targets, weights, _ = examples_to_batch(batch)
                logits = model.supervised_logits(inputs, select)
                losses = F.cross_entropy(logits, targets, reduction="none")
                loss = (losses * weights).sum() / weights.sum()
                pair_loss = sibling_margin(logits, batch) if args.margin else None
                objective = loss + 0.4 * pair_loss if pair_loss is not None else loss
                if not torch.isfinite(objective):
                    raise FloatingPointError("Nonfinite explanation loss")
                objective.backward()
                replay_ce, starts = None, {}
                if replay:
                    ids, starts = windows(replay, draw_replay, 48)
                    replay_loss = lm_loss(model, ids)
                    if not torch.isfinite(replay_loss):
                        raise FloatingPointError("Nonfinite replay loss")
                    (0.3 * replay_loss).backward()
                    replay_ce = float(replay_loss.detach())
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                log.write(json.dumps(dict(step=step, pairs=pairs, explanation_ce=float(loss.detach()),
                                          pair_loss=float(pair_loss.detach()) if pair_loss is not None else None,
                                          replay_ce=replay_ce, replay_offsets=starts,
                                          content_ce=float(losses[targets != 0].detach().mean()),
                                          eos_ce=float(losses[targets == 0].detach().mean()),
                                          grad_norm=float(norm), tokens=sum(len(row["prompt"]) + len(row["answer"]) for row in batch),
                                          seconds=time.monotonic() - before)) + "\n")
                log.flush()
                if step in {32, 64, args.steps}:
                    evaluation(model, tokenizer, dev, out / f"dev-{step}.json")
                if step == args.steps:
                    break
    evaluation(model, tokenizer, confirm, out / f"confirm-{step}.json", validation)
    adapted = {name: p.detach() for name, p in model.named_parameters() if p.requires_grad}
    torch.save(dict(updated=adapted, config=model.config, parent_sha256=args.sha256, step=step),
               out / "trainable.pt")


if __name__ == "__main__":
    main()
