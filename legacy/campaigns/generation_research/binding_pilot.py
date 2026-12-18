"""Run full-weight matched evidence-routing experiments on native LifeLM CPU."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from lifelm_session2.blend import make_state, tensor_digest
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, TOKENIZER_SHA256, file_sha256, verify_sha256
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.transformer import apply_precomputed_rope
from research.lifelm_generation_phase_a.explanations import CORPUS, corpus_streams, lm_loss, retention, windows
from research.lifelm_generation_phase_a.pilot import ROOT, TOKENIZER, encode, examples_to_batch, generate, load, save_json
from research.lifelm_generation_final import binding_data


BASE = ROOT / "LIFE_LM TRAINING/KAGGLE_FINAL_Training_for_real_this_Time/FINAL_KAGGLE_TRAINING_11hr/best_model.pt"
S1 = ROOT / "LIFE_LM_SFT/AUTONOMOUS_SESSION_V2_1/lifelm_autonomous_v2_1/candidates"
S2 = ROOT / "LIFE_LM TRAINING/SESSION_2_FINAL_OUTPUT/lifelm_autonomous_session2/candidates"
RAMP_SHA = "a0689f50e8fe6d1ff55891f87d6cd939169d9224e0b807d1367990e79a19bd1d"
BLEND_SHA = "ddb5ba65e5836f34f370fbff77db30a1bdc2b1973865b7bebaaa04f220caa7f0"
PARENTS = {
    "base": (BASE, CHECKPOINT_SHA256),
    "blend": (BASE, CHECKPOINT_SHA256),
    "all-online": (S1 / "all-online-traces/native.pt",
                   "71aaa13472e8be646d516a7fd9bc9e6085f39061cf9997134f290a34b2eb36b8"),
    "signed": (S2 / "signed-and-quantity/native.pt",
               "901b488955ae03de5db4e659809567cae3716709a2fa9cc2197562f11287918c"),
    "8k-native": (S2 / "context-8k-lora/native.pt",
                  "92e345a1634ee128dd03a2fbb34670cecf78cb636fbb46cfb1f60c9ed100b3e8"),
}
STEPS = 160
SEED = 393
LR = 2e-5
BLOCK = 11


def prepare(tokenizer, split):
    rows = []
    for item in binding_data.groups(split):
        encoded = encode(tokenizer, ("explicit-value", item["prompt"], item["target"], item["rival"]))
        prompt = format_prompt(item["prompt"], "qa")
        tokenized = tokenizer.encode(prompt)
        assert tokenized.ids == encoded["prompt"] and len(tokenized.ids) < 112
        spans = []
        for value in (item["target"], item["rival"]):
            occurrences = list(re.finditer(r"\b" + re.escape(value) + r"\b", prompt))
            # unknown is an instruction and is omitted from attention supervision.
            if item["query"] == 2:
                break
            assert len(occurrences) == 1, (value, prompt)
            start, end = occurrences[0].span()
            positions = [index for index, (left, right) in enumerate(tokenized.offsets)
                         if left < end and right > start]
            assert positions and positions[-1] < len(encoded["prompt"]) - 1
            partially_decoded = tokenizer.decode([tokenized.ids[index] for index in positions])
            assert value in partially_decoded, (partially_decoded, value)
            spans.append(positions)
        rows.append(dict(item, **encoded, spans=spans))
    return rows


def start_model(parent):
    model, identity = load(*PARENTS[parent])
    if parent == "blend":
        state = make_state(BASE, S1 / "long4-frequency-ramp/native.pt", RAMP_SHA)
        identity = tensor_digest(state)
        if identity != BLEND_SHA:
            raise ValueError("Reconstructed blend does not match its audited tensor digest")
        model.load_state_dict(state, strict=True)
    return model, identity


@torch.inference_mode()
def evaluate(model, tokenizer, rows, oracle=False):
    model.eval()
    if oracle:
        oracle_rows = []
        for row in rows:
            if row["query"] != 2:
                prompt = f"{row['facts'][row['query']]} {row['request']} Give just the recorded value."
                encoded = encode(tokenizer, ("oracle", prompt, row["target"], row["rival"]))
                oracle_rows.append(dict(row, **encoded))
        rows = oracle_rows
    outputs = generate(model, tokenizer, rows, cap=10, collect_choice=True)
    groups = defaultdict(list)
    for output in outputs:
        output["exact"] = output["text"].strip().casefold().rstrip(".!?") == output["expected"]
        tokens = re.findall(r"\b\w+\b", output["text"].casefold())
        values = output["values"]
        if output["query"] == 2:
            output["content"] = ("unknown" in tokens or "not provided" in output["text"].casefold()) and not set(values).intersection(tokens)
        else:
            output["content"] = output["expected"] in tokens and output["rival"] not in tokens
        if output["query"] != 2:
            groups[output["group"]].append(output)
    positives = [entry for entry in outputs if entry["query"] != 2]
    missing = [entry for entry in outputs if entry["query"] == 2]
    complete = lambda group, key: all(item[key] for item in group)
    summary = dict(items=len(positives), groups=len(groups), missing=len(missing),
                   eos=sum(row["eos"] for row in outputs),
                   missing_exact=sum(row["exact"] for row in missing),
                   missing_content=sum(row["content"] for row in missing),
                   exact_items=sum(row["exact"] for row in positives),
                   content_items=sum(row["content"] for row in positives),
                   exact_groups=sum(complete(rows, "exact") for rows in groups.values()),
                   content_groups=sum(complete(rows, "content") for rows in groups.values()),
                   ranked_items=sum(row["forced"]["gap"] > 0 for row in positives))
    return dict(summary=summary, groups={str(group): [row["exact"] for row in rows] for group, rows in groups.items()},
                outputs=outputs)


def projected_site(model, rows, captured):
    """Relative attention on the gold versus rival value, at the answer boundary."""
    layer = model.blocks[BLOCK].attention
    heads = 2
    tables = model.rope_cos, model.rope_sin
    raw_q = captured["q"]
    batch, length, _ = raw_q.shape
    shape = (batch, length, layer.num_heads, layer.head_dim)
    q = apply_precomputed_rope(raw_q.view(shape).transpose(1, 2)[:, :heads], tables)
    k = apply_precomputed_rope(captured["k"].view(shape).transpose(1, 2)[:, :heads], tables)
    source_losses = []
    for index, row in enumerate(rows):
        if row["spans"]:
            query = q[index, :, len(row["prompt"]) - 1, :]
            score = (k[index] * query[:, None, :]).sum(-1) / layer.head_dim ** 0.5
            gold, other = [score[:, positions].logsumexp(-1) for positions in row["spans"]]
            # Normalize by count so that long BPE spans do not win on length alone.
            gap = gold - other - math.log(len(row["spans"][0]) / len(row["spans"][1]))
            source_losses.append(F.softplus(-gap).mean())
    return torch.stack(source_losses).mean()


def record_model(model, identity, folder, step):
    destination = folder / f"step-{step:03d}.pt"
    with destination.open("xb") as output:
        torch.save(dict(model=model.state_dict(), model_config=model.config,
                        base_sha256=CHECKPOINT_SHA256, parent=identity, step=step), output)
    return file_sha256(destination)


def train(model, tokenizer, data, arm, identity, folder):
    train_groups = [data["train"][i:i + 5] for i in range(0, len(data["train"]), 5)]
    rng = random.Random(SEED)
    assert len(train_groups) == 320
    rng.shuffle(train_groups)
    validation = corpus_streams(CORPUS, "validation")
    replay = corpus_streams(CORPUS, "train")
    replay_rng = random.Random(15712)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    captured = {}
    site = model.blocks[BLOCK].attention
    hooks = [module.register_forward_hook(lambda _mod, _args, out, key=key: captured.update({key: out}))
             for key, module in (("q", site.q_proj), ("k", site.k_proj))]
    began = time.monotonic()
    with (folder / "updates.jsonl").open("x", buffering=1) as journal:
        for step in range(1, STEPS + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = LR * min(step / 12, 1)
            selected = train_groups[2 * (step - 1):2 * step]
            rows = [item for group in selected for item in group]
            inputs, indices, targets, weights, _ = examples_to_batch(rows)
            logits = model.supervised_logits(inputs, indices)
            task_loss = (F.cross_entropy(logits, targets, reduction="none") * weights).sum() / weights.sum()
            route_loss = projected_site(model, rows, captured)
            replay_ids, replay_offsets = windows(replay, replay_rng, 64)
            original = lm_loss(model, replay_ids)
            loss = task_loss + 0.25 * original
            if arm == "routing":
                loss = loss + 0.5 * route_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            captured.clear()
            record = dict(step=step, loss=float(loss.detach()), answer_ce=float(task_loss.detach()),
                          route_ce=float(route_loss.detach()), replay_ce=float(original.detach()),
                          grad_norm=float(grad), lr=optimizer.param_groups[0]["lr"],
                          input_tokens=sum(len(row["prompt"]) + len(row["answer"]) for row in rows),
                          answer_tokens=sum(len(row["answer"]) for row in rows), eos_targets=len(rows),
                          replay_offsets=replay_offsets, elapsed_seconds=time.monotonic() - began)
            journal.write(json.dumps(record) + "\n")
            if step == 80:
                result = evaluate(model, tokenizer, data["dev"])
                result["retention"] = retention(model, validation)
                save_json(folder / "step-080-dev.json", result)
                print(arm, step, result["summary"], flush=True)
    for hook in hooks:
        hook.remove()
    identity = record_model(model, identity, folder, STEPS)
    return identity


def data_receipt(data):
    rows = [item for items in data.values() for item in items]
    assert len({row["question"] for row in rows}) == len(rows)
    value_pools = [set(value for row in items for value in row["values"]) for items in data.values()]
    assert len(set.union(*value_pools)) == sum(map(len, value_pools))
    return {
        split: dict(rows=len(items), distinct_groups=len({row["group"] for row in items}),
                    distinct_input_values=len({value for row in items for value in row["values"]}),
                    prompt_min_median_max=[sorted(len(row["prompt"]) for row in items)[i]
                                           for i in (0, len(items) // 2, -1)],
                    answer_tokens=sum(len(row["answer"]) for row in items),
                    prompt_tokens=sum(len(row["prompt"]) for row in items),
                    sha256=hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest())
        for split, items in data.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("prepare", "baseline", "control", "routing"))
    parser.add_argument("--parent", choices=PARENTS, default="blend")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    verify_sha256(TOKENIZER, TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    data = {split: prepare(tokenizer, split) for split in ("train", "dev", "confirm")}
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "data-receipt.json", data_receipt(data))
    if args.arm == "prepare":
        return
    model, parent = start_model(args.parent)
    print(args.arm, args.parent, parent, flush=True)
    identity = parent
    if args.arm != "baseline":
        identity = train(model, tokenizer, data, args.arm, parent, args.out)
    report = dict(arm=args.arm, parent=args.parent, identity=identity, parent_identity=parent,
                  tokenizer_sha256=TOKENIZER_SHA256, threads=args.threads, torch_version=torch.__version__,
                  retention=retention(model, corpus_streams(CORPUS, "validation")))
    for split in ("dev", "confirm"):
        result = evaluate(model, tokenizer, data[split])
        report[split] = result["summary"]
        save_json(args.out / f"{split}.json", result)
        print(split, result["summary"], flush=True)
    if args.arm == "baseline":
        result = evaluate(model, tokenizer, data["confirm"], oracle=True)
        report["oracle"] = result["summary"]
        save_json(args.out / "oracle.json", result)
    save_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
