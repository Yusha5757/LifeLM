#!/usr/bin/env python3
"""DIAGNOSTIC COPY of FCL-02 train_sft.py with corrected global answer-CE logging.

No training is run by this diagnostic; this copy exists to exercise and test the
logging fix. Original header follows.

FCL-02 clean bounded SFT: authenticated Base -> answer-masked CE + balanced replay.

Fixes exercised here (see verify_fixes.py):
  * model is built once; no phase transition resets weights
  * causal targets are shifted by exactly one token
  * padding contributes exactly zero loss/gradient
  * genuine EOS targets remain supervised
  * intact user/assistant boundaries (answers are whole message turns)
  * gradient accumulation normalizes by global valid-target counts
  * replay coefficient 0.25 is applied explicitly (0.75 answer CE)
  * replay cycles through all three authentic domains
  * training data is deduplicated before tokenization
  * screening panel prompts are excluded from training
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, starting_weights, native_state

ROOT = Path("independent-research/FCL-02")
BASE = Path("independent-research/FCL-01/base.pt")
REPLAY_DIR = Path("lifelm_v02_week_3/data/tokenized_v02")
DOMAINS = ["math", "ml", "english"]
EOS = 0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Example:
    __slots__ = ("input_ids", "answer_start", "source")

    def __init__(self, input_ids, answer_start, source):
        self.input_ids = input_ids
        self.answer_start = answer_start
        self.source = source


def load_examples(tokenizer: Tokenizer) -> list:
    path = ROOT / "data" / "sft_authentic_v1.jsonl"
    out = []
    for line in open(path):
        r = json.loads(line)
        p = tokenizer.encode(r["prompt"]).ids
        a = tokenizer.encode(r["answer"]).ids
        ids = p + a + [EOS]
        if len(ids) > 256 or len(a) < 1:
            continue
        out.append(Example(ids, len(p), r["source"]))
    return out


class Replay:
    """Balanced authentic next-token replay from all three original domains."""

    def __init__(self, context_length: int, seed: int):
        self.context_length = context_length
        self.rng = random.Random(seed)
        self.buffers = {}
        for d in DOMAINS:
            path = REPLAY_DIR / d / "train.bin"
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            if arr.size < context_length + 1:
                raise ValueError(f"Replay buffer too small: {path}")
            self.buffers[d] = arr
        self.index = 0

    def next_domain(self) -> str:
        d = DOMAINS[self.index % len(DOMAINS)]
        self.index += 1
        return d

    def sample(self):
        d = self.next_domain()
        arr = self.buffers[d]
        start = self.rng.randrange(0, arr.size - self.context_length - 1)
        toks = np.asarray(arr[start:start + self.context_length], dtype=np.int64)
        return torch.from_numpy(toks).unsqueeze(0), d


def pad_batch(examples: list, device):
    max_len = max(len(e.input_ids) for e in examples)
    n = len(examples)
    input_ids = torch.zeros((n, max_len), dtype=torch.long, device=device)
    # target mask indexes positions 0..max_len-2, predicting input_ids[:, i+1]
    target_mask = torch.zeros((n, max_len - 1), dtype=torch.bool, device=device)
    for i, e in enumerate(examples):
        L = len(e.input_ids)
        input_ids[i, :L] = torch.tensor(e.input_ids, dtype=torch.long, device=device)
        # Logit at position j predicts input_ids[j+1]. The first answer token sits
        # at index answer_start, so supervision starts at j = answer_start - 1
        # and continues through the genuine EOS token (j = L-2).
        target_mask[i, e.answer_start - 1:L - 1] = True
    return input_ids, target_mask


def answer_loss_sum(model, examples, device):
    """Returns (sum CE over valid answer/EOS targets, count)."""
    input_ids, mask = pad_batch(examples, device)
    logits = model(input_ids)
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                         targets.reshape(-1), reduction="none")
    ce = ce.reshape(targets.shape)
    total = ce[mask].sum()
    return total, int(mask.sum().item())


def replay_loss_sum(model, replay, count, device):
    total = None
    n = 0
    domains = []
    for _ in range(count):
        ids, d = replay.sample()
        domains.append(d)
        ids = ids.to(device)
        logits = model(ids)
        ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                             ids[:, 1:].reshape(-1), reduction="sum")
        total = ce if total is None else total + ce
        n += ids.size(1) - 1
    return total, n, domains


def micro_batches(examples, size):
    for i in range(0, len(examples), size):
        yield examples[i:i + size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--effective-batch", type=int, default=8)
    ap.add_argument("--replay-fraction", type=float, default=0.25)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="independent-research/FCL-02/checkpoints/sft64.pt")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    examples = load_examples(tokenizer)
    # Dedup defensively by exact token sequence; keep first occurrence.
    dedup, seen = [], set()
    for e in examples:
        key = tuple(e.input_ids)
        if key not in seen:
            seen.add(key)
            dedup.append(e)
    examples = dedup
    print(f"examples={len(examples)} distinct_tokens={len(seen)}", flush=True)

    assert file_sha256(BASE) == CHECKPOINT_SHA256, "Base SHA-256 mismatch"
    state = starting_weights(BASE, CHECKPOINT_SHA256, allow_candidate=False)
    model = LifeLMGPT(MODEL_CONFIG)
    model.load_state_dict(state, strict=True)
    model.to(device)
    nparams = sum(p.numel() for p in model.parameters())
    assert nparams == 99_631_744, nparams
    print(f"model_params={nparams} base_sha256_verified={CHECKPOINT_SHA256}", flush=True)

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = AdamW([{"params": decay, "weight_decay": 0.1},
                 {"params": no_decay, "weight_decay": 0.0}],
                lr=args.lr, betas=(0.9, 0.95))
    warmup = min(8, max(1, args.updates // 8))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.updates - warmup)
        return float(0.1 + 0.9 * 0.5 * (1 + torch.cos(torch.pi * torch.tensor(min(1.0, progress)))))

    sched = LambdaLR(opt, lr_lambda)

    replay = Replay(args.context, args.seed)
    n_replay = max(1, round(args.effective_batch * args.replay_fraction))
    ans_weight, rep_weight = 1.0 - args.replay_fraction, args.replay_fraction

    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    pointer = 0

    log_path = ROOT / "logs" / "train_sft_metrics.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w")
    totals = {"updates": 0, "answer_targets": 0, "replay_targets": 0, "answer_loss": 0.0,
              "replay_loss": 0.0, "seconds": 0.0, "domains": {}}
    t_start = time.time()

    for update in range(1, args.updates + 1):
        t0 = time.time()
        if pointer + args.effective_batch > len(order):
            random.Random(args.seed + update).shuffle(order)
            pointer = 0
        idx = order[pointer:pointer + args.effective_batch]
        pointer += args.effective_batch
        batch = [examples[i] for i in idx]

        # Count valid targets over the whole update before any backward pass.
        n_ans = sum(len(e.input_ids) - e.answer_start for e in batch)
        n_rep = n_replay * (args.context - 1)

        model.train()
        opt.zero_grad(set_to_none=True)
        ans_sum = 0.0
        rep_sum = 0.0

        for micro in micro_batches(batch, args.microbatch):
            loss_sum, count = answer_loss_sum(model, micro, device)
            assert count == sum(len(e.input_ids) - e.answer_start for e in micro)
            (loss_sum * ans_weight / n_ans).backward()
            ans_sum += loss_sum.item()  # raw sum; normalised once by global n_ans

        rep_loss, count, domains = replay_loss_sum(model, replay, n_replay, device)
        (rep_loss * rep_weight / n_rep).backward()
        rep_sum = rep_loss.item()  # raw sum; normalised once by global n_rep
        for d in domains:
            totals["domains"][d] = totals["domains"].get(d, 0) + 1

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite grad at update {update}")
        opt.step()
        sched.step()

        dt = time.time() - t0
        totals["updates"] += 1
        totals["answer_targets"] += n_ans
        totals["replay_targets"] += n_rep
        totals["answer_loss"] += ans_sum
        totals["replay_loss"] += rep_sum
        totals["seconds"] += dt
        entry = {
            "update": update, "step_seconds": round(dt, 3), "lr": float(opt.param_groups[0]["lr"]),
            "answer_ce": round(ans_sum / n_ans, 6), "replay_ce": round(rep_sum / n_rep, 6),
            "combined": round(ans_weight * (ans_sum / n_ans) + rep_weight * (rep_sum / n_rep), 6),
            "valid_answer_targets": n_ans, "valid_replay_targets": n_rep,
            "replay_domains": domains, "grad_norm": round(float(grad_norm), 4),
        }
        log_f.write(json.dumps(entry) + "\n")
        log_f.flush()
        if update <= 3 or update % 8 == 0:
            print(json.dumps(entry), flush=True)

    elapsed = time.time() - t_start
    totals["seconds"] = elapsed
    # Save using the project's native state exporter (merged weights, FP32 checked).
    weights = native_state(model)
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in weights.values())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": weights,
        "model_config": MODEL_CONFIG,
        "base_sha256": CHECKPOINT_SHA256,
        "step": args.updates,
        "fcl02_config": {k: v for k, v in vars(args).items()},
    }
    torch.save(payload, out)
    summary = {
        "checkpoint": str(out),
        "checkpoint_sha256": file_sha256(out),
        "updates": args.updates,
        "valid_answer_targets_actual": totals["answer_targets"],
        "valid_replay_targets_actual": totals["replay_targets"],
        "replay_domain_draws": totals["domains"],
        "mean_answer_ce": totals["answer_loss"] / max(1, totals["answer_targets"]),
        "mean_replay_ce": totals["replay_loss"] / max(1, totals["replay_targets"]),
        "elapsed_seconds": round(elapsed, 2),
        "updates_per_second": round(args.updates / elapsed, 4),
        "config": vars(args),
    }
    (ROOT / "manifests" / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
