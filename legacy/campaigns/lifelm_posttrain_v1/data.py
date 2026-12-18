"""Manifest-verified data and deterministic, length-aware update construction."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import struct

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, verify_sha256
from lifelm_v02_week_3.train_sft import encode_example

DOMAINS = ("math", "ml", "english")
MAX_CONTEXT = 2048
DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


def dump_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(dump_json(value).encode()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_manifest(path, digest):
    verify_sha256(path, digest)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError("Dataset was built for another tokenizer")
    return manifest


def verified_path(directory, name, manifest):
    if Path(name).name != name:
        raise ValueError("Manifest record must refer to a sibling file")
    path = directory / name
    if path.resolve().parent != directory.resolve():
        raise ValueError("Manifest record escaped its directory")
    verify_sha256(path, manifest["files"][name]["sha256"])
    return path


def load_tokenizer(path):
    verify_sha256(path, TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != 16384 or tokenizer.token_to_id("<|endoftext|>") != 0:
        raise ValueError("Unexpected native tokenizer")
    return tokenizer


@dataclass(frozen=True)
class Example:
    inputs: tuple[int, ...]
    targets: tuple[int, ...]
    row: dict

    @property
    def answer_length(self):
        return len(self.targets) - 1


def encode_instruction(row, tokenizer):
    inputs, labels = encode_example(row, tokenizer, MAX_CONTEXT)
    targets = tuple(label for label in labels if label != -100)
    if not targets[:-1] or targets[-1] != 0 or 0 in targets[:-1]:
        raise ValueError("Invalid answer boundary")
    return Example(tuple(inputs), targets, row)


def load_instructions(directory, manifest, name, tokenizer, split):
    path = verified_path(directory, name, manifest)
    rows = read_rows(path)
    if not rows or len(rows) != manifest["files"][name]["rows"]:
        raise ValueError(f"Unexpected row count in {name}")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows) or any(row["split"] != split for row in rows):
        raise ValueError(f"Duplicate ID or unexpected split in {name}")
    return [encode_instruction(row, tokenizer) for row in rows]


def load_replay(directory, manifest, split):
    windows = {}
    for domain in DOMAINS:
        name = f"replay_{split}_{domain}.bin"
        raw = verified_path(directory, name, manifest).read_bytes()
        meta = manifest["files"][name]
        width = meta["targets_per_window"] + 1
        tokens = struct.unpack(f"<{len(raw) // 2}H", raw)
        if (not tokens or len(tokens) != width * meta["windows"]
                or min(tokens) < 0 or max(tokens) >= 16384 or not 2 <= width <= MAX_CONTEXT + 1):
            raise ValueError(f"Malformed packed replay file {name}")
        windows[domain] = [tokens[offset:offset + width] for offset in range(0, len(tokens), width)]
    return windows


def epoch_batches(examples, seed, epoch, microbatch, update_examples, bucket, micro_tokens=None):
    """Shuffle windows, sort locally by length, then shuffle equally sized updates."""
    rng = random.Random(seed + epoch)
    order = list(range(len(examples)))
    rng.shuffle(order)
    ordered = []
    for start in range(0, len(order), bucket):
        ordered.extend(sorted(order[start:start + bucket], key=lambda i: len(examples[i].inputs)))
    updates = [ordered[i:i + update_examples] for i in range(0, len(ordered), update_examples)]
    # Keep the smaller tail last so comparisons have aligned batch shapes.
    tail = updates.pop() if len(updates[-1]) != update_examples else None
    rng.shuffle(updates)
    if tail:
        updates.append(tail)
    return [microbatches([examples[i] for i in update], microbatch, micro_tokens) for update in updates]


def microbatches(examples, max_rows, max_tokens=None):
    batches = []
    batch = []
    width = 0
    for example in examples:
        size = len(example.inputs)
        if max_tokens is not None and size > max_tokens:
            raise ValueError("One example exceeds the per-microbatch token cap")
        padded = max(size, width) * (len(batch) + 1)
        if batch and (len(batch) == max_rows or (max_tokens is not None and padded > max_tokens)):
            batches.append(batch)
            batch, width = [], 0
        batch.append(example)
        width = max(width, size)
    if batch:
        batches.append(batch)
    return batches


def instruction_batch(examples, device, eos_weight, length_power):
    width = max(len(example.inputs) for example in examples)
    inputs = torch.zeros((len(examples), width), dtype=torch.long)
    positions, targets, weights = [], [], []
    for index, example in enumerate(examples):
        end = len(example.inputs)
        inputs[index, :end] = torch.tensor(example.inputs)
        positions.extend(range(index * width + end - len(example.targets), index * width + end))
        targets.extend(example.targets)
        factor = example.answer_length ** (-length_power)
        weights.extend([factor] * example.answer_length + [factor * eos_weight])
    return (inputs.to(device), torch.tensor(positions, device=device), torch.tensor(targets, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device))


def replay_batch(examples, device):
    tokens = torch.tensor(examples, device=device)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].reshape(-1)


def replay_samples(windows, seed, attempt, per_domain):
    rng = random.Random(seed + 71_027 * attempt)
    return [row for domain in DOMAINS for row in rng.sample(windows[domain], per_domain)]
