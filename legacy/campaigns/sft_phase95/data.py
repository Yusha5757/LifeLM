"""Pinned asset loading, native encoding, and deterministic update plans."""

from collections import Counter
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import random
import sys

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.load_model import verify_sha256

ROOT = Path(__file__).resolve().parents[2]
PREPARATION = ROOT / "artifacts_v02/phase95_step1_preparation_20261206_203831"
PILOT = ROOT / "artifacts_v02/phase95_step2_sft_data_v1_1"
PREPARATION_SHA256 = "dc2225a042e885bcef691ba7780d5355a26cc347fd5d21ba0f6247423ece2760"
PILOT_MANIFEST_SHA256 = "0bccb36c902d8c000cebe84bf669c2de10373cb7ebf250fa9da2c10e5275651b"
PILOT_ENCODER_SHA256 = "3b14dcae1976ff54014aa9ed5fb57f57945cc8f87d068484de1af2f9f168ef4f"
IGNORE_INDEX = -100
EOS = 0


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def preparation():
    path = PREPARATION / "manifest.json"
    verify_sha256(path, PREPARATION_SHA256)
    manifest = json.loads(path.read_text())
    for name, digest in manifest["artifact_sha256"].items():
        verify_sha256(PREPARATION / name, digest)
    return manifest


def load_tokenizer(base):
    info = base["tokenizer"]
    path = ROOT / info["path"]
    verify_sha256(path, info["sha256"])
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.token_to_id(info["eos_token"]) != EOS or tokenizer.get_vocab_size() != info["vocab"]:
        raise ValueError("Tokenizer vocabulary or EOS does not match the frozen identity")
    return tokenizer


def native_encoder():
    """Load the approved recipe from its original directory without running its CLI."""
    verify_sha256(PILOT / "sft_data.py", PILOT_ENCODER_SHA256)
    sys.path.insert(0, str(PILOT))
    try:
        module = import_module("sft_data")
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve() != PILOT / "sft_data.py":
        raise RuntimeError("Unexpected module resolved for the v1.1 encoder")
    return module.encode_example


@dataclass(frozen=True)
class Example:
    id: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    shard: int | None = None

    @property
    def targets(self):
        return sum(target != IGNORE_INDEX for target in self.labels)


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor
    labels: torch.Tensor
    examples: int
    input_positions: int
    padded_positions: int
    targets: int


def collate(examples, pad_id=EOS):
    """Right padding never supplies a supervised target, even with EOS input padding."""
    width = max(len(example.input_ids) for example in examples)
    inputs = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full_like(inputs, IGNORE_INDEX)
    input_positions = 0
    for row, example in enumerate(examples):
        size = len(example.input_ids)
        inputs[row, :size] = torch.tensor(example.input_ids, dtype=torch.long)
        labels[row, :size] = torch.tensor(example.labels, dtype=torch.long)
        input_positions += size
    return Batch(inputs, labels, len(examples), input_positions,
                 inputs.numel() - input_positions, sum(example.targets for example in examples))


def load_dataset(directory, expected_manifest, frozen, tokenizer):
    """Verify an approved receipt before accepting any rows. The format has no pilot-size cap."""
    directory = Path(directory).resolve()
    if expected_manifest is None:
        if directory != PILOT:
            raise ValueError("A custom dataset requires an approved manifest SHA-256")
        expected_manifest = PILOT_MANIFEST_SHA256
    elif directory == PILOT and expected_manifest != PILOT_MANIFEST_SHA256:
        raise ValueError("The approved v1.1 release has a fixed manifest SHA-256")
    receipt = directory / "dataset_manifest.json"
    verify_sha256(receipt, expected_manifest)
    manifest = json.loads(receipt.read_text())
    base = frozen["base"]
    registry_digest = frozen["artifact_sha256"]["family_registry.json"]
    if (manifest["tokenizer_sha256"] != base["tokenizer"]["sha256"]
            or manifest["frozen_registry_sha256"] != registry_digest
            or manifest["max_context_tokens"] != base["config"]["context_length"]
            or manifest["ignore_index"] != IGNORE_INDEX or manifest["eos_id"] != EOS):
        raise ValueError("Dataset recipe differs from the frozen token or split policy")

    registry = json.loads((PREPARATION / "family_registry.json").read_text())
    held_out = {r["id"] for r in registry["reserved_family_keys"] if r["split"] == "sft_validation"}
    excluded = {r["id"] for key in ("existing_development_groups", "reserved_family_keys",
                                   "other_exclusions") for r in registry[key]}
    seen_ids = set()
    encode = native_encoder()
    splits = {}
    for split in ("train", "sft_validation"):
        training = split == "train"
        filename = f"{split}.jsonl"
        path = directory / filename
        verify_sha256(path, manifest["sha256"][filename])
        records = read_jsonl(path)
        if not records or len(records) != manifest[split]["rows"]:
            raise ValueError(f"Invalid row count for {split}")
        families = {r["family_id"] for r in records}
        if (training and families & excluded) or (not training and families != held_out):
            raise ValueError(f"Incorrect family membership for {split}")
        examples = []
        for row in records:
            name = row["id"]
            if (name in seen_ids or row["split"] != split
                    or row["dataset_version"] != manifest["dataset_version"]):
                raise ValueError(f"Incorrect split, version or duplicate ID for {name}")
            seen_ids.add(name)
            try:
                encoded = encode(row, tokenizer)
            except ValueError as error:
                raise ValueError(f"Cannot encode {name}: {error}") from error
            if any(encoded[key] != row["tokenization"][key] for key in
                   ("prompt_tokens", "answer_tokens", "supervised_tokens", "sequence_tokens_with_eos")):
                raise ValueError(f"Incorrect token count for {name}")
            shard = row.get("shard") if training else None
            if shard is not None and (type(shard) is not int or shard < 1):
                raise ValueError(f"Invalid shard for {name}")
            examples.append(Example(name, tuple(encoded["input_ids"]), tuple(encoded["labels"]), shard))
        splits[split] = examples
    identity = {
        "version": manifest["dataset_version"],
        "manifest_sha256": expected_manifest,
        "train_sha256": manifest["sha256"]["train.jsonl"],
        "validation_sha256": manifest["sha256"]["sft_validation.jsonl"],
        "tokenizer_sha256": base["tokenizer"]["sha256"],
        "encoder_sha256": PILOT_ENCODER_SHA256,
        "registry_sha256": registry_digest,
    }
    return splits["train"], splits["sft_validation"], identity


@dataclass(frozen=True)
class Update:
    epoch: int
    batches: tuple[tuple[int, ...], ...]
    milestone: str | None


def update_plan(examples, epochs, microbatch_size, gradient_accumulation, seed, shard_count=None):
    """Shuffle each shard, then length-sort inside each optimizer update."""
    if (not examples or min(epochs, microbatch_size, gradient_accumulation) < 1
            or epochs > 2 or (shard_count is not None and shard_count < 1)):
        raise ValueError("Use one or two epochs and positive batch and shard settings")
    by_shard = {}
    for index, example in enumerate(examples):
        by_shard.setdefault(example.shard, []).append(index)
    if None in by_shard and (len(by_shard) > 1 or shard_count is not None):
        raise ValueError("Shard selection requires consistent shard assignments")
    chosen = list(by_shard) if None in by_shard else sorted(by_shard)
    if shard_count is not None:
        if shard_count > len(chosen):
            raise ValueError("Requested more shards than the dataset supplies")
        chosen = chosen[:shard_count]

    plan = []
    update_size = microbatch_size * gradient_accumulation
    for epoch in range(1, epochs + 1):
        rng = random.Random(seed + epoch - 1)
        order = []
        for shard in chosen:
            shuffled = by_shard[shard].copy()
            rng.shuffle(shuffled)
            order.extend(shuffled)
        # Capture the first half-epoch at its exact example boundary.
        midpoint = len(order) // 2 if epoch == 1 else 0
        segments = ((order[:midpoint], "epoch-01-half"), (order[midpoint:], f"epoch-{epoch:02d}"))
        for segment, milestone in segments:
            for start in range(0, len(segment), update_size):
                chunk = sorted(segment[start:start + update_size],
                               key=lambda index: len(examples[index].input_ids))
                microbatches = tuple(tuple(chunk[i:i + microbatch_size])
                                     for i in range(0, len(chunk), microbatch_size))
                last = start + update_size >= len(segment)
                plan.append(Update(epoch, microbatches, milestone if last else None))
    return plan


def measure_plan(examples, plan):
    """Count examples, actual input/target tokens, and the right padding the plan adds."""
    totals = Counter(examples=0, input_positions=0, padded_positions=0, supervised_targets=0, eos_targets=0)
    milestones = {}
    for number, update in enumerate(plan, 1):
        for indices in update.batches:
            lengths = [len(examples[i].input_ids) for i in indices]
            totals["examples"] += len(indices)
            totals["input_positions"] += sum(lengths)
            totals["padded_positions"] += len(indices) * max(lengths) - sum(lengths)
            totals["supervised_targets"] += sum(examples[i].targets for i in indices)
            totals["eos_targets"] += len(indices)
        if update.milestone:
            milestones[update.milestone] = {"attempt": number, **dict(totals)}
    return {"planned_attempts": len(plan), "totals": dict(totals), "milestones": milestones}
