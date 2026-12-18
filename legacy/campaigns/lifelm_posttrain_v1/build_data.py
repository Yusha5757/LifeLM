"""Build the private, versioned experiment release using local inputs only."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import struct

from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, file_sha256, verify_sha256
from .data import DOMAINS, dump_json, encode_instruction, load_manifest, load_tokenizer, read_rows, verified_path
from .synthetic import generate

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts_v02"
LEGACY = ARTIFACTS / "phase95_short_context_25k_v1_1_20261209"
LEGACY_SHA = "603a24af9685d1877e3b57da4d692723e8ebe43f2985abd9ecf48bdf412a2253"
FREEZE = ARTIFACTS / "phase95_step1_preparation_20261206_203831"
FREEZE_SHA = "dc2225a042e885bcef691ba7780d5355a26cc347fd5d21ba0f6247423ece2760"
WEEK_DATA = ROOT / "lifelm_v02_week_3/data"
TOKENIZER = WEEK_DATA / "bpe_16k/tokenizer.json"
REPLAY_TARGETS = 96
REPLAY_COUNTS = {"train": 4096, "monitor": 24}


def quantiles(values):
    ordered = sorted(values)
    return {str(p): ordered[round(p * (len(ordered) - 1))] for p in (0, .1, .5, .9, .95, 1)}


def profile(rows, tokenizer):
    by_category = Counter()
    by_domain_tokens = Counter()
    answer_lengths, prompt_lengths = [], []
    answer_variants = Counter()
    templates = Counter()
    for row in rows:
        sample = encode_instruction(row, tokenizer)
        by_category[row["category"]] += 1
        by_domain_tokens[row["category"]] += len(sample.targets)
        answer_lengths.append(sample.answer_length)
        prompt_lengths.append(len(sample.inputs) - sample.answer_length)
        answer_variants[row["answer"]] += 1
        templates[row["family_id"]] += 1
        if "tokenization" in row and row["tokenization"]["supervised_tokens"] != len(sample.targets):
            raise ValueError(f"Recorded length mismatch for {row['id']}")
    return {
        "rows": len(rows), "families": len(templates), "max_rows_per_family": max(templates.values()),
        "categories": dict(by_category), "targets_by_category": dict(by_domain_tokens),
        "difficulty": dict(Counter(row.get("difficulty", "unspecified") for row in rows)),
        "answerability": dict(Counter(row["answerability"] for row in rows if "answerability" in row)),
        "prompt_tokens": sum(prompt_lengths), "answer_tokens_excluding_eos": sum(answer_lengths),
        "input_tokens": sum(prompt_lengths) + sum(answer_lengths), "eos_tokens": len(rows),
        "next_token_targets": sum(answer_lengths) + len(rows),
        "eos_fraction": len(rows) / (sum(answer_lengths) + len(rows)),
        "prompt_to_answer_token_ratio": sum(prompt_lengths) / sum(answer_lengths),
        "answer_length_quantiles": quantiles(answer_lengths), "prompt_length_quantiles": quantiles(prompt_lengths),
        "answers_at_most_4_tokens": sum(length <= 4 for length in answer_lengths),
        "max_sequence_including_eos": max(p + a + 1 for p, a in zip(prompt_lengths, answer_lengths)),
        "unique_answers": len(answer_variants), "max_answer_multiplicity": max(answer_variants.values()),
    }


def write_rows(out, name, rows, tokenizer):
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Repeated ID in {name}")
    path = out / name
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(dump_json(row) + "\n")
    return {**profile(rows, tokenizer), "sha256": file_sha256(path)}


def prompt_key(row):
    return (row["question"], dump_json(row.get("history", [])),
            tuple(sorted(item["text"] for item in row.get("evidence", []))))


def shingles(question):
    words = re.findall(r"[a-z]+|\d+", question.lower())
    words = ["#" if word.isdigit() else word for word in words]
    return {tuple(words[i:i+3]) for i in range(len(words) - 2)}


def overlap_check(new, protected):
    signatures = [(row["id"], shingles(row["question"])) for row in protected]
    exact = {prompt_key(row) for row in protected if "history" not in row and "evidence" not in row}
    checked = []
    for row in new:
        value = shingles(row["question"])
        if prompt_key(row) in exact:
            raise ValueError(f"Exact protected prompt match for {row['id']}")
        for other_id, other in signatures:
            if len(value) < 3 or len(other) < 3:
                continue
            score = len(value & other) / len(value | other)
            if score >= .65:
                checked.append((row["id"], other_id, score))
    if checked:
        raise ValueError(f"Review cross-split near-duplicates: {checked[:12]}")
    return {"threshold": .65, "new_rows": len(new), "protected_rows": len(protected),
            "token_trigram_jaccard_candidates": len(checked)}


def write_replay(out):
    corpus = WEEK_DATA / "tokenized_v02"
    output, sources = {}, {}
    width = REPLAY_TARGETS + 1
    packed = struct.Struct(f"<{width}H")
    seen = set()
    for index, domain in enumerate(DOMAINS):
        source = corpus / domain / "train.bin"
        stats_path = corpus / domain / "train_stats.json"
        stats = json.loads(stats_path.read_text())
        if stats != {**stats, "category": domain, "split": "train", "dtype": "uint16_little_endian",
                     "end_token_id": 0} or source.stat().st_size != stats["tokens"] * 2:
            raise ValueError(f"Train stream metadata mismatch: {domain}")
        rng = random.Random(7405 + index)
        slots = stats["tokens"] // width
        disjoint = set()
        sources[domain] = {"raw_sha256": file_sha256(source), "source_tokens": stats["tokens"],
                           "path": str(source.relative_to(ROOT)), "rows": {}}
        with source.open("rb") as stream:
            for split, count in REPLAY_COUNTS.items():
                path = out / f"replay_{split}_{domain}.bin"
                receipts = []
                with path.open("xb") as destination:
                    while len(receipts) < count:
                        slot = rng.randrange(slots)
                        if slot in disjoint:
                            continue
                        disjoint.add(slot)
                        offset = slot * width
                        stream.seek(offset * 2)
                        raw = stream.read(width * 2)
                        tokens = packed.unpack(raw)
                        if not min(tokens) or max(tokens) >= 16384:
                            continue
                        digest = hashlib.sha256(raw).hexdigest()
                        if digest in seen:
                            continue
                        seen.add(digest)
                        destination.write(raw)
                        receipts.append({"offset_tokens": offset, "sha256": digest})
                sources[domain]["rows"][split] = receipts
                output[path.name] = {"sha256": file_sha256(path), "windows": count,
                                     "targets_per_window": REPLAY_TARGETS, "targets": count * REPLAY_TARGETS}
    return output, sources


def build(out):
    tokenizer = load_tokenizer(TOKENIZER)
    legacy_manifest = load_manifest(LEGACY / "dataset_manifest.json", LEGACY_SHA)
    verify_sha256(FREEZE / "manifest.json", FREEZE_SHA)
    freeze_manifest = json.loads((FREEZE / "manifest.json").read_text())
    registry = FREEZE / "family_registry.json"
    verify_sha256(registry, freeze_manifest["artifact_sha256"][registry.name])
    registry_data = json.loads(registry.read_text())
    development = ROOT / registry_data["source"]
    verify_sha256(development, registry_data["source_sha256"])
    frozen_questions = read_rows(development)
    names = [f"train_{i:02d}.jsonl" for i in range(1, 5)]
    old = [read_rows(verified_path(LEGACY, name, legacy_manifest)) for name in names]
    validation = read_rows(verified_path(LEGACY, "sft_validation.jsonl", legacy_manifest))
    train, monitor = list(generate("train")), list(generate("monitor"))
    if len({prompt_key(row) for row in train + monitor}) != len(train) + len(monitor):
        raise ValueError("Repeated synthetic prompt and evidence")
    development_families = {row["id"] for row in registry_data["existing_development_groups"]}
    reserved = {row["id"] for row in registry_data["reserved_family_keys"]} | development_families
    train_families = {row["family_id"] for row in train}
    monitor_families = {row["family_id"] for row in monitor}
    if train_families & monitor_families or (train_families | monitor_families) & reserved:
        raise ValueError("Protected or overlapping family")
    schemas = [{**row, "evidence": []} if "evidence" not in row else row for row in train + monitor]
    screens = {"frozen_development_and_sft_validation": overlap_check(schemas, frozen_questions + validation),
               "new_train_vs_monitor": overlap_check(train, monitor)}
    first_4k = old[0] + old[1]
    picked = random.Random(20061210).sample(first_4k, 4000 - len(train))
    full_old = [row for shard in old for row in shard]
    if {prompt_key(row) for row in train + monitor} & {prompt_key(row) for row in full_old}:
        raise ValueError("Synthetic prompt exactly matches the legacy training release")
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in (("legacy4k.jsonl", first_4k), ("mixed4k.jsonl", picked + train),
                       ("legacy25k.jsonl", full_old), ("mixed26600.jsonl", full_old + train),
                       ("synthetic1600.jsonl", train), ("monitor.jsonl", monitor)):
        files[name] = write_rows(out, name, rows, tokenizer)
    legacy_audit = {name: profile([row for shard in old[:i] for row in shard], tokenizer)
                    for i, name in enumerate(("512", "4000", "12000", "25000"), 1)}
    legacy_audit["independent_sft_validation"] = profile(validation, tokenizer)
    replay, sources = write_replay(out)
    receipt = out / "replay_provenance.json"
    receipt.write_text(dump_json(sources) + "\n", encoding="utf-8")
    files.update(replay)
    files[receipt.name] = {"sha256": file_sha256(receipt)}
    manifest = {"schema": 1, "version": "lifelm-posttrain-data-v1", "tokenizer_sha256": TOKENIZER_SHA256,
                "legacy_manifest_sha256": LEGACY_SHA, "frozen_manifest_sha256": FREEZE_SHA,
                "registry_sha256": file_sha256(registry), "files": files, "overlap": screens,
                "legacy_cut_audit": legacy_audit, "replay_strategy": "uniform train-only aligned windows, domains equal",
                "sft_provenance": "original local templates plus unmodified corrected legacy rows",
                "license": {"new": "Original project material. No new third-party examples or paid services.",
                            "legacy": str(LEGACY.relative_to(ROOT)),
                            "replay": "Inherits source rights from original pretraining corpus. Private research only; a consolidated redistribution license is unverified."},
                "limitations": ["Family templates share wording and task structure within a split.",
                                "Lexical screening and manual operator review do not prove semantic non-overlap.",
                                "Monitor replay is disjoint from post-training replay at the token-window level; Base saw the source split."]}
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, file_sha256(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
