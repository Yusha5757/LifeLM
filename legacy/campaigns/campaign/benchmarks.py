"""Offline, provisioned evaluation splits. Every protocol and omission is explicit."""
import json
from pathlib import Path

from .assets import sha
from .metrics import prefix_tokens
from .scoring import choice, likelihood, text_score

TASKS = {
    "lambada": ("continuation", "test", "LAMBADA OpenAI test"),
    "hellaswag": ("choice", "validation", "HellaSwag validation with gold labels"),
    "arc_easy": ("choice", "test", "ARC-Easy test"),
    "piqa": ("choice", "validation", "PIQA validation with gold labels"),
    "wikitext": ("text", "test", "WikiText-2 tokenized test, per-document protocol"),
    "blimp": ("choice", "train", "BLiMP 67 official paradigms"),
    "sciq": ("choice", "test", "SciQ test"),
    "winogrande": ("choice", "validation", "WinoGrande XL validation with gold labels"),
    "arc_challenge": ("choice", "test", "ARC-Challenge test"),
    "mmlu": ("choice", "test", "MMLU selected ML and math test subjects"),
    "boolq": ("choice", "validation", "BoolQ validation"),
    "gsm8k": ("generation", "test", "GSM8K main test"),
    "truthfulqa_mc": ("choice", "validation", "TruthfulQA MC1 validation"),
}


def provisioned(directory):
    folder = Path(directory)
    statuses = {}
    for name, (mode, split, protocol) in TASKS.items():
        path = folder / f"{name}.jsonl"
        metadata = folder / f"{name}.json"
        base = {"protocol": protocol, "split": split, "contamination": "unknown", "method": mode}
        if not path.is_file() or not metadata.is_file():
            reasons = {
                "arc_easy": "Publisher ZIP restricts redistribution. Verified original evaluation bytes are local only.",
                "arc_challenge": "Publisher ZIP restricts redistribution. Verified original evaluation bytes are local only.",
                "hellaswag": "MIT dataset card located. Publisher GitHub returned 404 and Hugging Face validation Parquet could not be fetched.",
                "mmlu": "Official Berkeley endpoint unavailable and documented GCS fallback denied access; provision a licensed offline test release.",
            }
            statuses[name] = base | {"status": "unavailable", "reason": reasons.get(name, "No authenticated redistributable offline split attached")}
            continue
        try:
            receipt = json.loads(metadata.read_text())
            if (receipt["sha256"] != sha(path) or receipt["split"] != split
                or not all(receipt[k] for k in ("source", "revision", "license"))):
                raise ValueError("Invalid split, source or checksum")
            items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if not items or len({row["id"] for row in items}) != len(items):
                raise ValueError("Empty benchmark or duplicate item IDs")
            statuses[name] = base | {"status": "available", "receipt": receipt, "items": items}
        except (OSError, ValueError, KeyError, TypeError) as error:
            statuses[name] = base | {"status": "unavailable", "reason": str(error)}
    return statuses


def evaluate(model, tokenizer, row, name):
    mode = TASKS[name][0]
    if mode == "choice":
        ranking = "characters" if name in {"arc_easy", "arc_challenge", "piqa", "hellaswag"} else "raw"
        return choice(model, tokenizer, row["prompt"], row["options"], row["answer"], ranking=ranking)
    if mode == "text":
        return text_score(model, tokenizer, row["text"])
    if mode == "continuation":
        prefix, continuation = prefix_tokens(tokenizer, row["prompt"], row["continuation"])
        results = likelihood(model, prefix, continuation)
        return results | {"correct": all(results["top1"]), "exact_last_word": all(results["top1"])}
    raise ValueError(f"{name} uses free-form generation")
