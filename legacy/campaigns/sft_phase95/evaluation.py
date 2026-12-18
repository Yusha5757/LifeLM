"""Frozen development generation, FP32 retention scoring, and the Step 1 gate."""

from collections import Counter
import hashlib
import json
import math
import statistics
import struct

import torch
from torch.nn import functional as F

from lifelm_v02_week_3.inference.candidates import extract_integer_answer
from lifelm_v02_week_3.inference.engine import generate_text
from lifelm_v02_week_3.inference.load_model import verify_sha256

from .data import PREPARATION, ROOT, read_jsonl

DOMAINS = ("math", "ml", "english")
REGRESSION_DOMAINS = ("math", "ml", "rag")


def development_rows(frozen, panel):
    spec = frozen["panels"]["development"]
    corpus = ROOT / spec["reference_and_rubric"]
    verify_sha256(corpus, frozen["data_freeze"]["sha256"])
    rows = {row["id"]: row for row in read_jsonl(corpus)}
    baseline = read_jsonl(PREPARATION / spec["path"])
    if panel == "interim":
        by_id = {row["id"]: row for row in baseline}
        baseline = [by_id[name] for name in spec["interim_ids"]]
    elif panel != "full":
        raise ValueError("Unknown development panel")
    return [(entry, rows[entry["id"]]) for entry in baseline]


@torch.inference_mode()
def generate_development(model, tokenizer, frozen, panel):
    """Reuse the exact frozen prompt IDs, including retrieval and history."""
    spec = frozen["panels"]["development"]["settings"]
    model.eval()
    entries = []
    for baseline, row in development_rows(frozen, panel):
        response, output, stop = generate_text(
            model, baseline["prompt_ids"], tokenizer, eos_id=spec["eos_id"],
            use_optimized=spec["use_optimized"], context_length=spec["context_length"],
            max_new_tokens=spec["max_new_tokens"], temperature=spec["temperature"],
            top_p=spec["top_p"], seed=spec["seed"], role_stopping=spec["role_stopping"],
            initial_eos_suppression=spec["initial_eos_suppression"],
            short_cycle_detection=spec["short_cycle_detection"],
            stop_sequences=spec["extra_stop_sequences"], device=spec["device"],
        )
        candidate_integer = None
        if row.get("candidate_compatible"):
            candidate_integer = extract_integer_answer({"text": response, "reason": stop})
        entries.append({
            "id": row["id"], "category": row["category"], "family_id": row["family_id"],
            "question": row["question"], "reference": row["reference_answer"], "rubric": row["rubric"],
            "evidence_sources": baseline["used"], "counterfactual": row.get("counterfactual"),
            "base": {"answer": baseline["response"], "stop": baseline["stop"],
                     "grade": baseline["base_grade"], "note": baseline["base_grade_note"]},
            "candidate": {"answer": response, "generated_ids": output, "stop": stop,
                          "parsed_integer": candidate_integer},
        })
    return {"kind": "development", "panel": panel, "settings": spec, "entries": entries,
            "candidate_stops": dict(Counter(row["candidate"]["stop"] for row in entries))}


def retention_inputs(frozen, panel):
    """Read only the frozen validation windows and verify both stream and window hashes."""
    if panel not in ("primary", "confirmation"):
        raise ValueError("Unknown retention panel")
    spec = json.loads((PREPARATION / frozen["panels"]["retention"]["path"]).read_text())
    if (spec["checkpoint_sha256"] != frozen["base"]["sha256"]
            or spec["stream_format"] != "little-endian uint16"
            or spec["raw_tokens_per_window"] != spec["sequence_length"] + 1):
        raise ValueError("Retention policy does not match the frozen Base")
    window_size = spec["raw_tokens_per_window"]
    domains = {}
    for name in DOMAINS:
        domain = spec["domains"][name]
        path = ROOT / domain["path"]
        if path.name != "validation.bin":
            raise ValueError("Retention inputs must come from pretraining validation")
        verify_sha256(path, domain["sha256"])
        windows = [window for window in domain["windows"] if window["panel"] == panel]
        if len(windows) != spec["count_per_domain_per_panel"]:
            raise ValueError(f"Wrong retention window count for {name}")
        tokens = []
        with path.open("rb") as stream:
            for window in windows:
                stream.seek(window["offset_0"] * 2)
                raw = stream.read(window_size * 2)
                if len(raw) != window_size * 2 or hashlib.sha256(raw).hexdigest() != window["input_sha256"]:
                    raise ValueError(f"Invalid frozen window {window['id']}")
                tokens.append(struct.unpack(f"<{window_size}H", raw))
        domains[name] = (windows, torch.tensor(tokens, dtype=torch.long))
    return spec, domains


@torch.inference_mode()
def measure_retention(model, frozen, panel):
    """Compare candidate minus archived Base NLL on identical 512-target windows."""
    spec, domains = retention_inputs(frozen, panel)
    if next(model.parameters()).device.type != "cpu" or next(model.parameters()).dtype != torch.float32:
        raise ValueError("The frozen retention comparison is CPU FP32")
    model.eval()
    summaries = {}
    size = spec["sequence_length"]
    for name, (windows, tokens) in domains.items():
        candidate_losses = []
        for batch in tokens.split(spec["compute"]["batch_size"]):
            logits = model(batch[:, :-1])
            losses = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="none")
            candidate_losses.extend(losses.reshape(-1, size).mean(dim=1).tolist())
        if not all(math.isfinite(value) for value in candidate_losses):
            raise FloatingPointError(f"Non-finite retention scores for {name}")
        paired = [{"id": row["id"], "offset_0": row["offset_0"], "base_nll": row["base_mean_nll"],
                   "candidate_nll": loss, "delta": loss - row["base_mean_nll"]}
                  for row, loss in zip(windows, candidate_losses, strict=True)]
        summaries[name] = {"mean_delta": statistics.mean(p["delta"] for p in paired), "windows": paired}
    return {"kind": "retention", "panel": panel, "targets_per_window": size, "domains": summaries}


def score_gate(frozen, generation, retention, review):
    """Apply the Step 1 decision rules after a human completes the frozen rubrics."""
    if (generation["panel"] != "full" or retention["panel"] != "primary"
            or generation["checkpoint_sha256"] != retention["checkpoint_sha256"]
            or generation["checkpoint_sha256"] != review["checkpoint_sha256"]):
        raise ValueError("The gate requires a full generation panel and primary retention on one checkpoint")
    entries = {row["id"]: row for row in generation["entries"]}
    judged = {row["id"]: row for row in review["rows"]}
    frozen_rows = development_rows(frozen, "full")
    ids = {row["id"] for _, row in frozen_rows}
    if (len(entries) != len(generation["entries"]) or len(judged) != len(review["rows"])
            or entries.keys() != ids or judged.keys() != ids):
        raise ValueError("Exactly one generation and review row are needed for each frozen ID")
    regression = review["clear_regression"]
    if regression.keys() != set(REGRESSION_DOMAINS) or any(type(v) is not bool for v in regression.values()):
        raise ValueError("Review must state whether each frozen behavior domain clearly regressed")

    base_usable = candidate_usable = base_eos = candidate_eos = base_format = candidate_format = 0
    categories = {}
    for baseline, row in frozen_rows:
        name = row["id"]
        human = judged[name]
        grade = human["grade"]
        if type(grade) is not int or grade not in (0, 1, 2):
            raise ValueError(f"Use a frozen grade of 0, 1 or 2 for {name}")
        base_ok = baseline["base_grade"] == 2
        candidate_ok = grade == 2
        base_usable += base_ok
        candidate_usable += candidate_ok
        base_eos += base_ok and baseline["stop"] == "eos"
        candidate_eos += candidate_ok and entries[name]["candidate"]["stop"] == "eos"
        counts = categories.setdefault(row["category"], {"base_usable": 0, "candidate_usable": 0})
        counts["base_usable"] += base_ok
        counts["candidate_usable"] += candidate_ok
        if row["rubric"].get("format_rule"):
            for key in ("base_format", "candidate_format"):
                if type(human.get(key)) is not bool:
                    raise ValueError(f"Review requires paired formatting judgments for {name}")
            base_format += human["base_format"]
            candidate_format += human["candidate_format"]
    threshold = frozen["panels"]["retention"]["threshold_nats_per_token"]
    deltas = {domain: retention["domains"][domain]["mean_delta"] for domain in DOMAINS}
    if not all(math.isfinite(delta) for delta in deltas.values()):
        raise ValueError("The retention gate requires finite domain deltas")
    warnings = [domain for domain, delta in deltas.items() if delta > threshold]
    gain = candidate_usable - base_usable
    passes_behavior = (gain >= frozen["checkpoint_gate"]["minimum_delta_usable_out_of_64"]
                       and (candidate_eos > base_eos or candidate_format > base_format)
                       and not any(regression.values()))
    return {
        "checkpoint_sha256": generation["checkpoint_sha256"],
        "decision": "pass" if passes_behavior and not warnings else
                    "retention_provisional" if passes_behavior else "behavior_below_gate",
        "base_usable": base_usable, "candidate_usable": candidate_usable, "usable_gain": gain,
        "base_complete_eos": base_eos, "candidate_complete_eos": candidate_eos,
        "base_format_passes": base_format, "candidate_format_passes": candidate_format,
        "by_category": categories, "clear_regression": regression,
        "retention_delta": deltas, "retention_threshold": threshold, "retention_over_threshold": warnings,
    }
