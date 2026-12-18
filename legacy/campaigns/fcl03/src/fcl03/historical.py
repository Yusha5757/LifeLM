"""Frozen development gate and secondary historical comparisons."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .evaluation import _module, _panel_rows, check_deadline
from .generation import generate
from .serialization import build_prompt_text

DOMAINS = {"math", "ml", "english"}


@torch.inference_mode()
def _answer_logprob(model, tokenizer, prompt, answer, deadline):
    check_deadline(deadline)
    prompt_ids = tokenizer.encode(prompt).ids
    answer_ids = tokenizer.encode(answer).ids
    if not prompt_ids or not answer_ids or 0 in prompt_ids or 0 in answer_ids:
        raise ValueError("Invalid frozen historical prompt or answer")
    # This diagnostic keeps the exact FCL-02 token policy for comparability.
    # All FCL-03 training and current development data use the canonical boundary.
    module = _module(model)
    device = next(module.parameters()).device
    inputs = torch.tensor([prompt_ids + answer_ids], device=device)
    logits = module(inputs)[0, len(prompt_ids) - 1:].float()
    targets = torch.tensor([*answer_ids, 0], device=device)
    ce = F.cross_entropy(logits, targets, reduction="none")
    return {"raw_logprob": -float(ce[:-1].sum()), "normalized_logprob": -float(ce[:-1].mean()),
            "ce": ce[:-1].tolist(), "eos_ce": float(ce[-1]),
            "first_token_rank": int((logits[0] > logits[0, targets[0]]).sum()) + 1,
            "eos_rank": int((logits[-1] > logits[-1, 0]).sum()) + 1}


def answer_ce_historical(model, tokenizer, panel, deadline):
    rows = []
    for row in _panel_rows(panel):
        result = _answer_logprob(model, tokenizer, row["prompt"], row["answer"], deadline)
        rows.append({"id": row["id"], **result})
    first = [row["ce"][0] for row in rows]
    cont = [ce for row in rows for ce in row["ce"][1:]]
    return {"examples": len(rows), "first_token_ce": sum(first) / len(first),
            "continuation_ce": sum(cont) / len(cont),
            "eos_ce": sum(row["eos_ce"] for row in rows) / len(rows), "rows": rows}


def crossed_choices(model, tokenizer, panel, deadline):
    rows = _panel_rows(panel)
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], {})[row["queried_entity"]] = row["gold"]
    output = []
    for row in rows:
        wrong = next(value for key, value in groups[row["group"]].items()
                     if key != row["queried_entity"])
        gold = _answer_logprob(model, tokenizer, row["prompt"], row["gold"], deadline)
        alternative = _answer_logprob(model, tokenizer, row["prompt"], wrong, deadline)
        output.append({"id": row["id"], "group": row["group"], "order": row["evidence_order"],
                       "raw_margin": gold["raw_logprob"] - alternative["raw_logprob"],
                       "normalized_margin": gold["normalized_logprob"] -
                       alternative["normalized_logprob"]})
    return output


def generate_screening(model, tokenizer, panel, deadline):
    module = _module(model)
    entries = []
    for row in _panel_rows(panel):
        original = row["prompt"].strip()
        user = original.removeprefix("Question: ").removesuffix("\nAnswer:").strip()
        for style, prompt in (("qa", original), ("ua", build_prompt_text([], user))):
            ids = tokenizer.encode(prompt).ids
            output = generate(module, ids, 96, deadline=deadline)
            entries.append({"id": row["id"], "style": style, "prompt": prompt, "gold": row["gold"],
                            "ids": output.generated_ids, "output": output.text(tokenizer),
                            "stop": output.stop})
    return entries


def generate_behavioral(model, tokenizer, directory, deadline):
    module = _module(model)
    settings = json.loads((directory / "behavioral_settings.json").read_text())["settings"]
    rows = _panel_rows(directory / "behavioral_64.jsonl")
    results = []
    for row in rows:
        base = row["baseline"]
        generated = generate(module, base["prompt_ids"], settings["max_new_tokens"],
                             eos_id=settings["eos_id"], context_limit=settings["context_length"],
                             historical_repetition_stop=settings["native_exact_repetition_stop"],
                             deadline=deadline)
        results.append({"id": base["id"], **row, "candidate": {
            "generated_ids": generated.generated_ids, "answer": generated.text(tokenizer),
            "stop": generated.stop}})
    return results


def formal_pass(drift, threshold=0.05):
    return set(drift) == {"primary", "confirmation"} and all(
        values.keys() == DOMAINS and all(math.isfinite(value) and value <= threshold
                                        for value in values.values())
        for values in drift.values())


def score_behavioral_gate(generation, review, drift, minimum_gain=7):
    """Apply the historical gate to explicitly supplied human rubric decisions."""
    observed = {row["id"]: row for row in generation}
    judgments = {row["id"]: row for row in review["rows"]}
    if len(observed) != 64 or len(generation) != 64 or len(judgments) != 64 or (
            len(review["rows"]) != 64 or observed.keys() != judgments.keys()):
        raise ValueError("Exactly one generation and human grade is required for each frozen ID")
    regressions = review["clear_regression"]
    if set(regressions) != {"math", "ml", "rag"} or any(type(v) is not bool for v in regressions.values()):
        raise ValueError("Review must include paired math, ML and grounded regressions")
    base_usable = usable = base_eos = eos = base_format = formatting = 0
    for row in generation:
        baseline, judge = row["baseline"], judgments[row["id"]]
        grade = judge["grade"]
        if type(grade) is not int or grade not in (0, 1, 2):
            raise ValueError(f"Invalid grade for {row['id']}")
        base_usable += baseline["base_grade"] == 2
        usable += grade == 2
        base_eos += baseline["base_grade"] == 2 and baseline["stop"] == "eos"
        eos += grade == 2 and row["candidate"]["stop"] == "eos"
        if row["rubric"]["rubric"].get("format_rule"):
            if any(type(judge.get(key)) is not bool for key in ("base_format", "candidate_format")):
                raise ValueError(f"Missing format review for {row['id']}")
            base_format += judge["base_format"]
            formatting += judge["candidate_format"]
    behavior = usable - base_usable >= minimum_gain and (
        eos > base_eos or formatting > base_format) and not any(regressions.values())
    return {"behavior_pass": behavior, "retention_pass": formal_pass(drift),
            "accepted": behavior and formal_pass(drift), "usable_gain": usable - base_usable,
            "complete_eos": {"base": base_eos, "candidate": eos},
            "format": {"base": base_format, "candidate": formatting}}
