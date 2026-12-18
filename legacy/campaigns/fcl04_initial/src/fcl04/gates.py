"""Frozen retention and candidate-selection policy."""
import json
import math

import torch
import torch.nn.functional as F

from fcl03.evaluation import (check_deadline, evaluate_closed_loop, evaluate_generation,
                              retention_ce, retention_drift)
from fcl03.generation import repeated_4gram_rate, role_marker_echo
from fcl03.serialization import encode_example
from .data import CAPS


def retention(model, panels, device, deadline):
    return {name: retention_ce(model, windows, device, deadline)
            for name, windows in panels.items()}


def retention_gate(current, base):
    drift = {p: retention_drift(current[p], base[p]) for p in current}
    values = [n for phase in drift.values() for n in phase.values()]
    if not values or not all(math.isfinite(n) for n in values):
        raise FloatingPointError("Invalid formal retention")
    high = max(values)
    level = "severe" if high > .055 else ("formal_fail" if high > .05 else
            ("warning" if high >= .042 else "safe"))
    return {"level": level, "max": high, "drift": drift, "formal_pass": high <= .05}


@torch.inference_mode()
def public_scores(model, tokenizer, path, device, deadline):
    model.eval()
    module = model.module if hasattr(model, "module") else model
    by_cap = {}
    contrast = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            check_deadline(deadline)
            cap = row["capability"]
            if cap not in CAPS:
                raise ValueError(f"Unrecognized evaluation capability: {cap}")
            ex = encode_example(tokenizer, row.get("turns", []), row["user"],
                                row["reference"], module.config["context_length"])
            ids = torch.tensor(ex.input_ids, dtype=torch.long, device=device)
            labels = ids[ex.answer_start:-1]
            logits = module(ids[:-1][None])[0, ex.answer_start-1:-1].float()
            losses = F.cross_entropy(logits, labels, reduction="none")
            report = by_cap.setdefault(cap, {"first": [], "continuation": [],
                                              "answers": [], "exact_choice": []})
            report["first"].append(float(losses[0]))
            if len(losses) > 1:
                report["continuation"].extend(losses[1:].tolist())
            report["answers"].extend(losses.tolist())
            if "contrast_id" in row:
                contrast.setdefault(row["contrast_id"], {})[row["variant"]] = float(losses.mean())
            if "alternatives" in row:
                scores = [float(losses.mean())]
                for answer in row["alternatives"]:
                    check_deadline(deadline)
                    alt = encode_example(tokenizer, row.get("turns", []), row["user"], answer,
                                         module.config["context_length"])
                    seq = torch.tensor(alt.input_ids, dtype=torch.long, device=device)
                    lg = module(seq[:-1][None])[0, alt.answer_start-1:-1].float()
                    scores.append(float(F.cross_entropy(lg, seq[alt.answer_start:-1])))
                report["exact_choice"].append(float(scores[0] < min(scores[1:], default=math.inf)))
    result = {cap: {key: sum(values) / len(values) for key, values in report.items() if values}
              for cap, report in by_cap.items()}
    result["contrast_margin"] = (sum(pair["mismatch"] - pair["matched"] for pair in contrast.values())
                                 / len(contrast)) if contrast else None
    return result


def evaluate(model, tokenizer, controls, device, cfg, deadline):
    if controls is None:
        return {"greedy": {}, "public": {}}
    greedy = evaluate_generation(model, tokenizer, controls / "generation.jsonl", device,
                                 cfg["greedy_tokens"], deadline=deadline)
    scores = public_scores(model, tokenizer, controls / "public.jsonl", device, deadline)
    closed_loop = evaluate_closed_loop(model, tokenizer, controls / "closed_loop.jsonl",
                                       device, min(48, cfg["greedy_tokens"]), deadline=deadline)
    turns = [turn for row in closed_loop["conversations"] for turn in row["turns"]]
    if not turns:
        raise ValueError("Closed-loop evaluation panel is empty")
    closed_loop["repeat4"] = sum(repeated_4gram_rate(t["generated_ids"]) for t in turns) / len(turns)
    closed_loop["role_echo_rate"] = sum(role_marker_echo(t["answer"]) for t in turns) / len(turns)
    return {"greedy": greedy, "public": scores, "closed_loop": closed_loop}


def health(candidate, reference, *, fixture=False):
    if fixture:
        return True
    current, parent = candidate["greedy"], reference["greedy"]
    public, earlier = candidate["public"], reference["public"]
    dialogue, prior_dialogue = candidate["closed_loop"], reference["closed_loop"]
    return (dialogue["termination_rate"] >= prior_dialogue["termination_rate"] - .10
            and dialogue["repeat4"] <= prior_dialogue["repeat4"] + .03
            and dialogue["role_echo_rate"] <= prior_dialogue["role_echo_rate"] + .05
            and all(public[c]["first"] <= earlier[c]["first"] + .10
                and public[c]["answers"] <= earlier[c]["answers"] + .08 for c in CAPS)
            and public["contrast_margin"] >= earlier["contrast_margin"] - .08
            and current["eos_rate"] >= parent["eos_rate"] - .10
            and current["repeat4"] <= parent["repeat4"] + .03
            and current["role_echo_rate"] <= parent["role_echo_rate"] + .05
            and current["premature_eos"] <= parent["premature_eos"] + .05)


def choose_main(direct, matched, parent, fixture=False):
    if fixture:
        return "matched"
    # Demand a predeclared conceptual CE gain against both references.
    if health(matched, parent) and health(matched, direct):
        if matched["public"]["ml"]["answers"] <= min(direct["public"]["ml"]["answers"],
                                                    parent["public"]["ml"]["answers"]) - .03:
            return "matched"
    if health(direct, parent):
        if direct["public"]["ml"]["answers"] <= parent["public"]["ml"]["answers"] - .03:
            return "direct"
    return None
