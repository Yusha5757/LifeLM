"""Frozen retention and candidate-selection policy."""
import json
import math

import torch
import torch.nn.functional as F

from fcl03.evaluation import (check_deadline, evaluate_closed_loop, evaluate_generation,
                              retention_ce, retention_drift)
from fcl03.generation import repeated_4gram_rate, role_marker_echo
from fcl03.serialization import encode_example
from .data import CAPS, read_json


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
    complete = [pair for pair in contrast.values() if set(pair) == {"matched", "mismatch"}]
    result["contrast_margin"] = (sum(pair["mismatch"] - pair["matched"] for pair in complete)
                                 / len(complete)) if complete else None
    result["contrast_pairs"] = len(complete)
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
    result = {"greedy": greedy, "public": scores, "closed_loop": closed_loop,
              "native_scores": native_answer_scores(greedy["raw"]),
              "native_context_pairs": native_context_scores(greedy["raw"])}
    historical = controls / "historical" / "strategic_generation.jsonl"
    catalog = controls / "historical" / "comparison_baselines.json"
    extended = controls / "ml_long_generation.jsonl"
    if extended.is_file():
        long_ml = evaluate_generation(model, tokenizer, extended, device, cfg["technical_greedy_tokens"], deadline=deadline)
        result["ml_long_generation"] = long_ml
        result["ml_long_scores"] = native_answer_scores(long_ml["raw"])
    if historical.is_file():
        protocol = read_json(catalog) if catalog.is_file() else None
        cap = protocol["protocol"]["greedy_max_new_tokens"] if protocol else 64
        archived = evaluate_generation(model, tokenizer, historical, device, cap, deadline=deadline)
        metrics = ("eos_rate", "repeat4", "role_echo_rate", "premature_eos", "median_answer_tokens")
        result["historical_health"] = {k: archived[k] for k in metrics}
        if protocol:
            older = evaluate_closed_loop(model, tokenizer, controls / "historical/strategic_closed_loop.jsonl",
                                         device, protocol["protocol"]["closed_loop_max_new_tokens"], deadline=deadline)
            result["historical_outputs"] = {"greedy": archived["raw"], "closed_loop": older}
            result["historical_comparison"] = historic_deltas(
                result["historical_health"], older["termination_rate"], protocol["checkpoints"])
    return result


def historic_deltas(current, closed_loop, checkpoints):
    result = {}
    for label, archival in checkpoints.items():
        reference = archival["strategic"]
        deltas = {key: current[key]-reference[key] for key in current}
        deltas["closed_loop_termination_rate"] = closed_loop - archival["closed_loop_termination_rate"]
        result[label] = {"strategic_metric_delta": deltas, "reference": reference,
                         "matched_protocol_preserved": {
                             key: value >= -1e-8 if key in {"eos_rate", "closed_loop_termination_rate"}
                             else value <= 1e-8 for key,value in deltas.items() if key != "median_answer_tokens"},
                         "open_answer_correctness_relevance_and_completeness": "independent_review_required"}
    return result


def health(candidate, reference, *, fixture=False, freeform_semantic=False):
    if fixture:
        return True
    current, parent = candidate["greedy"], reference["greedy"]
    public, earlier = candidate["public"], reference["public"]
    dialogue, prior_dialogue = candidate["closed_loop"], reference["closed_loop"]
    historical, previous = candidate.get("historical_health"), reference.get("historical_health")
    historically_safe = previous is None or (
        historical is not None and historical["eos_rate"] >= previous["eos_rate"] - .08
        and historical["repeat4"] <= previous["repeat4"] + .05
        and historical["role_echo_rate"] <= previous["role_echo_rate"] + .03)
    return (historically_safe and dialogue["termination_rate"] >= prior_dialogue["termination_rate"] - .10
            and dialogue["repeat4"] <= prior_dialogue["repeat4"] + .03
            and dialogue["role_echo_rate"] <= prior_dialogue["role_echo_rate"] + .05
            and all((public[c]["continuation"] <= earlier[c]["continuation"] + .08
                     if freeform_semantic and c == "semantic"
                     else public[c]["first"] <= earlier[c]["first"] + .10)
                    and public[c]["answers"] <= earlier[c]["answers"] + .08 for c in CAPS)
            and (earlier["contrast_margin"] is None or
                 (public["contrast_margin"] is not None and public["contrast_margin"] >= earlier["contrast_margin"] - .08))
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


def native_answer_scores(rows):
    """Track exact match and lexical overlap of native greedy answers by capability."""
    from collections import Counter, defaultdict
    import re

    def words(text):
        return re.findall(r"\b\w+\b", (text or "").casefold())

    def f1(predicted, target):
        if not predicted or not target:
            return 0.0
        shared = sum((Counter(predicted) & Counter(target)).values())
        return 2 * shared / (len(predicted) + len(target))

    results = defaultdict(list)
    for row in rows:
        predicted, expected = words(row["decoded"]), words(row.get("reference"))
        if expected and row.get("capability") in CAPS:
            results[row["capability"]].append((float(predicted == expected), f1(predicted, expected)))
    return {cap: {"rows": len(scores), "exact": sum(x for x, _ in scores)/len(scores),
                  "token_f1": sum(x for _, x in scores)/len(scores)}
            for cap, scores in results.items()}


def native_context_scores(rows):
    """Count changed answers and pairs correct on both published context variants."""
    from collections import defaultdict
    import re

    groups = defaultdict(list)
    for row in rows:
        if row["native_choice"] and row["contrast_family"]:
            match = re.match(r"\s*(yes|no)\b", row["decoded"], re.I)
            label = match[1].casefold() if match else None
            groups[row["contrast_family"]].append((label, row["reference"].casefold()))
    pairs = [group for group in groups.values() if len(group) == 2 and group[0][1] != group[1][1]]
    return {"pairs": len(pairs), "both_correct": sum(all(p == r for p,r in group) for group in pairs),
            "changed": sum(bool(group[0][0] and group[1][0] and group[0][0] != group[1][0]) for group in pairs)}


def promotion_status(result, reference):
    """Preserve candidate exports and reserve semantic approval for independent review."""
    candidate = result.get("evaluation")
    if result["reason"] != "planned_capacity" or not candidate or not result.get("retention", {}).get("formal_pass"):
        return {"status": "retention_safe_export_only", "automatic_promotion": False}
    current, parent = candidate.get("native_scores", {}), reference.get("native_scores", {})
    complete = all(cap in current and cap in parent for cap in CAPS)
    long_current = candidate.get("ml_long_scores", {}).get("ml", current.get("ml", {}))
    long_parent = reference.get("ml_long_scores", {}).get("ml", parent.get("ml", {}))
    native = candidate.get("native_context_pairs", {})
    earlier = reference.get("native_context_pairs", {})
    context_pass = native.get("pairs", 0) > 0 and native["both_correct"] >= earlier.get("both_correct", 0)
    proxy_pass = (complete and context_pass
                  and long_current["token_f1"] >= long_parent["token_f1"] + .01
                  and all(current[c]["token_f1"] >= parent[c]["token_f1"] - .03 for c in CAPS if c != "ml"))
    return {"status": "semantic_review_required" if proxy_pass else "native_score_gate_unmet",
            "automatic_promotion": False, "native_proxy_pass": bool(proxy_pass),
            "candidate_native_scores": current, "parent_native_scores": parent,
            "candidate_context_pairs": native, "parent_context_pairs": earlier,
            "candidate_long_ml_scores": long_current, "parent_long_ml_scores": long_parent,
            "historical_comparison": candidate.get("historical_comparison", {})}
