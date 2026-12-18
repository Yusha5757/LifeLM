"""Behavioral monitoring and separate final review criteria for FCL-04 SFT."""
import math

from .data import CAPS


PATIENCE = 3


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, observed, baseline, tolerance, direction, group, *,
            diagnostic=False, severe=None):
        sign = 1 if direction == "max" else -1
        limit = baseline + sign * tolerance
        finite = math.isfinite(observed) and math.isfinite(baseline)
        passed = finite and sign * (observed - limit) <= 1e-8
        # An absolute failure floor and a large change are both required to
        # classify a finite rate as collapse. This protects already weak panels
        # from being misread as evidence of a new collapse.
        collapse = severe is not None and (
            sign * (observed - severe[0]) >= 0 and sign * (observed - baseline) >= severe[1])
        severity = ("hard" if not finite or (not passed and collapse)
                    else "diagnostic" if diagnostic else "pass" if passed else "moderate")
        self.rows.append({"predicate": name, "observed": observed if math.isfinite(observed) else None,
                          "baseline": baseline if math.isfinite(baseline) else None,
                          "threshold": limit if math.isfinite(limit) else None,
                          "direction": direction, "passed": passed, "severity": severity,
                          "group": group, "collapse_limit_and_delta": severe})

    def rate_panel(self, name, current, base, specs):
        for key, tolerance, direction, collapse in specs:
            self.add(f"{name}.{key}", current[key], base[key], tolerance, direction, name, severe=collapse)


def behavioral_checks(candidate, parent):
    checks = Checks()
    strategy = (
        ("eos_rate", .08, "min", (.35, .25)),
        ("repeat4", .05, "max", (.90, .20)),
        ("role_echo_rate", .03, "max", (.30, .20)),
    )
    checks.rate_panel("historical_health", candidate["historical_health"], parent["historical_health"], strategy)
    checks.rate_panel("greedy", candidate["greedy"], parent["greedy"], (
        ("eos_rate", .10, "min", (.35, .25)),
        ("repeat4", .03, "max", (.90, .20)),
        ("role_echo_rate", .05, "max", (.30, .20)),
        ("premature_eos", .05, "max", (.30, .20)),
    ))
    checks.rate_panel("closed_loop", candidate["closed_loop"], parent["closed_loop"], (
        ("termination_rate", .10, "min", (.15, .20)),
        ("repeat4", .03, "max", (.85, .20)),
        ("role_echo_rate", .05, "max", (.30, .20)),
    ))
    checks.rate_panel("ml_long_generation", candidate["ml_long_generation"], parent["ml_long_generation"], (
        ("eos_rate", .10, "min", (.25, .25)),
        ("repeat4", .03, "max", (.90, .15)),
        ("role_echo_rate", .05, "max", (.30, .20)),
        ("premature_eos", .05, "max", (.30, .20)),
    ))
    current, earlier = candidate["public"], parent["public"]
    for cap in CAPS:
        a, b = current[cap], earlier[cap]
        checks.add(f"public.{cap}.answers", a["answers"], b["answers"], .08, "max", f"public.{cap}")
        checks.add(f"public.{cap}.first", a["first"], b["first"], .10, "max", f"public.{cap}",
                   diagnostic=cap == "semantic")
        if cap == "semantic":
            checks.add("public.semantic.continuation", a["continuation"], b["continuation"],
                       .08, "max", "public.semantic")
        # A large, paired rise is evidence of losing answer quality rather
        # than just changing the first word of a valid free-form explanation.
        if all(math.isfinite(table[key]) for table in (a, b) for key in ("continuation", "answers")):
            if a["answers"] - b["answers"] >= .50 and a["continuation"] - b["continuation"] >= .35:
                checks.add(f"public.{cap}.paired_ce_collapse", a["answers"], b["answers"],
                           .50, "max", f"public.{cap}")
                checks.rows[-1].update(passed=False, severity="hard", paired_ce_collapse={
                    "continuation_observed": a["continuation"], "continuation_baseline": b["continuation"],
                    "continuation_threshold": b["continuation"] + .35})
    checks.add("public.contrast_margin", current["contrast_margin"], earlier["contrast_margin"],
               .08, "min", "grounding")
    checks.add("native_context.both_correct", candidate["native_context_pairs"]["both_correct"],
               parent["native_context_pairs"]["both_correct"], 0., "min", "grounding")
    return checks.rows


def boundary_decision(candidate, parent, previous_counts, final=False):
    rows = behavioral_checks(candidate, parent)
    bad = {row["group"] for row in rows if row["severity"] == "moderate"}
    counts = {group: previous_counts.get(group, 0) + 1 for group in sorted(bad)}
    hard = any(row["severity"] == "hard" for row in rows)
    streak = max(counts.values(), default=0)
    if final:
        action = "export_for_final_review"
    elif hard:
        action = "stop_severe_behavior"
    elif streak >= PATIENCE:
        action = "stop_persistent_regression"
    elif streak >= 2:
        action = "continue_at_reduced_lr"
    else:
        action = "continue_with_monitoring" if bad else "continue"
    return {"action": action, "streaks": counts, "checks": rows, "hard": hard, "patience": PATIENCE}


def final_checks(candidate, parent, monitor):
    """Technical acceptance permits independent review and never auto-promotes."""
    checks = Checks()
    for label in ("s075", "final"):
        comparison = candidate["historical_comparison"][label]
        for key, delta in comparison["strategic_metric_delta"].items():
            if key == "median_answer_tokens":
                continue
            if key == "closed_loop_termination_rate":
                observed = candidate["historical_outputs"]["closed_loop"]["termination_rate"]
            else:
                observed = candidate["historical_health"][key]
            direction = "min" if key in {"eos_rate", "closed_loop_termination_rate"} else "max"
            checks.add(f"historical.{label}.{key}", observed, observed - delta, 0., direction, label)
    checks.add("native.ml_long.token_f1", candidate["ml_long_scores"]["ml"]["token_f1"],
               parent["ml_long_scores"]["ml"]["token_f1"], -.01, "min", "ml")
    for cap in CAPS:
        if cap != "ml":
            checks.add(f"native.{cap}.token_f1", candidate["native_scores"][cap]["token_f1"],
                       parent["native_scores"][cap]["token_f1"], .03, "min", cap)
    reference_pairs = parent["native_context_pairs"]["both_correct"]
    checks.add("native_context.minimum_both_correct", candidate["native_context_pairs"]["both_correct"],
               reference_pairs, reference_pairs - max(1, reference_pairs), "min", "grounding")
    rows = [*monitor["checks"], *checks.rows]
    failed = [r["predicate"] for r in rows if not r["passed"] and r["severity"] != "diagnostic"]
    return {"status": "final_quality_rejected" if failed else "semantic_review_required",
            "automatic_promotion": False, "failed_predicates": failed, "checks": rows,
            "independent_review": "required"}


def log_checks(console, step, scope, checks, action):
    for row in checks:
        console.line(f"{scope} {step} | {row['predicate']} | observed={row['observed']} | "
                     f"baseline={row['baseline']} | {row['direction']}={row['threshold']} | "
                     f"{'PASS' if row['passed'] else 'FAIL'} | {row['severity']} | {action}"
                     + (f" | {row['paired_ce_collapse']}" if row.get("paired_ce_collapse") else ""))


def json_safe(value):
    """Represent nonfinite measurements explicitly in a strict JSON receipt."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
