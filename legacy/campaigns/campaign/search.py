"""Freeze candidate construction and promote on common prompt/seed coverage."""
from collections import defaultdict
import itertools
import random
import statistics

from .assets import stable_id
from .data import FEW_SHOT

BASELINE = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.12, "repetition_window": 64,
            "repetition_scope": "generated", "max_new_tokens": 96, "min_new_tokens": 0,
            "prompt_mode": "chat", "effective_context": 2048, "repetition_guard": True,
            "eos_stopping": True, "kv_cache_enabled": True, "context_budget": 384,
            "output_reservation": 96, "input_truncation": "error"}
BASELINES = [BASELINE, BASELINE | {"repetition_penalty": 1.0, "repetition_guard": False},
             BASELINE | {"no_repeat_ngram_size": 3}]
DOMAINS = {
    "temperature": [0, .2, .4, .6, .8, 1, 1.2], "top_k": [None, 5, 10, 20, 40, 100],
    "top_p": [.5, .7, .8, .9, .95, 1], "min_p": [0, .01, .02, .05, .1],
    "epsilon": [0, .0003, .001, .003, .01], "eta": [0, .0003, .001, .003, .01],
    "typical_p": [.2, .5, .8, .95, 1], "repetition_penalty": [1, 1.05, 1.10, 1.12, 1.15, 1.20, 1.30],
    "repetition_window": [16, 32, 64, 128, 256, 2048], "repetition_scope": ["generated", "full_context"],
    "frequency_penalty": [0, .1, .2, .5], "presence_penalty": [0, .1, .3, .6],
    "no_repeat_ngram_size": [0, 3, 4, 5, 6, 8], "eos_logit_bias": [-3, -2, -1, 0, 1, 2, 3, 4],
    "min_new_tokens": [0, 8, 16, 24], "max_new_tokens": [32, 64, 96, 128, 192, 256],
    "effective_context": [128, 256, 512, 1024, 2048], "candidate_count": [1, 2, 3, 4],
    "candidate_ranking": ["sum", "mean", "length", "backend"], "length_exponent": [0, .5, 1],
    "prompt_mode": ["chat", "training", "qa", "definition", "raw", "worked_solution", "few_shot"],
    "dynamic_temperature_min": [None, .1, .3, .5], "repetition_guard": [True, False],
    "repetition_threshold": [2, 3, 4, 5], "short_cycle_detection": [False, True],
    "sentence_repetition_threshold": [0, 2, 3], "eos_suppression": [False, True],
    "soft_stop_tokens": [None, 16, 32, 64], "role_delimiter_stopping": [False, True],
    "quality_retry": [False, True], "output_reservation": [16, 32, 64, 96, 128],
    "context_budget": [64, 128, 256, 384, 512, 1024], "input_truncation": ["left", "right"],
}
TRUNCATION = ("top_k", "top_p", "min_p", "epsilon", "eta", "typical_p", "dynamic_temperature_min")
INTERACTIONS = (("temperature", "top_p"), ("temperature", "repetition_penalty"),
                ("repetition_penalty", "repetition_window"), ("repetition_penalty", "no_repeat_ngram_size"),
                ("frequency_penalty", "presence_penalty"), ("eos_logit_bias", "max_new_tokens"),
                ("prompt_mode", "context_budget"), ("candidate_count", "candidate_ranking"),
                ("temperature", "min_p"), ("temperature", "top_k"))
ADAPTIVE = {"base": 1.12, "maximum": 1.35, "increment": .05, "threshold": .2,
            "window": 32, "interval": 4, "relax": True}


def effective(overrides):
    settings = BASELINE | overrides
    if any(k in overrides for k in TRUNCATION) and not settings["temperature"]:
        settings["temperature"] = .6
    if settings.get("candidate_count", 1) == 1 and any(k in overrides for k in ("candidate_ranking", "length_exponent")):
        settings["candidate_count"] = 2
    if "length_exponent" in overrides:
        settings["candidate_ranking"] = "length"
    if settings.get("candidate_count", 1) > 1 and settings["temperature"] == 0:
        settings["temperature"] = .6
    if settings.get("soft_stop_tokens") and settings["soft_stop_tokens"] >= settings["max_new_tokens"]:
        settings["soft_stop_tokens"] = None
    return settings


def candidates(global_count=768):
    from lifelm_v02_week_3.inference.config import validate_config
    from .generation import check_settings

    cases = [("baseline", cfg) for cfg in BASELINES]
    for key, values in DOMAINS.items():
        for value in values:
            cases.append(("one_factor", effective({key: value})))
    for key, values in {"base": [1.05, 1.12, 1.2], "maximum": [1.25, 1.35, 1.5],
                        "increment": [.02, .05, .1], "threshold": [.1, .2, .3], "window": [16, 32, 64],
                        "interval": [2, 4, 8], "relax": [False, True]}.items():
        for value in values:
            cases.append(("adaptive", effective({"adaptive_repetition": ADAPTIVE | {key: value}})))
    for left, right in INTERACTIONS:
        a, b = DOMAINS[left], DOMAINS[right]
        for x, y in itertools.product((a[0], a[len(a)//2], a[-1]), (b[0], b[len(b)//2], b[-1])):
            cases.append(("interaction", effective({left: x, right: y})))
    rng = random.Random(794853)
    dimensions = ["temperature", "repetition_penalty", "repetition_window", "repetition_scope",
                  "frequency_penalty", "presence_penalty", "no_repeat_ngram_size", "eos_logit_bias",
                  "max_new_tokens", "min_new_tokens", "prompt_mode", "effective_context"]
    try:
        from scipy.stats import qmc
        import math
        points = qmc.Sobol(len(dimensions) + 2, scramble=True, seed=794853).random_base2(math.ceil(math.log2(max(1, global_count))))[:global_count]
        label = "sobol"
    except ImportError:
        columns = [rng.sample(range(global_count), global_count) for _ in range(len(dimensions) + 2)]
        points = [[(column[i] + .5) / global_count for column in columns] for i in range(global_count)]
        label = "stratified"
    for point in points:
        cfg = {key: DOMAINS[key][int(u * len(DOMAINS[key]))] for u, key in zip(point, dimensions)}
        if cfg["temperature"]:
            key = TRUNCATION[int(point[-2] * (len(TRUNCATION) - 1))]
            cfg[key] = DOMAINS[key][int(point[-1] * len(DOMAINS[key]))]
        cases.append((label, effective(cfg)))
    seen = set()
    for stage, settings in cases:
        if settings.get("effective_context", 2048) <= settings["min_new_tokens"]:
            continue
        check_settings(settings)
        inventory_config = {k: v for k, v in settings.items()
                            if k not in {"candidate_ranking", "length_exponent", "prompt_mode", "context_budget",
                                         "output_reservation", "effective_context", "input_truncation"}}
        validate_config(inventory_config)
        cfg_id = stable_id(settings)
        if cfg_id not in seen:
            seen.add(cfg_id)
            yield {"id": cfg_id, "stage": stage, "settings": settings}


def rank(rows, expected, seeds):
    """Promote complete configurations only, pairing on item and seed."""
    grouped = defaultdict(list)
    for row in rows:
        if row.get("score", {}).get("utility") is not None:
            grouped[row["config_id"]].append(row)
    ranked = []
    for cfg_id, rows in grouped.items():
        expected_seeds = 1 if rows[0]["requested_config"]["temperature"] == 0 else len(seeds)
        if len({(row["item_id"], row["seed"]) for row in rows}) != len(expected) * expected_seeds:
            continue
        if {row["item_id"] for row in rows} != set(expected):
            continue
        mean = lambda func: statistics.mean(func(row) for row in rows)
        ranked.append({"config_id": cfg_id, "n": len(rows), "utility": mean(lambda r: r["score"]["utility"]),
                       "degeneration": mean(lambda r: r["score"]["degenerate"]),
                       "repetition": mean(lambda r: r["score"]["repeated_ngrams"]["4"]),
                       "empty": mean(lambda r: r["score"]["empty"]),
                       "length": mean(lambda r: r["score"]["output_tokens"]),
                       "mean_item_latency": mean(lambda r: r["generation_seconds"]),
                       "settings": rows[0]["requested_config"]})
    return sorted(ranked, key=lambda r: (-r["utility"], r["degeneration"], r["empty"], r["repetition"],
                                        r["mean_item_latency"], r["config_id"]))


def pareto(ranked):
    def vector(row):
        return (-row["utility"], row["degeneration"], row["empty"], row["repetition"], row["mean_item_latency"])
    return [row for row in ranked if not any(
        all(a <= b for a, b in zip(vector(other), vector(row)))
        and vector(other) != vector(row) for other in ranked
    )]
