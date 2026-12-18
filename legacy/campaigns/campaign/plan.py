"""Experiment construction and throughput-limited scheduling rules."""
import math
import random

from .assets import stable_id
from .benchmarks import TASKS
from .data import COMMON_TEXT, perturb
from .search import BASELINE, BASELINES, pareto

SEEDS = [42, 1337, 1729, 7717, 9923]


def chunks(items, size):
    return [items[i:i+size] for i in range(0, len(items), size)]


def generation(items, settings, category, *, batch=4, seed=42, tier=2, **extra):
    return {"kind": "generation", "category": category, "items": items, "settings": settings,
            "config_id": stable_id(settings), "seed": seed, "batch": batch, "adjust_batch": True, "tier": tier,
            "cost": len(items) * settings["max_new_tokens"], "timeout": 180, **extra}


def gen_panel(items, cfgs, category, *, batch=4, seeds=SEEDS[:1], cap=None, tier=2):
    jobs = []
    for cfg in cfgs:
        if cap is not None:
            cfg = cfg | {"max_new_tokens": min(cap, cfg["max_new_tokens"]),
                         "min_new_tokens": min(cap - 1, cfg["min_new_tokens"])}
        for seed in (seeds if cfg["temperature"] else seeds[:1]):
            for chunk in chunks(items, max(1, min(batch * 2, 32))):
                jobs.append(generation(chunk, cfg, category, batch=batch, seed=seed, tier=tier))
    return jobs


def pilot(mode, devices):
    repeats = 1 if mode != "production" else 2
    choices = [1, 2] if mode == "cpu_smoke" else [1, 4, 8, 16]
    return [{"kind": "performance", "category": "pilot", "device": device, "tier": 1, "prompt_length": 32,
             "output_length": 6 if mode == "cpu_smoke" else 32, "batch": batch, "cache": True,
             "repeats": repeats, "timeout": 145} for device in devices for batch in choices]


def pilot_projection(shards, devices):
    rows = [row for body in shards for row in body["records"]]
    per_device = {}
    for device in devices:
        probes = []
        for row in rows:
            if row["device"] != device:
                continue
            samples = row["samples"]
            seconds = sum(x["seconds"] for x in samples)
            count = sum(x["generated_tokens"] for x in samples)
            overhead = sum(x.get("sampling_seconds", 0) for x in samples)
            probes.append({"batch": row["batch"], "tokens_per_second": count / seconds,
                           "sampling_fraction": overhead / seconds, "requests_per_second": len(samples) * row["batch"] / seconds})
        if probes:
            per_device[device] = max(probes, key=lambda r: r["tokens_per_second"])
    safe_batch = min((row["batch"] for row in per_device.values()), default=1)
    return {"per_device": per_device, "batch": safe_batch,
            "tokens_per_second": sum(row["tokens_per_second"] for row in per_device.values()),
            "requests_per_second_at_pilot_length": sum(row["requests_per_second"] for row in per_device.values()),
            "quality_projection": "Reserve 45% utilization for sampling complexity, scheduling, tools and benchmarks. Charge each candidate the full generation cap."}


def teacher(items, model, category="historical_models", **extra):
    return {"kind": "teacher", "category": category, "model": model,
            "items": [{"id": f"text-{i}", "text": text} for i, text in enumerate(items)], "tier": 1, **extra}


def core(mode, panels, batch):
    short = mode != "production"
    n = 2 if mode == "cpu_smoke" else 12 if short else 60
    cap = 6 if mode == "cpu_smoke" else 24 if short else None
    tasks = gen_panel(panels["development"][:n], BASELINES, "baseline", batch=batch, cap=cap, tier=1)
    for key in ("final", "base", "s075"):
        tasks.append(teacher(COMMON_TEXT[:2] if short else COMMON_TEXT, key))
        tasks.append(generation(panels["development"][:2 if short else 12],
                                BASELINE | {"max_new_tokens": cap or 64}, "historical_generation", model=key, batch=batch))
    tasks.extend([
        {"kind": "conditional", "category": "native_capabilities", "items": chunk, "tier": 2, "timeout": 120}
        for chunk in chunks(panels["development"][:4 if short else 180], 12)
    ])
    tasks.extend([
        {"kind": "tools", "category": "tools", "role": "cpu", "tier": 1, "suite": suite,
         "count": 2 if short else 100, "timeout": 100} for suite in ("calculator", "math")
    ])
    tasks.append({"kind": "tools", "category": "retrieval", "role": "cpu", "suite": "retrieval",
                  "lookup_config": {}, "count": 3 if short else 108, "tier": 1, "timeout": 180})
    return tasks


def research(mode, panels, batch):
    short = mode != "production"
    layer_count = 2 if mode == "cpu_smoke" else 4 if short else 16
    cases = [{"intervention": "baseline"}, {"intervention": "lens"}, {"intervention": "embedding"}]
    for layer in range(layer_count):
        cases.extend({"intervention": name, "layer": layer} for name in ("block", "attention", "mlp", "attention_rows"))
        cases.extend({"intervention": "head", "layer": layer, "head": head} for head in range(2 if short else 10))
        cases.extend({"intervention": "head_mean", "layer": layer, "head": h} for h in range(2 if short else 10))
        if not short:
            cases.extend({"intervention": k, "layer": layer} for k in ("patch", "patch_control"))
    cases.extend([{"intervention": "multiblock", "layers": [0, 1]}, {"intervention": "early_exit", "layers": list(range(8, 16))}])
    jobs = [{"kind": "research", "category": "interpretability", "cases": unit, "tier": 1, "timeout": 120}
            for unit in chunks(cases, 6)]
    if mode != "cpu_smoke":
        jobs.extend({"kind": "representation", "category": "representations", "other": key, "tier": 2}
                    for key in ("s075", "base", "random_control"))
    settings = BASELINE | {"max_new_tokens": 3 if mode == "cpu_smoke" else 16, "context_budget": 2048}
    lengths = [32, 64] if mode == "cpu_smoke" else [64, 256, 1024] if short else [32, 64, 128, 256, 512, 1024, 1536, 2032]
    for length in lengths:
        for position in ([.5] if short else [0, .25, .5, .75, 1]):
            jobs.append({"kind": "context", "category": "context", "context_length": length, "placement": position,
                         "item": {"id": f"ctx-{length}-{position}", "task": "context", "answer": "314159", "kind": "numeric"},
                         "settings": settings, "batch": 1, "tier": 2, "timeout": 100})
    modes = ["case"] if short else ["case", "whitespace", "punctuation", "distractor", "typo", "instruction_after"]
    perturb_items = [example for row in panels["robustness"][:2 if short else 28]
                     for example in [row | {"pair_id": row["id"], "perturbation": "original"}] + [perturb(row, mode) for mode in modes]]
    jobs += gen_panel(perturb_items, [BASELINE], "robustness", batch=batch, cap=6 if short else 64)
    return jobs


def perf(mode, batch):
    short = mode != "production"
    if mode == "cpu_smoke":
        cells = [("fp32", 1, 16, 3, True), ("fp32", 1, 16, 3, False), ("int8", 1, 16, 3, True)]
    elif short:
        cells = [(p, b, 64, 8, c) for p in ("fp32", "fp16") for b in (1, batch) for c in (True, False)]
    else:
        cells = [(p, b, t, o, c) for p in ("fp32", "fp16")
                 for b, t, o in [(1,16,16),(1,64,64),(1,256,64),(1,1024,32),(1,1536,32),
                                (2,32,32),(4,64,96),(8,128,128),(16,128,64),(32,64,64),(64,32,32),
                                (2,512,64),(4,256,256)]
                 for c in ([True, False] if b <= 4 and t <= 512 and o <= 96 else [True])]
        cells.append(("int8", 1, 64, 32, True))
    cells = list(dict.fromkeys(cells))
    return [{"kind": "performance", "category": "performance", "batch": b, "precision": p,
             "prompt_length": t, "output_length": o, "cache": c, "tier": 2,
             "role": "cpu" if p == "int8" else "model", "timeout": 120, "repeats": 1 if short else 3}
            for p, b, t, o, c in cells]


def benchmarking(bench, *, expansion=False, short=False):
    jobs = []
    for name, info in bench.items():
        if info["status"] != "available":
            continue
        items = info["items"]
        rng = random.Random(stable_id([name, 42]))
        items = rng.sample(items, len(items))
        if short and name == "wikitext":
            items = [item for item in items if len(item["text"]) <= 1800]
        num = min(len(items), 4 if short else 20 if name == "wikitext" else 200)
        selected = items[num:] if expansion else items[:num]
        shard_size = 1 if name == "wikitext" else 6 if TASKS[name][0] == "generation" else 16
        for chunk in chunks(selected, shard_size):
            if TASKS[name][0] == "generation":
                normalized = [row | {"kind": "numeric", "task": name, "gsm8k": True} for row in chunk]
                jobs.append(generation(normalized, BASELINE | {"prompt_mode": "qa", "max_new_tokens": 8 if short else 128},
                                       "standard_benchmarks", benchmark=name, batch=2, tier=2))
            else:
                jobs.append({"kind": "benchmark", "category": "standard_benchmarks", "benchmark": name,
                             "items": chunk, "tier": 2, "timeout": 150})
    return jobs


def screen_budget(mode, pilot_data, seconds, candidates):
    if mode == "cpu_smoke":
        return 2, min(4, len(candidates)), 6
    if mode == "rehearsal":
        return 4, min(12, len(candidates)), 16
    tokens = pilot_data["tokens_per_second"] * max(0, seconds) * .55
    if tokens < 30_000:
        return 8, min(48, max(3, int(tokens / (8 * 75)))), 96
    target = min(60, max(12, int(tokens / (150 * 85))))
    limit = min(len(candidates), max(3, int(tokens / (target * 85))))
    return target, limit, 256


def nominations(ranked):
    frontier = pareto(ranked)
    if not ranked:
        return {}, frontier
    valid = [row for row in frontier if row["utility"] > 0 and row["empty"] <= .35 and row["degeneration"] <= .35]
    if not valid:
        return {}, frontier
    fastest = min(valid, key=lambda r: r["mean_item_latency"])
    resistant = min(valid, key=lambda r: (r["degeneration"], r["repetition"], -r["utility"]))
    selected = {"overall": valid[0], "repetition_resistance": resistant, "low_latency": fastest}
    deterministic = [r for r in valid if not r["settings"]["temperature"]]
    stochastic = [r for r in valid if r["settings"]["temperature"]]
    if deterministic:
        selected["deterministic"] = deterministic[0]
    if stochastic:
        selected["stochastic_quality"] = stochastic[0]
    return selected, frontier
