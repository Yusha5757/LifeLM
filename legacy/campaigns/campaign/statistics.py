"""Independent confirmation uses paired, template-clustered resampling."""
from collections import defaultdict
import math
import random
import statistics


def proportion(success, n):
    if n == 0:
        return {"n": 0, "value": None, "wilson_95": None}
    point = success / n
    z = 1.959964
    denom = 1 + z*z/n
    center = (point + z*z/(2*n)) / denom
    margin = z * math.sqrt(point * (1-point) / n + z*z / (4*n*n)) / denom
    return {"n": n, "success": success, "value": point,
            "wilson_95": [max(0, center-margin), min(1, center+margin)],
            "exact_upper_95_if_zero": 1 - .05**(1/n) if not success else None}


def quantile(values, probability):
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered) - 1) * probability
    lo = int(at)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (at - lo) * (ordered[hi] - ordered[lo])


def cluster_interval(groups, *, draws=2000, seed=371683, alpha=.05):
    clusters = [tuple(values) for values in groups.values() if values]
    if len(clusters) < 2:
        return {"clusters": len(clusters), "interval": None}
    rng = random.Random(seed)
    sums = [(sum(cluster), len(cluster)) for cluster in clusters]
    stats = []
    for _ in range(draws):
        chosen = rng.choices(sums, k=len(sums))
        stats.append(sum(x for x, _ in chosen) / sum(n for _, n in chosen))
    return {"clusters": len(clusters), "draws": draws, "seed": seed,
            "interval": [quantile(stats, alpha/2), quantile(stats, 1-alpha/2)]}


def paired(rows, baseline_id, expected_items=(), expected_seeds=(), alpha=.05, seed_expectations=None):
    configs = defaultdict(dict)
    reps = defaultdict(lambda: defaultdict(list))
    labels = {}
    for row in rows:
        metric = row.get("score", {}).get("utility")
        if metric is None:
            continue
        config_id, item = row["config_id"], row["item_id"]
        key = (item, row["seed"])
        configs[config_id][key] = metric
        reps[config_id][row["seed"]].append(metric)
        labels[item] = row.get("template") or item
    baseline = configs.get(baseline_id, {})
    base_items = {item: value for (item, _), value in baseline.items()}
    results = {}
    for config_id, data in configs.items():
        consolidated = defaultdict(list)
        for (item, seed), value in data.items():
            consolidated[item].append(value)
        paired_items = sorted(set(base_items) & set(consolidated))
        delta = {item: statistics.mean(consolidated[item]) - base_items[item] for item in paired_items}
        groups = defaultdict(list)
        for item, difference in delta.items():
            groups[labels[item]].append(difference)
        required = ((seed_expectations or {}).get(config_id) or
                    (expected_seeds[:1] if len(reps[config_id]) == 1 else expected_seeds))
        complete = (set(consolidated) == set(expected_items) and set(base_items) == set(expected_items)
                    and all((item, seed) in data for item in expected_items for seed in required)
                    and (not required or len(data) == len(expected_items) * len(required)))
        results[config_id] = {"paired_items": len(delta), "observations": len(data), "coverage_complete": complete,
                              "utility": statistics.mean(map(statistics.mean, consolidated.values())),
                              "utility_delta": statistics.mean(delta.values()) if delta else None,
                              "seed_utility": {str(k): statistics.mean(v) for k, v in reps[config_id].items()},
                              "clustered_ci": cluster_interval(groups, alpha=alpha)}
    return results


def calibration(pairs, n_bins=10):
    buckets = [[] for _ in range(n_bins)]
    for confidence, correct in pairs:
        if confidence is not None and correct is not None:
            buckets[min(n_bins - 1, int(confidence * n_bins))].append((confidence, bool(correct)))
    count = sum(map(len, buckets))
    rows = [{"low": i/n_bins, "high": (i+1)/n_bins, "n": len(bucket),
             "confidence": statistics.mean(x for x, _ in bucket) if bucket else None,
             "accuracy": statistics.mean(y for _, y in bucket) if bucket else None}
            for i, bucket in enumerate(buckets)]
    ece = sum(r["n"] * abs(r["confidence"] - r["accuracy"]) for r in rows if r["n"]) / count if count else None
    return {"n": count, "ece": ece, "bins": rows}


def selective(pairs):
    ordered = sorted((x, bool(y)) for x, y in pairs if x is not None and y is not None)[::-1]
    count = len(ordered)
    if not count:
        return []
    output, errors = [], 0
    points = {max(1, round(count * j / 10)) for j in range(1, 11)}
    for i, (confidence, correct) in enumerate(ordered, 1):
        errors += not correct
        if i in points:
            output.append({"coverage": i/count, "risk": errors/i, "n": i, "threshold_observed": confidence})
    return output
