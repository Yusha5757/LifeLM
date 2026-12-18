"""Auditable automated scoring, retention proxies and time-bounded experiment decisions."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import re


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str = "full"
    dataset: str = "screen.jsonl"
    lr: float = 7e-6
    replay_ce: float = 0.
    replay_kl: float = 0.
    seed: int = 9513
    epochs: int = 3
    limit: int | None = None
    parent: str | None = None
    stage: str = "screen"
    eos_weight: float = 1.
    microbatch: int | None = None

    def config(self, batch, interval, hints=None):
        values = {"dataset": self.dataset, "mode": self.mode, "lr": self.lr, "replay_ce": self.replay_ce,
                  "replay_kl": self.replay_kl, "seed": self.seed, "epochs": self.epochs,
                  "microbatch": batch, "evaluate_every": interval, "save_every": interval,
                  "monitor_per_family": 4, "replay_monitor_windows": 12, "eos_weight": self.eos_weight}
        if self.limit is not None:
            values["update_budget"] = self.limit
        return {**values, **(hints or {})}


def session_budget(requested_hours, billed_hours, charge_factor, already_seconds, finalization=720):
    values = (requested_hours, billed_hours, charge_factor, already_seconds, finalization)
    if (not all(type(value) in (int, float) and math.isfinite(value) for value in values)
            or not 0 < requested_hours <= 11 or billed_hours <= 0
            or charge_factor not in (1, 2) or already_seconds < 0 or finalization < 300):
        raise ValueError("Invalid wall or quota envelope")
    gross = min(requested_hours * 3600, billed_hours * 3600 / charge_factor)
    usable = gross - already_seconds - finalization
    if usable < 900:
        raise ValueError("Quota envelope is too small for setup, preflight and finalization")
    return usable, gross


def normal(text):
    return re.sub(r"\s+", " ", text.strip().casefold()).rstrip(".! ")


def json_value(text):
    def unique(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.dumps(json.loads(text, object_pairs_hook=unique), sort_keys=True, separators=(",", ":"), allow_nan=False)


def matches(text, expected, validator):
    text = text.strip()
    if validator == "json":
        try:
            valid = json_value(text) == json_value(expected)
        except (ValueError, TypeError, OverflowError):
            valid = False
        return valid, valid
    if validator == "integer":
        numeric = re.fullmatch(r"(?:the (?:answer|result|total|area) is\s+|(?:final )?answer:\s*)?([+-]?\d+)(?:[.!])?",
                               text.casefold())
        strict = bool(re.fullmatch(r"[+-]?\d+", text) and int(text) == int(expected))
        partial = bool(numeric and int(numeric[1]) == int(expected))
        return strict, partial
    if validator == "words":
        accepted = {normal(expected)}
        if normal(expected) == "unknown":
            accepted.update({"not stated", "insufficient information", "cannot be determined",
                             "not specified in the evidence", "the evidence does not say"})
        if normal(expected) == "mean squared error":
            accepted.update({"mse", "mean square error"})
        valid = normal(text) in accepted
        return valid, valid
    return text == expected.strip(), text == expected.strip()


def summarize(report, baseline, monitor):
    if len({item["id"] for item in report["generated"]}) != len(report["generated"]):
        raise ValueError("Duplicate generated case IDs")
    baseline_ids = {item["id"] for item in baseline["generated"]}
    if {item["id"] for item in report["generated"]} != baseline_ids or not baseline_ids:
        raise ValueError("Generation monitor differs from Base comparison")
    deltas = {domain: report["replay_monitor_nll"][domain] - baseline["replay_monitor_nll"][domain]
              for domain in ("math", "ml", "english")}
    if not all(math.isfinite(value) for value in [*deltas.values(), report["answer_nll"], report["eos_nll"]]):
        raise ValueError("Nonfinite monitor")
    baseline_strict = sum(matches(item["response"], monitor[item["id"]]["answer"],
                                  monitor[item["id"]].get("validator"))[0] and item["stop"] == "eos"
                          for item in baseline["generated"])
    strict = relaxed = 0
    family = Counter()
    categories = Counter()
    abstention = Counter()
    endings = Counter()
    outputs = []
    repeated = 0
    for item in report["generated"]:
        task = monitor[item["id"]]
        accurate, content = matches(item["response"], task["answer"], task.get("validator"))
        complete = accurate and item["stop"] == "eos"
        relaxed += content
        strict += complete
        if complete:
            family[task["family_id"]] += 1
            categories[task["category"]] += 1
        if task.get("answerability"):
            abstention[f"{task['answerability']}_total"] += 1
            abstention[f"{task['answerability']}_correct"] += complete
        endings[item["stop"]] += 1
        words = item["response"].casefold().split()
        grams = list(zip(words, words[1:], words[2:]))
        repeated += len(grams) > len(set(grams))
        outputs.append({"id": item["id"], "expected": task["answer"], "response": item["response"],
                        "stop": item["stop"], "correct_and_eos": complete, "relaxed_content": content})
    return {"strict": strict, "base_strict": baseline_strict, "gain": strict - baseline_strict, "relaxed": relaxed, "cases": len(outputs), "families": len(family),
            "correct_by_category": dict(categories), "answerability": dict(abstention),
            "stops": dict(endings), "repeated_word_trigrams": repeated,
            "max_proxy_delta": max(deltas.values()), "proxy_deltas": deltas,
            "answer_nll": report["answer_nll"], "eos_nll": report["eos_nll"], "samples": outputs}


def rank(candidate):
    score = candidate["score"]
    # Below-band drift is diagnostic. Only frozen local review can certify original retention.
    return (score["max_proxy_delta"] <= .05, score["strict"], score["families"], score["relaxed"],
            -score["max_proxy_delta"], -score["repeated_word_trigrams"], -candidate["updates"])


def pareto(candidates):
    axes = lambda c: (c["score"]["strict"], c["score"]["families"], -c["score"]["max_proxy_delta"])
    return [c for c in candidates if not any(other is not c and all(a >= b for a, b in zip(axes(other), axes(c)))
                                               and axes(other) != axes(c) for other in candidates)]


def early_stop(scores):
    if len(scores) < 3:
        return None
    tail = scores[-3:]
    if all(s["max_proxy_delta"] > .12 for s in tail[-2:]):
        return "two independent anchor checks show excessive proxy drift"
    if tail[0]["strict"] > tail[-1]["strict"] and tail[-1]["answer_nll"] > tail[0]["answer_nll"] + .10:
        return "generation and held-out answer likelihood both regressed"
    if len(scores) >= 4 and (max(s["strict"] for s in tail) == min(s["strict"] for s in tail)
                             and max(s["relaxed"] for s in tail) == min(s["relaxed"] for s in tail)
                             and tail[-1]["answer_nll"] > tail[0]["answer_nll"] - .03):
        return "three monitor intervals showed no meaningful progress"
    return None


def screen_arms():
    return [
        Arm("control-low-lr", limit=700),
        Arm("full-reference", replay_ce=.12, replay_kl=.60, limit=700),
        Arm("lora-reference", mode="lora", lr=8e-5, replay_ce=.12, replay_kl=.60, limit=700),
        Arm("full-reference-higher-lr", lr=1.2e-5, replay_ce=.12, replay_kl=.60, limit=700),
    ]


def followups(candidates, completed, max_steps):
    pool = sorted(pareto(candidates), key=rank, reverse=True)
    valid = [c for c in pool if c["score"].get("gain", c["score"]["strict"]) >= 2 and c["score"]["families"] >= 2
             and c["score"]["max_proxy_delta"] <= .08]
    if not valid:
        if "behavior-focus" not in completed:
            return [Arm("behavior-focus", dataset="focus.jsonl", lr=1e-5, replay_ce=.05, replay_kl=.35,
                        epochs=7, limit=min(650, max_steps), stage="focused")]
        if "retention-focus" not in completed and candidates:
            return [Arm("retention-focus", mode="lora", dataset="focus.jsonl", lr=1.5e-4, replay_ce=.08,
                        replay_kl=.45, epochs=6, limit=min(600, max_steps), stage="focused")]
        return []
    output = []
    for c in valid[:2]:
        source = c["arm"]
        settings = Arm(**source)
        name = "scale-" + settings.name
        if settings.stage in ("screen", "focused") and name not in completed:
            output.append(Arm(name, settings.mode, "campaign.jsonl", settings.lr * .65,
                              max(.06, settings.replay_ce), max(.30, settings.replay_kl), 9513, 3,
                              min(2400, max_steps), c["key"], "scale"))
    if output:
        return output
    leader = valid[0]
    if "seed-confirmation" not in completed:
        best = Arm(**leader["arm"])
        return [Arm("seed-confirmation", best.mode, "campaign.jsonl", best.lr,
                    best.replay_ce, best.replay_kl, 9514, 3, min(1800, max_steps), stage="replicate")]
    if "harder-mixture-stage" not in completed and leader["score"]["strict"] >= 6:
        best = Arm(**leader["arm"])
        return [Arm("harder-mixture-stage", best.mode, "focus.jsonl", best.lr*.60,
                    max(.08, best.replay_ce), max(.30, best.replay_kl), 9515, 10,
                    min(1200, max_steps), leader["key"], "scale")]
    return []
