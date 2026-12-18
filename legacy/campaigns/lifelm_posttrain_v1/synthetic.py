"""Original synthetic tasks. Each function represents one independently reviewed family."""

from fractions import Fraction
import json
from math import gcd, lcm
import random
import statistics


def answer(question, target, **extra):
    return {"question": question, "answer": str(target), **extra}


def schedule(rng):
    a, b = rng.sample(range(3, 31), 2)
    result = lcm(a, b)
    assert result == next(n for n in range(1, a * b + 1) if n % a == n % b == 0)
    q = f"Two maintenance routines recur every {a} and {b} days. Both were performed today. When is the next shared day?"
    return answer(q, f"The first shared day is day {result}, the least common multiple.", value=result)


def tiling(rng):
    a, b = rng.sample(range(14, 101, 2), 2)
    side = gcd(a, b)
    assert side == max(k for k in range(1, min(a, b) + 1) if not (a % k or b % k))
    return answer(f"A {a} cm by {b} cm sheet is tiled with identical square stamps without gaps. Give the largest possible stamp side.",
                  f"Each side must divide both dimensions. Their greatest common divisor is {side}, so use {side} cm.",
                  value=side)


def fraction_error(rng):
    a, b, c, d = rng.sample(range(2, 27), 4)
    result = Fraction(a, b) / Fraction(c, d)
    assert result * Fraction(c, d) == Fraction(a, b)
    return answer(f"A calculation divides {a}/{b} by {c}/{d} by multiplying the two fractions directly. Correct the calculation.",
                  f"Invert the divisor. Then ({a}/{b}) × ({d}/{c}) = {result}.", value=str(result))


def work_rate(rng):
    a, b = rng.sample(range(3, 48), 2)
    hours = 1 / (Fraction(1, a) + Fraction(1, b))
    assert hours / a + hours / b == 1
    return answer(f"Two printers can finish the same print job alone in {a} and {b} hours. How long if they work together at constant rates?",
                  f"The combined rate is 1/{a} + 1/{b} jobs per hour. Its reciprocal is {hours} hours.", value=str(hours))


def invoice(rng):
    base, count, fee = rng.randint(9, 60), rng.randint(2, 12), rng.randint(2, 15)
    result = base * count + fee
    assert result == sum([base] * count + [fee])
    return answer(f"Bind {count} booklets at {base} credits per booklet. Add a single pickup charge of {fee} credits. Give the invoice total with one calculation.",
                  f"{count} × {base} + {fee} = {result} credits.", value=result)


def unit_ratio(rng):
    a, b, k = rng.randint(1, 24), rng.randint(2, 26), rng.randint(2, 8)
    result = a * k
    assert Fraction(result, b * k) == Fraction(a, b)
    return answer(f"A field guide lists {a} observations per {b} survey blocks. At the same rate, how many observations are expected over {b*k} blocks?",
                  f"{b*k} blocks are {k} times as many, so expect {a} × {k} = {result} observations.", value=result)


def mae(rng):
    a, b, c = rng.sample(range(-9, 14), 3)
    truth = (a, b, c)
    forecast = (b, c, a)
    errors = [abs(x - y) for x, y in zip(truth, forecast)]
    mean = Fraction(sum(errors), 3)
    assert mean == Fraction(2 * (max(truth) - min(truth)), 3)
    return answer(f"A regression model predicts {list(forecast)} for targets {list(truth)}. Compute the mean absolute error and show the error terms.",
                  f"The absolute errors are {errors}. Their mean is {mean}.", value=str(mean))


def linear_step(rng):
    w, g, d = rng.randint(-14, 15), rng.randint(-8, 12), rng.randint(2, 13)
    result = w - Fraction(g, d)
    assert (w - result) * d == g
    return answer(f"A scalar parameter is {w}, its gradient is {g}, and the learning rate is 1/{d}. Calculate one gradient descent update.",
                  f"Subtract the learning rate times the gradient: {w} - ({g})/{d} = {result}.", value=str(result))


def relu(rng):
    values = rng.sample(range(-23, 24), 4)
    result = [max(x, 0) for x in values]
    assert all(v >= 0 and (v == x or v == 0) for v, x in zip(result, values))
    return answer(f"Apply ReLU element by element to {values}. Explain the rule and give the output.",
                  f"ReLU sets negative entries to zero and keeps nonnegative entries. The output is {result}.",
                  value=result)


def dot(rng):
    a, b, c, d = rng.sample(range(-9, 12), 4)
    v = a*c + b*d
    assert v == sum(x*y for x, y in zip((a, b), (c, d)))
    return answer(f"An attention layer uses unscaled dot products. Query [{a}, {b}] is compared with key [{c}, {d}]. What is the score before softmax?",
                  f"Multiply corresponding coordinates and sum: ({a}) × ({c}) + ({b}) × ({d}) = {v}.", value=v)


def reshape(rng):
    a, b, c = rng.sample(range(2, 12), 3)
    v = a * b
    assert v * c == a * b * c
    return answer(f"A tensor of shape ({a}, {b}, {c}) merges its first two axes while preserving the final axis. Explain the new shape.",
                  f"The first two lengths multiply to {v}. The new shape is ({v}, {c}).", value=[v, c])


def lag(rng):
    a, b, c, d = rng.sample(range(10, 130), 4)
    return answer(f"A weekly series, oldest first, is [{a}, {b}, {c}, {d}]. What are the two most recent observations before the final one, in chronological order?",
                  f"The two lagged inputs, old to new, are {b} and {c}.", category="ml", value=[b, c])


def json_array(rng):
    a, b, c = rng.sample(("amber", "copper", "paper", "linen", "ash", "ivory", "slate", "bronze", "spruce"), 3)
    result = json.dumps([a, b, c], separators=(",", ":"))
    assert json.loads(result) == [a, b, c]
    return answer(f"Output a JSON array containing {a}, then {b}, then {c}. Include no extra text.", result, validator="json")


def pipe_row(rng):
    name = rng.choice(("Cedar", "Crane", "Wren", "Pine", "Ibis", "Oak", "Birch"))
    budget, visits = rng.randint(3, 90), rng.randint(1, 34)
    text = f"{name}|{budget}|{visits}"
    assert text.split("|") == [name, str(budget), str(visits)]
    return answer(f"Team {name} recorded {visits} visits and a budget of {budget}. Return team, budget, visits in that order. Use pipes, no spaces, no header.",
                  text, validator="exact")


def label_prefix(rng):
    label = rng.choice(("birch", "frost", "river", "stone", "cloud", "mint", "cobalt"))
    value = rng.randint(100, 999)
    text = f"run_{label}_{value}"
    assert text.partition("_")[2] == f"{label}_{value}"
    return answer(f"Build a run name from label {label} and number {value}. Use the prefix run_, then the label, an underscore, and the number. Output only the name.",
                  text, validator="exact")


def temporal_english(rng):
    name = rng.choice(("Nora", "Bea", "Eli", "Yara", "Hugo", "Mira"))
    a, b, c = rng.sample(("washed the trays", "swept the stairs", "watered the herbs", "checked the meter",
                          "closed the window", "dried the cups", "labelled the jars", "folded the towels"), 3)
    return answer(f"After {name} {a}, they {b}. Earlier still, they {c}. Which action happened first?",
                  f"{name} {c} first.")


def dialogue_constraint(rng):
    a, b = rng.sample(("wooden", "metal", "glass", "fabric", "paper", "plastic"), 2)
    thing = rng.choice(("tray", "box", "basket", "folder", "case", "sleeve"))
    use = rng.choice(("transport", "storage", "display", "sorting", "packing"))
    return answer(f"Which material should I avoid for {use}?", f"Avoid the {b} {thing}.",
                  mode="chat", history=[[f"For {use}, use the {a} {thing} and avoid the {b} {thing}.", "Understood."]])


def ground_threshold(rng):
    name = rng.choice(("Fir", "Rowan", "Juniper", "Poppy", "Aster"))
    threshold = rng.randint(12, 55)
    delta = rng.choice((-3, -2, -1, 0, 1, 2, 3))
    value = threshold + delta
    evidence = [f"Only exhibits with a humidity reading of at most {threshold} qualify for the dry cabinet.",
                f"The {name} exhibit has a reading of {value}.", "The cabinet is painted yellow."]
    rng.shuffle(evidence)
    eligible = value <= threshold
    assert eligible == (delta <= 0)
    return answer(f"Does the {name} exhibit qualify for the dry cabinet?", "Yes." if eligible else "No.",
                  evidence=evidence, validator="exact")


def ground_condition(rng):
    unit = rng.choice(("press", "mill", "conveyor", "lathe", "cutter"))
    a, b = rng.sample(range(12, 99), 2)
    state = rng.choice(("steady", "pulsing"))
    pair = (f"{a} units", f"{b} units")
    evidence = [f"The service card links a steady signal to {pair[0]} and a pulsing signal to {pair[1]}.",
                f"The {unit} currently shows a {state} signal.", f"The retired {unit} had no readout."]
    rng.shuffle(evidence)
    return answer(f"Which flow rate does the service card imply for the {unit} now?", pair[state == "pulsing"],
                  evidence=evidence, validator="exact")


def ground_abstain(rng):
    unit = rng.choice(("spindle", "hinge", "roller", "valve", "clamp"))
    model = rng.choice(("Alder", "Beech", "Cypress", "Dogwood", "Elm"))
    order = rng.randint(10, 87)
    told = rng.choice((True, False))
    evidence = [f"The {model} {unit} is recorded on install order {order}.",
                f"The old {unit} was made of steel.",
                f"The {model} {unit} is ceramic." if told else f"The {model} {unit} is serviced in spring."]
    rng.shuffle(evidence)
    variants = [f"The notes do not state the material of the {model} {unit}.",
                f"The material is unknown from these notes. Steel refers to the old {unit}."]
    return answer(f"What material is the {model} {unit} made of?", "Ceramic." if told else rng.choice(variants),
                  evidence=evidence, answerability="answerable" if told else "unanswerable")


# Whole-family development separation. These operators and narratives are absent from train.
def monitor_equation(rng):
    a, b, c = rng.sample(range(3, 17), 3)
    product = a * b * c
    assert product // (a * b) == c
    return answer(f"A box has width {a} cm, length {b} cm, and volume {product} cubic cm. Give the height as digits only.",
                  c, validator="exact")


def monitor_logic(rng):
    a, b = rng.sample(("amber", "silver", "red", "green", "purple", "orange", "brown"), 2)
    value = rng.choice((0, 1))
    chosen = (a, b)[value]
    return answer(f"Exactly one indicator is lit: {a} or {b}. The {chosen} indicator is dark. Name the lit color with one word.",
                  (b, a)[value], validator="exact")


def monitor_median(rng):
    values = rng.sample(range(-40, 41), 5)
    return answer(f"Give only the median as an integer for these values: {values}.",
                  statistics.median(values), validator="exact")


def monitor_softmax(rng):
    a, b, c = rng.sample(range(-10, 11), 3)
    logits = [a, b, c]
    value = logits.index(max(logits))
    return answer(f"A softmax receives logits {logits}. Give the zero-based index with the greatest probability, as one digit.",
                  value, validator="exact")


def monitor_instruct(rng):
    a, b, c = rng.sample(("cable", "plug", "switch", "motor", "panel", "sensor", "knob"), 3)
    return answer(f"Put alphabetically ordered {a}, {b}, and {c} in one comma-separated row. No spaces.",
                  ",".join(sorted((a, b, c))), validator="exact")


def monitor_ground(rng):
    who = rng.choice(("Kera", "Nilo", "Aven", "Sati", "Demi"))
    a, b = rng.sample(range(10, 93), 2)
    evidence = [f"{who} completed {a} laps before lunch.", f"{who} completed {b} laps after lunch."]
    rng.shuffle(evidence)
    return answer(f"How many more laps did {who} complete in the longer part of the day? Return digits only.",
                  abs(a-b), evidence=evidence, validator="exact")


def monitor_missing(rng):
    name = rng.choice(("Alder", "Junco", "Tansy", "Ember", "Kite", "Rook"))
    minutes = rng.randint(5, 18)
    described = rng.choice((True, False))
    evidence = [f"The {name} probe took {minutes} minutes to prepare.",
                f"The {name} probe passed calibration." if described else f"The {name} probe was moved after preparation."]
    return answer(f"Did the {name} probe pass calibration? Reply yes if confirmed or unknown if it is unreported.",
                  "yes" if described else "unknown", evidence=evidence, validator="exact",
                  answerability="answerable" if described else "unanswerable")


def monitor_chat(rng):
    a, b = rng.sample(("Nia", "Remy", "Inez", "Sam", "Noel", "Kim", "Sid", "Luz"), 2)
    return answer("Whom should I send the duplicate to? Give the name only.", b, mode="chat", validator="exact",
                  history=[[f"Send the original to {a} and give the duplicate to {b}.", "I can help track those copies."]])


TRAIN = {
    "mathematics": (schedule, tiling, fraction_error, work_rate, invoice, unit_ratio),
    "ml": (mae, linear_step, relu, dot, reshape, lag),
    "instruction": (json_array, pipe_row, label_prefix),
    "english": (temporal_english,),
    "conversation": (dialogue_constraint,),
    "grounded": (ground_threshold, ground_condition, ground_abstain),
}

MONITOR = {
    "mathematics": (monitor_equation, monitor_median), "reasoning": (monitor_logic,),
    "ml": (monitor_softmax,), "instruction": (monitor_instruct,),
    "grounded": (monitor_ground, monitor_missing), "conversation": (monitor_chat,),
}


def generate(split):
    families = TRAIN if split == "train" else MONITOR
    limit = 80 if split == "train" else 8
    rng = random.Random(24031 if split == "train" else 18901)
    for category, builders in families.items():
        for builder in builders:
            seen = set()
            for _ in range(limit * 30):
                row = builder(rng)
                passages = row.pop("evidence", [])
                row.setdefault("mode", "grounded" if passages else "qa")
                if passages:
                    row["evidence"] = [{"text": passage} for passage in passages]
                key = (row["question"], json.dumps(row.get("history", [])), tuple(sorted(passages)))
                if key in seen:
                    continue
                seen.add(key)
                family = f"ptv1-{builder.__name__.replace('_', '-')}"
                row.update({"id": f"{family}-{len(seen):03d}", "family_id": family, "category": category,
                            "split": split, "separator": " ", "provenance": "original local deterministic fixture",
                            "difficulty": "compositional" if builder in (work_rate, fraction_error, dot, ground_condition,
                                                                          temporal_english, monitor_ground) else "basic"})
                yield row
                if len(seen) == limit:
                    break
            else:
                raise ValueError(f"Insufficient unique inputs for {builder.__name__}")
