"""Deterministic authored task stream with paired changes and withheld compositions."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import random
import re

from lifelm_v02_week_3.inference.context import encode_prompt, pack_chat_history

VERSION = "lifelm-v2-authored-20261210"
TRAIN = ("add", "difference", "product", "packing", "fraction", "invoice", "read-field",
         "binding", "threshold", "two-hop", "missing", "chat-revision", "json-select",
         "sort-values", "chronology", "gradient", "mean-error", "ml-concept", "edit-sentence")
BRIDGE = ("shift-total", "ordered-filter", "linked-missing", "chat-route", "priority", "ml-compare")
FOUNDATION = ("add", "difference", "product", "read-field", "binding", "missing",
              "chat-revision", "json-select", "threshold", "chronology")
MIX = {"foundation": FOUNDATION, "balanced": TRAIN,
       "arithmetic": TRAIN + ("add", "product", "fraction", "packing", "invoice", "gradient", "mean-error") * 2,
       "grounding": TRAIN + ("binding", "threshold", "two-hop", "missing", "chat-revision", "read-field") * 3,
       "language": TRAIN + ("ml-concept", "edit-sentence", "chronology", "json-select", "chat-revision") * 3}
NAMES = {"train": ("Brindle", "Norwick", "Dunmere", "Ashden", "Farnley", "Thistle"),
         "adaptive": ("Valeford", "Merrin", "Oakmere", "Westfen", "Larkby", "Rutland"),
         "confirmation": ("Pember", "Holtwick", "Claymere", "Elmridge", "Foxben", "Heronby"),
         "preflight": ("Maribel", "Tinbrook", "Erdon", "Somerglen", "Bramley", "Doverly")}


@dataclass(frozen=True)
class Example:
    family: str
    category: str
    key: str
    question: str
    answer: str
    wrong: str | None
    expected: str
    style: str
    evidence: tuple = ()
    history: tuple = ()
    support: str | None = None
    prompt_mode: str | None = None


@dataclass(frozen=True)
class Encoded:
    case: Example
    prompt: tuple
    answer: tuple
    negative: tuple
    divergence: tuple | None


def seed_for(*values):
    return int.from_bytes(hashlib.blake2b(repr(values).encode(), digest_size=8).digest(), "big")


def varied(wording, split, variants):
    if split == "train":
        return variants[wording]
    return variants[2 if split == "adaptive" else 3]


def pair(family, split, serial, difficulty, form):
    """Return both values of a controlled change with matched answer formats."""
    rng = random.Random(seed_for(VERSION, family, split, serial))
    wording = rng.randrange(2)
    cap = {"basic": 12, "medium": 48, "advanced": 97}[difficulty]
    a, b, c, d, e = rng.sample(range(2, cap + 2), 5)
    if family == "difference":
        a, b, c = max(a,b,c), min(a,b,c), sorted((a,b,c))[1]
    first, second, third = rng.sample(NAMES[split], 3)
    items = rng.sample(("slate", "vellum", "copper", "wire", "glass", "wool", "paper", "clay"), 4)
    thing, rival, extra, spare = items
    mode = "integer"
    group = "mathematics"
    qa = []
    simple = {"add", "difference", "product", "packing", "fraction", "invoice", "shift-total"}
    if family in simple:
        for x in (b, c):
            if family == "add":
                val, work = a+x, f"{a} + {x} = {a+x}"
                task = varied(wording, split, (f"What is the sum of {a} and {x}?", f"Add {x} to {a}.",
                                            f"Combine a count of {a} with a count of {x}.", f"Evaluate {a} + {x}."))
            elif family == "difference":
                val, work = a-x, f"{a} - {x} = {a-x}"
                task = varied(wording, split, (f"Subtract {x} from {a}.", f"What is {a} minus {x}?",
                                            f"How much larger is {a} than {x}?", f"Find the difference {a} − {x}."))
            elif family == "product":
                val, work = a*x, f"{a} × {x} = {a*x}"
                task = varied(wording, split, (f"Multiply {a} by {x}.", f"Find the product of {x} and {a}.",
                                            f"Compute {a} times {x}.", f"Evaluate {a} × {x}."))
            elif family == "packing":
                total = a*x + d
                quotient, remainder = divmod(total, e)
                assert quotient * e + remainder == total and 0 <= remainder < e
                val, work = remainder, f"{total} = {quotient} × {e} + {remainder}"
                task = varied(wording, split, (f"Pack {total} parts in groups of {e}. How many parts remain unpacked?",
                                            f"Fill as many sets of size {e} as possible from {total} pieces. How many pieces remain?",
                                            f"Find the leftover count if {total} objects fill groups of {e}.",
                                            f"How many spare objects follow the final complete group of {e} out of {total}?"))
            elif family == "fraction":
                # Two nontrivial integer scalars on a rational quantity.
                val = Fraction(a, d) * x
                assert val * d == a*x
                work = f"{a}/{d} × {x} = {a*x}/{d} = {val}"
                task = varied(wording, split, (f"Multiply the fraction {a}/{d} by {x}.", f"Find {x} times {a}/{d}.",
                                            f"Evaluate the exact rational product {a}/{d} × {x}.",
                                            f"Report the reduced value of {x} copies of {a}/{d}."))
                mode = "fraction"
            elif family == "invoice":
                val, work = a*x+d, f"{a} × {x} = {a*x}; {a*x} + {d} = {a*x+d}"
                task = varied(wording, split, (f"{first} orders {a} reels for {x} credits per reel plus a fixed {d}-credit handling charge. What is the total?",
                                            f"A fixed charge of {d} credits is added to {a} items costing {x} each. Calculate the full bill.",
                                            f"Compute the total including the single {d}-credit fee for {a} parcels at {x} per parcel.",
                                            f"What is the complete charge for {a} units at {x} plus one fee of {d}?"))
            else:
                val, work = 2*x+a-d, f"{x} + {x} = {2*x}; {2*x} + {a} = {2*x+a}; {2*x+a} - {d} = {2*x+a-d}"
                task = f"Two shifts each record {x} items. A third adds {a}, and {d} are voided. Find the net count."
            qa.append((task, str(val), work, (), (), None))
    elif family in ("read-field", "binding", "two-hop", "missing", "linked-missing", "priority", "threshold"):
        group = "grounded"
        for direction, x in enumerate((b,c)):
            sid = (first, second)[direction]
            other = (second, first)[direction]
            if family == "read-field":
                val, work = str(x), f"The {first} intake record explicitly lists {x} units."
                evidence = [f"{first} intake recorded {x} units and {e} inspection marks.",
                            f"The prior intake at a separate depot recorded {a} units."]
                task = varied(wording, split, (f"How many units did {first} intake record?", f"Extract the unit count for {first}.",
                                            f"What count of units appears in the {first} entry?",
                                            f"Read the {first} units field, ignoring inspection marks."))
            elif family in ("binding", "two-hop", "linked-missing"):
                val = "unknown" if family == "linked-missing" and direction else thing if not direction else rival
                mode = "words"
                evidence = [f"The {first} tag is paired with bay {a}. The {second} tag is paired with bay {d}.",
                            f"Bay {a} stores {thing}. Bay {d} stores {rival}.",
                            f"The {third} tag was retired and used to label {extra}."]
                if family == "linked-missing" and direction:
                    evidence[1] = f"Bay {a} stores {thing}. Bay {d} was inspected on Tuesday."
                if family == "binding":
                    evidence[0] = f"The {first} tag labels {thing}. The {second} tag labels {rival}."
                    evidence[1] = f"The older shipment was labeled {spare}."
                task = f"Which material is associated with the {sid} tag? If missing, answer unknown."
                work = f"The tag leads to {'a record without a stated material' if val == 'unknown' else val}."
            elif family == "missing":
                val = str(b) if not direction else "unknown"
                mode = "words"
                evidence = [f"{first} uses a {thing} frame." + (f" Its handle weighs {b} grams." if not direction else ""),
                            f"The replacement handle at {second} weighs {c} grams.",
                            f"The {first} frame itself weighs {a} grams."]
                task = varied(wording, split, (f"What does the handle at {first} weigh? Say unknown if absent.",
                                            f"Report the {first} handle weight in grams or unknown if unspecified.",
                                            f"Which number gives the handle mass at {first}? Use unknown if missing.",
                                            f"From the records, get the handle mass for {first} or state unknown."))
                work = f"The frame weight belongs to a separate attribute. The handle weight is {val}."
            elif family == "priority":
                mode = "words"
                val = thing if direction else rival
                evidence = [f"An earlier instruction says choose {extra}.",
                            f"The new instruction says choose {thing} only when the cover is closed, otherwise choose {rival}.",
                            f"The cover is {'closed' if direction else 'open'}."]
                task = "Use the newest applicable instruction. Which material should be chosen?"
                work = f"The recent rule applies to the observed cover state and selects {val}."
            else:
                mode = "words"
                evidence = [f"Only measurements strictly below {a} enter the left queue. All others enter the right queue.",
                            f"The current measurement is {a-1 if direction else a}.",
                            f"The old queue carried {x} batches from a different inspection."]
                val = "left" if direction else "right"
                task = "Which queue receives the current measurement?"
                work = f"The current measurement is {'below' if direction else 'equal to'} {a}, so it enters the {val} queue."
            # Same order across a counterfactual pair. Change only the query or one evidence value.
            ordered = sorted(enumerate(evidence), key=lambda item: seed_for(serial, item[0]))
            qa.append((task, str(val), work, tuple(value for _, value in ordered), (), val))
    elif family in ("chat-revision", "chat-route"):
        group, mode = "conversation", "words"
        for x in (thing,rival):
            history = ((f"Refer to the trial package as {extra}.", "I will use that label."),
                       (f"Update the label to {x}. Keep the original label on the rejected parcel.", "I have recorded the correction."))
            task = varied(wording, split, ("Which label applies to the trial package now?", "Give the corrected label.",
                                        "What is the label after my correction?", "Which name should I use for the trial package?"))
            if family == "chat-route":
                history = ((f"Send the working parcel to {second}, and keep {first} as the default for other parcels.", "Understood."),
                           (f"For the working parcel only, use the route named {x} instead.", "I have updated that route."))
                task = "Which route should the working parcel take?"
            qa.append((task, x, f"The latest instruction specifies {x}.", (), history, None))
    elif family in ("json-select", "sort-values", "ordered-filter"):
        group, mode = "format", "json"
        for x in (b,c):
            values = [d,x,a,e]
            if family == "json-select":
                val = {"item": thing, "quantity": x}
                task = varied(wording, split, (f"Copy item {thing} and quantity {x} into a JSON object with item and quantity.",
                                            f"Publish one JSON object. Use keys item and quantity for {thing} and {x}.",
                                            f"Encode {thing} with quantity {x} as JSON using the fields item and quantity.",
                                            f"Return item={thing} and quantity={x} in one JSON object using those types."))
            elif family == "sort-values":
                val = sorted(values)
                task = f"Sort {values} from smallest to largest and return only a JSON array."
            else:
                val = sorted((v for v in values if v != a), reverse=True)
                task = f"Remove {a} from {values} and return a JSON array in descending order."
            raw = json.dumps(val, separators=(",", ":"))
            assert json.loads(raw) == val
            qa.append((task, raw, "", (), (), None))
        form = "direct"
    elif family in ("chronology", "edit-sentence"):
        group, mode = "english", "words"
        for x,y in ((thing,rival),(rival,thing)):
            if family == "chronology":
                task = f"The writer moved the {x} spool before the {y} spool. The {extra} spool was moved after both. Which spool was moved second?"
                val = y
                work = f"The order is {x}, {y}, then {extra}, so the second spool is {y}."
            else:
                mode = "literal"
                task = f"In the sentence 'The tray is made of {extra}.', change only {extra} to {x}. Return the edited sentence."
                val = f"The tray is made of {x}."
                work = ""
                form = "direct"
            qa.append((task, val, work, (), (), None))
    else:
        group = "ml"
        for x in (b,c):
            if family == "gradient":
                val = str(a-x)
                work = f"With a unit learning rate, subtract the gradient: {a} - {x} = {val}"
                task = f"A parameter is {a}, its gradient is {x}, and its learning rate is 1. What is the value after one gradient descent step?"
            elif family == "mean-error":
                val = str(Fraction(abs(a-x)+abs(d-e), 2))
                work = f"The absolute errors are {abs(a-x)} and {abs(d-e)}; their mean is {val}"
                task = f"Targets are {a} and {d}. Predictions are {x} and {e}. Calculate mean absolute error."
                mode = "fraction"
            elif family == "ml-compare":
                mode = "words"
                choice = 0 if x == b else 1
                task = f"A forecast error of {a} becomes {a*a if choice else a} when transformed. Is the transformation identity or squaring?"
                val = ("identity","squaring")[choice]
                work = f"The transformed error matches {val}."
            else:
                mode = "words"
                choice = ((serial % 4) + (x == c)) % 4
                op = ("average the magnitudes of errors", "average the squares of errors",
                      "leave the largest score as the chosen index", "set negative inputs to zero while keeping others")[choice]
                val = ("mean absolute error","mean squared error","argmax","relu")[choice]
                task = f"In an experiment with {a} observations, name the operation that would {op}."
                work = ("Taking magnitudes prevents negative and positive errors cancelling.",
                        "Squaring makes large errors count more heavily.",
                        "Argmax gives the index of the largest value.",
                        "ReLU applies a zero floor to each value.")[choice]
            qa.append((task, val, work, (), (), None))
    if form == "worked" and not all(x[2] for x in qa):
        form = "direct"
    out = []
    for i, (task, val, work, evidence, history, support) in enumerate(qa):
        other = qa[1-i][1]
        # Counterfactual cases with an unchanged valid result are used as ordinary CE.
        style = "worked" if form == "worked" else mode
        if form == "worked":
            task += " Explain briefly, then give the final value on a new line beginning with Result:."
            answer, wrong = f"{work.rstrip('.')}.\nResult: {val}", f"{work.rstrip('.')}.\nResult: {other}"
        else:
            instruction = {"integer": " Give just the integer.", "fraction": " Give just the reduced number.",
                           "words": " Give just the requested value.", "json": " Use only JSON.", "literal": ""}[mode]
            # A missing-data family allows the literal abstention answer alongside values.
            task += instruction
            answer, wrong = val, other
        out.append(Example(family, group, f"{split}-{serial}-{family}-{i}", task, answer,
                           wrong if val != other else None, val, style, evidence, history, support))
    return tuple(out)


def long_pair(split, serial, length, depth=None):
    """Grounded documents with multiple entities, changed bindings, and naturally positioned distractors."""
    rng = random.Random(seed_for("long", split, serial, length))
    names = NAMES[split]
    target, alternate, third = rng.sample(names, 3)
    c, d = rng.sample(("amber", "linen", "spruce", "frost", "lilac", "brass", "indigo", "silver"), 2)
    code = rng.randrange(102, 987)
    hops = serial % 3 == 2
    absent = serial % 7 == 2
    # Vary source depth over the useful physical interval while staying below the chosen profile.
    count = length // 64
    at = min(count - 2, max(0, int((depth if depth is not None else rng.uniform(.06,.93)) * count)))
    passages = []
    for j in range(count):
        place = rng.choice(names)
        x, y = rng.randrange(10,999), rng.randrange(10,999)
        noun = rng.choice(("labels", "clips", "sheets", "tins", "trays", "slips", "cards"))
        scene = rng.choice((
            f"An inventory at {place} counted {x} {noun} during the earlier shift and {y} during the later shift.",
            f"The {place} workroom catalogued a row of {x} {noun}; a nearby cabinet contained {y} others.",
            f"A routine ledger at {place} describes {x} {noun} kept for an exhibit and {y} held for sorting.",
            f"Visitors at {place} walked past {x} {noun}, which were stored separately from {y} display objects.",
        ))
        passages.append(f"{scene} These figures relate to display preparation only. The reporter asked the coordinator "
                        "to attach the inventory sheet to the internal record for later comparison.")
    passages.insert(at, f"The approved register routes the {target} specimen to locker {code}. An earlier draft routed a {alternate} specimen elsewhere.")
    out = []
    for i,value in enumerate((c,d)):
        evidence = list(passages)
        if hops:
            evidence.insert(count-at, f"The certified locker roster says locker {code} has a verified label of {value}.")
            question = f"From the approved register and certified roster, give the verified label for the {target} specimen. Return one word or unknown."
        else:
            evidence[at] += f" Its verified label is {value}."
            question = f"Give the verified label for the {target} specimen from the approved register. Return one word or unknown."
        if absent and i:
            evidence[at] = f"The approved register routes the {target} specimen to locker {code+1}. It does not state its verified label."
            value = "unknown"
        out.append(Example("long-link" if hops else "long-select","grounded",f"{split}-long-{serial}-{i}",
                           question, value, (d if not i else c) if not (absent and not i) else "unknown",
                           value, "words", tuple(evidence), support=f"locker {code}"))
    return tuple(out)


def encode(example, tokenizer, length):
    if example.history or example.prompt_mode == "chat":
        rendered, prefix, dropped = pack_chat_history(example.question, example.history, tokenizer,
                                                      context_length=length, max_new_tokens=96)
        if dropped:
            raise ValueError("A planned chat turn would be truncated")
    else:
        mode = example.prompt_mode or ("grounded" if example.evidence else "qa")
        rendered, prefix = encode_prompt(example.question, tokenizer, context_length=length,
                                         max_new_tokens=96, mode=mode, evidence=example.evidence)
    # Match native BPE continuation boundaries, distinct from role formatting.
    def continuation(answer):
        for sep in (" ", "\n"):
            text = rendered + sep + answer
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if ids[:len(prefix)] == prefix and len(ids) + 1 <= length and 0 not in ids:
                if tokenizer.decode(ids) != text:
                    raise ValueError(f"BPE roundtrip failed for {example.key}")
                return tuple(ids[len(prefix):])
        raise ValueError(f"Prompt-changing BPE boundary or capacity exceeded for {example.key}")

    gold = continuation(example.answer)
    wrong = continuation(example.wrong) if example.wrong else ()
    divergence = next(((i,p,n) for i,(p,n) in enumerate(zip(gold,wrong)) if p != n), None)
    return Encoded(example, tuple(prefix), gold, wrong, divergence)


def cases(split, mix, step, batch, seed, length=2048, ramp=1000):
    rng = random.Random(seed_for(VERSION, split, mix, seed, step))
    families = MIX[mix]
    for k in range(batch//2):
        serial = seed_for(split, seed, step, k)
        if length > 2048 and (k == 0 or rng.random() < .60):
            yield from long_pair(split, serial, length)
            continue
        options = ("basic", "medium", "advanced")
        difficulty = rng.choices(options, (5, 3, 1) if step < ramp else (2, 4, 3))[0]
        family = families[(step*(batch//2)+k+seed) % len(families)]
        form = "worked" if rng.random() < (.26 if mix == "foundation" else .42) else "direct"
        yield from pair(family, split, serial, difficulty, form)


def evaluation(split, length, quick=False):
    if split not in ("adaptive", "confirmation"):
        raise ValueError("Selection requires an independent case split")
    cases_per_family = 1 if quick else 3 if split == "adaptive" else 5
    families = ("add","read-field","binding","missing","chat-revision","json-select","gradient","chronology",
                "shift-total","ordered-filter","linked-missing","chat-route","priority","ml-compare")
    for family in families:
        for i in range(cases_per_family):
            yield from pair(family, split, seed_for("held", split, family, i),
                            ("basic","medium","advanced")[i%3], "worked" if i%4 == 3 else "direct")
    if length > 2048:
        for i,depth in enumerate((.1,.45,.75,.9) if not quick else (.15,.8)):
            for hop in (0,2):
                yield from long_pair(split, 90000+12*i+hop, length, depth)


DONORS = {
    "math": ("A square matrix has one main-diagonal entry per row. The trace is the sum of those entries.",
             "In a coordinate system the slope is the ratio of vertical change to horizontal change.",
             "The complement of an event comprises all outcomes outside the event.",
             "An inverse undoes a transformation on the part of its domain where the inverse is defined."),
    "ml": ("A confusion matrix groups examples by actual class and predicted class.",
           "Softmax transforms a finite vector into normalized positive weights.",
           "A validation split measures behavior outside the samples used to update the parameters.",
           "A weight penalty can favor smaller parameters while the model minimizes a data-fit term."),
    "english": ("The schedule was revised after the room became unavailable.",
                "An editor moving a paragraph checks that its pronouns still have clear antecedents.",
                "The timetable includes shorter intervals during the morning and a longer break before noon.",
                "A researcher wrote a note about the incident after comparing several accounts."),
}
PROBES = {
    "math": ("Similar triangles share angle measurements. Corresponding side lengths have a common scale factor.",
             "A prime factorization writes a positive integer as a product of prime numbers.",
             "For mutually exclusive events, their intersection is empty. Their union has the sum of their individual probabilities.",
             "In a proof by induction the base step establishes the first case, followed by proof of the inductive implication."),
    "ml": ("Caching keys and values avoids recomputing them for each previously processed token.",
           "Class weights alter the contribution that errors on different target classes make to an objective.",
           "A residual connection can carry the input around a transformation and combine both paths.",
           "Pooling summarizes multiple input positions to produce a smaller representation."),
    "english": ("A traveler spent the afternoon walking between the platforms and the city center.",
                "The booklet describes several birds by their song, seasonal range and nest materials.",
                "The volunteers chose a meeting place after discussing the route and weather forecast.",
                "A visitor noticed that the gallery placed older recordings in a separate section."),
}


PROBE_TAILS = (
    "The passage introduces a separate situation and compares what is known with what remains uncertain.",
    "The account also records an exception. That exception affects how the following example should be interpreted.",
    "A brief follow-up clarifies the meaning of one earlier term. Several readers had interpreted it in a different way.",
    "A second perspective explains how the claim depends on the assumptions stated at the beginning.",
)

def anchors(split, tokenizer):
    source = DONORS if split == "train" else PROBES
    endings = (
        "The next paragraph gives a concrete example. Each symbol is defined before it appears in a calculation.",
        "Readers may compare the statement with a worked example. A carefully chosen example can clarify the original claim.",
        "The writer records concise examples in a notebook. Each example is accompanied by an explanation of its assumptions.",
        "The discussion continues by identifying the parts of the problem and by checking what happens when an assumption changes.",
    )
    for domain, leads in source.items():
        rows = []
        for i,lead in enumerate(leads):
            for ending in (endings if split == "train" else PROBE_TAILS):
                body = lead + " " + ending
                ids = tokenizer.encode(body, add_special_tokens=False).ids
                if ids and tuple(ids) not in rows and 0 not in ids:
                    rows.append(tuple(ids))
        yield domain, rows


def legacy_file(path, limit=None):
    if path is None:
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for i,line in enumerate(source) if limit is None or i<limit]


def from_legacy(row):
    return Example(row["family_id"],row["category"],row["id"],row["question"],row["answer"],None,row["answer"],
                   "literal",tuple(item["text"] for item in row.get("evidence", ())),
                   tuple(row.get("history", ())), prompt_mode=row.get("mode"))
