"""Build a campaign dataset with original replay and no corpus-derived token windows."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import struct
from urllib.parse import urlparse

from lifelm_posttrain_v1 import build_data as original
from lifelm_posttrain_v1.data import DOMAINS, dump_json, load_tokenizer, read_rows
from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, file_sha256, verify_sha256

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "artifacts_v02/posttrain_v1_20261210/data"
PRIOR_SHA = "b44b62bbb968d7641e25e8cbf548a94125613bbb6685a254d92e9c9c16d46926"
TRAIN_TOPICS = ("archive", "studio", "survey", "gallery", "workshop", "orchard", "theater", "depot")
HOLDOUT_TOPICS = ("observatory", "greenhouse", "museum", "laboratory", "library", "kiln")
CONTACT = re.compile(r"(?i)\b(?:[\w.%+-]+@[\w.-]+\.[a-z]{2,}|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[\w]{30,}|sk-(?:proj-)?[\w-]{25,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|/home/[^/\s]+/|(?<!\w)(?:\(\d{3}\)|\d{3})[- .]\d{3}[- .]\d{4}(?!\w)")


def row(family, i, split, category, question, answer, *, validator=None, passages=(), history=(), difficulty="basic",
        answerability=None):
    value = {"id": f"campaign-{family}-{i:04d}", "family_id": f"campaign-{family}", "split": split,
             "category": category, "question": question, "answer": str(answer), "separator": " ",
             "mode": "grounded" if passages else "chat" if history else "qa", "difficulty": difficulty,
             "provenance": "original procedural fixture authoring in the LifeLM project"}
    if validator:
        value["validator"] = validator
    if passages:
        value["evidence"] = [{"text": passage} for passage in passages]
    if history:
        value["history"] = list(history)
    if answerability:
        value["answerability"] = answerability
    return value


def generate_train():
    rng = random.Random(92517)
    for i in range(160):
        a, b, c, d = rng.sample(range(4, 76), 4)
        place = TRAIN_TOPICS[i % len(TRAIN_TOPICS)]
        nums = [a, b, c, d]
        cost = a * b - c
        full, rem = divmod(a * b, c)
        assert cost + c == a * b and full * c + rem == a * b
        yield row("inventory-damage", i, "train", "mathematics",
                  f"A {place} receives {a} cartons with {b} sheets each and discards {c} damaged sheets. Show the calculation and report the usable number.",
                  f"Start with {a} × {b} = {a*b} sheets. After discarding {c}, there are {cost} usable sheets.",
                  difficulty="compositional")
        yield row("inventory-label-packing", i, "train", "mathematics",
                  f"Each of {a} drawers contains {b} labels. Bundle all labels into sets of {c}. How many complete sets and unused labels are there?",
                  f"There are {a*b} labels. Dividing by {c} gives {full} complete sets and {rem} unused labels.",
                  difficulty="compositional")
        yield row("tensor-count-threshold", i, "train", "ml",
                  f"An activation vector is {nums}. A mask selects each entry strictly greater than {b}. Give the count and state which entries qualify.",
                  f"{sum(n > b for n in nums)} entries qualify. The selected values in order are {[n for n in nums if n > b]}.")
        prediction = max(a, b, c)
        yield row("classifier-confidence-index", i, "train", "ml",
                  f"Three classes have unnormalized scores [{a}, {b}, {c}]. Which class would greedy classification choose? Use zero-based numbering and explain.",
                  f"Class {[a,b,c].index(prediction)} has the highest score, {prediction}, so it is selected.")
        fmt = {"bins": [a, b, c], "held": d}
        encoded = json.dumps(fmt, separators=(",", ":"))
        assert json.loads(encoded) == fmt
        yield row("json-inventory-array", i, "train", "instruction",
                  f"Bins held {a}, {b} and {c} items in that order. The reserved count was {d}. Return a JSON object with array bins and integer held, without extra text.",
                  encoded, validator="json")
        yield row("format-three-col-csv", i, "train", "instruction",
                  f"At the {place}, reject count {c}, accepted count {a}, and pending count {b} were recorded. Give accepted,pending,rejected as one comma-separated row of numbers.",
                  f"{a},{b},{c}", validator="literal")
        yield row("temporal-math-description", i, "train", "english",
                  f"The {place} recorded {a} visitors before the display opened and then {b} more after opening. Describe the before-opening figure in one sentence.",
                  f"The {place} recorded {a} visitors before the display opened.")
        status = i % 2 == 0
        passages = [f"Record {a} at the {place} tracks a blue tray with a mass of {b} grams.",
                    f"Its replacement is recorded under record {c}."
                    + (f" The replacement mass is {d} grams." if status else " The replacement paperwork is filed.")]
        rng.shuffle(passages)
        yield row("replacement-mass-missing", i, "train", "grounded",
                  f"Using the notes, report the mass of the replacement for record {a}, or say what information is missing.",
                  f"The replacement mass is {d} grams." if status else "The replacement mass is not stated in the notes.",
                  passages=passages, answerability="answerable" if status else "unanswerable")
        key = i % 2
        passages = [f"A {place} rule sends crates under {a} units to the inner area and other crates to the outer area.",
                    f"The new crate has {a - 1 if key else a} units of capacity.", f"The old crate held {b} tools."]
        rng.shuffle(passages)
        yield row("rule-capacity-boundary", i, "train", "grounded",
                  f"Where does the new crate belong under the {place} rule?", "Inner area." if key else "Outer area.",
                  passages=passages, validator="literal")
        yield row("chat-pending-confirm", i, "train", "conversation", "Which volume will you send first?",
                  f"I'll send volume {a} first.",
                  history=[(f"Send volume {a} first and wait for my confirmation before sending volume {b}.", "Understood.")])
        # Broad factual explanation answers are kept short enough to judge answer completeness.
        concept, need, explain = (
            ("feature leakage", "future outcome", "A feature that includes the future outcome gives the model information unavailable at prediction time."),
            ("an unbiased validation split", "a separate split", "A separate split measures performance on examples that did not update the model."),
            ("a residual connection", "an identity path", "An identity path adds the layer input to its transformed output and permits information to flow across layers."),
            ("a squared error", "square each difference", "Square each prediction minus target difference. This removes its sign and gives larger errors more weight."),
        )[i % 4]
        if i < 24:
            yield row("ml-principle-applied", i, "train", "ml",
                      f"In a {place} modeling project, explain {concept} and relate the answer to {need}.", explain)


def generate_monitor():
    rng = random.Random(313071)
    for i in range(12):
        a, b, c = rng.sample(range(4, 19), 3)
        place = HOLDOUT_TOPICS[i % len(HOLDOUT_TOPICS)]
        status = i % 2 == 0
        yield row("eval-floor-area", i, "monitor", "mathematics",
                  f"A rectangular {place} annex has sides {a} and {b} meters. Give its area in square meters using digits only.",
                  a*b, validator="integer")
        yield row("eval-rectangular-perimeter", i, "monitor", "mathematics",
                  f"A rectangular cart measures {a} by {b} centimeters. How many centimeters around the edge? Answer with digits only.",
                  2*(a+b), validator="integer")
        yield row("eval-lowest-score-index", i, "monitor", "ml",
                  f"Classes 0, 1 and 2 incur costs {a}, {b} and {c}. To minimize cost, which class should be selected? Return its index only.",
                  [a,b,c].index(min(a,b,c)), validator="integer")
        yield row("eval-regression-loss-type", i, "monitor", "ml",
                  f"A researcher squares the error of each prediction and averages across {a} examples in trial {211+i}. Name the loss in words.",
                  "mean squared error", validator="words")
        val = [c, a, b]
        yield row("eval-json-vector", i, "monitor", "instruction",
                  f"Produce only a JSON array with {c} first, {a} second and {b} third.", json.dumps(val), validator="json")
        yield row("eval-number-tags", i, "monitor", "instruction",
                  f"Write exactly [{a}] followed by a plus sign and then [{b}], with no spaces.",
                  f"[{a}]+[{b}]", validator="literal")
        passages = [f"The {place} trial used {a} grams of powder before refilling.", f"It consumed {b} grams after refilling."]
        rng.shuffle(passages)
        yield row("eval-ground-material-total", i, "monitor", "grounded",
                  f"How many grams of powder were consumed altogether by the {place} trial? Report digits only.",
                  a+b, validator="integer", passages=passages, answerability="answerable")
        passages = [f"Sensor {a} is due for an inspection in {b} days.",
                    f"Sensor {a} has passed its seal check." if status else f"The spare sensor {c} passed its seal check."]
        rng.shuffle(passages)
        yield row("eval-ground-sensor-check", i, "monitor", "grounded",
                  f"Did sensor {a} pass its seal check? Reply yes if supported or unknown if the evidence omits it.",
                  "yes" if status else "unknown", validator="words", passages=passages,
                  answerability="answerable" if status else "unanswerable")
        yield row("eval-conversation-quantity", i, "monitor", "conversation",
                  "How many cards did I request? Return digits only.", a, validator="integer",
                  history=[(f"Please set aside {a} cards and {b} envelopes.", "I have noted the quantities.")])
        yield row("eval-English-chronology", i, "monitor", "english",
                  f"The technician packed crate {a} after crate {b}, but before crate {c}. Which crate was packed last? Give digits only.",
                  c, validator="integer")


def anchor_article(domain, i, start):
    """Project-authored prose only. Held-out articles use separate topic templates."""
    rng = random.Random((541 if start else 2203) + 3241 * i)
    a, b, c = rng.sample(range(8, 210), 3)
    place = (TRAIN_TOPICS if start else HOLDOUT_TOPICS)[i % (len(TRAIN_TOPICS) if start else len(HOLDOUT_TOPICS))]
    variant = i % 4
    if domain == "math":
        first = [
            f"The {place} worksheet compares {a} groups of {b} objects with {c} extra objects.",
            f"A {place} records widths of {a}, {b} and {c} units in a series of diagrams.",
            f"A group of {a+b} workers includes {a} assigned to the first shift and {b} to the second.",
            f"The first container holds {a} items, another holds {b}, and the difference is {abs(a-b)}.",
        ][variant]
        middle = [
            f"The grouped quantity is {a*b}. If the worksheet asks for a combined total, add the separate count to obtain {a*b+c}.",
            f"The combined length is {a+b+c}. This sum measures length, so multiplying all three widths would give units of a different dimension.",
            f"The first shift's fraction of the group is {a}/{a+b}. The denominator is the number of workers in both shifts.",
            f"Subtract the smaller count from the larger count to obtain a nonnegative difference. The operation does not tell us the combined quantity.",
        ][variant]
        middle = middle if start else f"The arithmetic follows from the quantity being requested. {middle}"
        return f"{first} {middle} Write a symbolic expression before replacing the symbols with counts. Label the result with the units implied by the problem. A useful check is to ask whether reversing the operation restores the relevant inputs. An exact answer is most useful when the explanation also makes each step easy to verify."
    if domain == "ml":
        first, second = [
            ("A regression experiment records a vector of forecasts and a matching vector of observed values.",
             "A residual is the difference between one forecast and the corresponding observation. The mean absolute error averages the sizes of these residuals."),
            ("A linear layer combines one group of input coordinates into a different set of coordinates.",
             "Each output coordinate has its own weights. A bias can shift the output even when every input is zero."),
            ("A feature pipeline stores training observations separately from its reserved performance sample.",
             "Transformations estimated from observations must be fit on the training split. The saved transformation can then be applied unchanged to the reserved examples."),
            ("An attention calculation compares a query vector with a collection of key vectors.",
             "The similarities affect the weight assigned to each corresponding value. The weighted values are combined into a new output vector."),
        ][variant]
        if not start:
            first = ("A small validation study examines how a model computes its result. "
                     "Its measurement protocol records which observations were visible during training and evaluation.")
        return (f"{first} In a simulation at the {place}, the analyst stored {a} training observations and {b} reserved observations. "
                f"{second} A run log should identify the split, loss definition, and units used. "
                "Comparing experiments requires the same decision rule and an understanding of where the inputs and labels came from. "
                "A lower loss can change a ranking even when two models agree on a particular example.")
    scene = [
        f"The {place} opened early, so a worker arranged {a} folders before the visitors entered.",
        f"The caretaker at the {place} recorded {b} boxes in the morning and moved them later that day.",
        f"A team prepared {c} numbered cards for a small exhibit in the {place}.",
        f"The {place} kept a paper record of {a+b} objects after closing the main room.",
    ][variant]
    tail = ("The first note described the original arrangement. The second described a later change. "
            "A careful summary preserves the order of events and states which information came from each note.")
    if not start:
        tail = ("A separate observer wrote a short account of the work. The account used clear subjects and precise "
                "verbs so a reader could tell who moved each object and which action occurred first.")
    return (f"{scene} The notes covered the objects, their positions, and the time of each change. {tail} "
            "The writer checked for consistency before sending a copy to the coordinator. "
            "Readers asked for clarification when the record did not settle a detail, and the notes were reviewed again that afternoon.")


def authored_anchors(out, tokenizer):
    files, seen = {}, set()
    for split, count in (("train", 1024), ("monitor", 40)):
        for domain in DOMAINS:
            name = f"replay_{split}_{domain}.bin"
            path = out / name
            with path.open("xb") as stream:
                written = 0
                for i in range(count * 4):
                    text = anchor_article(domain, i, split == "train")
                    ids = tokenizer.encode(text).ids
                    if CONTACT.search(text) or not ids or 0 in ids:
                        raise ValueError("Unsafe authored replay text")
                    if len(ids) < 97:
                        continue
                    offset = i % (len(ids) - 96)
                    raw = struct.pack("<97H", *ids[offset:offset + 97])
                    if raw in seen:
                        continue
                    seen.add(raw)
                    stream.write(raw)
                    written += 1
                    if written == count:
                        break
                if written != count:
                    raise ValueError(f"Insufficient authored replay diversity for {name}: {written}")
            files[name] = {"sha256": file_sha256(path), "windows": count, "targets_per_window": 96,
                           "targets": count * 96, "source": "project-authored prose only", "split": split}
    return files


def check_rows(rows, split):
    if any(r["split"] != split for r in rows) or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Duplicate row ID or split mismatch")
    result, rejected, refs = [], [], Counter()
    for r in rows:
        provenance = r["provenance"]
        if isinstance(provenance, dict):
            if not provenance["kind"].startswith("original_") or not provenance.get("material_use"):
                raise ValueError(f"Unreviewed source class: {r['id']}")
            if provenance.get("source_url"):
                refs[urlparse(provenance["source_url"]).hostname] += 1
        elif provenance not in ("original local deterministic fixture",
                               "original procedural fixture authoring in the LifeLM project"):
            raise ValueError(f"Unknown authorship receipt: {r['id']}")
        if CONTACT.search(dump_json(r)):
            rejected.append(r["id"])
            continue
        result.append(r)
    return result, rejected, refs


def build(out):
    verify_sha256(PRIOR / "manifest.json", PRIOR_SHA)
    prior = json.loads((PRIOR / "manifest.json").read_text())
    tok = load_tokenizer(original.TOKENIZER)
    reused = original.verified_path(PRIOR, "mixed26600.jsonl", prior)
    legacy, old_excluded, refs = check_rows(read_rows(reused), "train")
    raw_new, excluded_new, _ = check_rows(list(generate_train()), "train")
    key = lambda r: original.prompt_key(r)
    seen_train = {key(r) for r in legacy}
    new, duplicate = [], []
    for entry in raw_new:
        if key(entry) in seen_train:
            duplicate.append(entry["id"])
        else:
            seen_train.add(key(entry))
            new.append(entry)
    monitor, excluded_monitor, _ = check_rows(list(generate_monitor()), "monitor")
    if excluded_new or excluded_monitor or {key(r) for r in monitor} & seen_train:
        raise ValueError("A new authored dataset failed privacy or overlap validation")
    if {x["family_id"] for x in monitor} & {x["family_id"] for x in [*legacy, *new]}:
        raise ValueError("Adaptive monitoring families overlap training")
    if len({key(r) for r in monitor}) != len(monitor):
        raise ValueError("Duplicate monitor prompts")
    registry_path = original.FREEZE / "family_registry.json"
    verify_sha256(original.FREEZE / "manifest.json", original.FREEZE_SHA)
    freeze = json.loads((original.FREEZE / "manifest.json").read_text())
    verify_sha256(registry_path, freeze["artifact_sha256"]["family_registry.json"])
    registry = json.loads(registry_path.read_text())
    dev_path = ROOT / registry["source"]
    verify_sha256(dev_path, registry["source_sha256"])
    val_path = original.LEGACY / "sft_validation.jsonl"
    old_manifest = original.load_manifest(original.LEGACY / "dataset_manifest.json", original.LEGACY_SHA)
    original.verified_path(original.LEGACY, val_path.name, old_manifest)
    protected = read_rows(dev_path) + read_rows(val_path)
    overlap = original.overlap_check(new + monitor, protected)
    # Whole families stay outside adaptation. Record high similarities as evidence for deliberate transfer.
    transfer_audit = original.overlap_check(new, monitor)
    out.mkdir(parents=True, exist_ok=False)
    screen = random.Random(9513).sample(legacy, 6400) + new
    focus = new + random.Random(1994).sample(legacy, 3200)
    family_counts = Counter()
    adaptive, confirmation = [], []
    for item in monitor:
        key = item["family_id"]
        family_counts[key] += 1
        if family_counts[key] <= 4:
            adaptive.append(item)
        else:
            confirmation.append({**item, "split": "confirmation"})
    named = {"screen.jsonl": screen, "campaign.jsonl": legacy + new, "focus.jsonl": focus,
             "monitor.jsonl": adaptive, "confirmation.jsonl": confirmation}
    files = {name: original.write_rows(out, name, rows, tok) for name, rows in named.items()}
    files.update(authored_anchors(out, tok))
    manifest = {"schema": 1, "version": "lifelm-autonomous-campaign-data-v1",
                "tokenizer_sha256": TOKENIZER_SHA256, "source_manifest_sha256": PRIOR_SHA,
                "files": files, "source_reference_hosts": dict(refs),
                "contact_pattern_exclusions": old_excluded, "new_duplicate_prompt_exclusions": duplicate,
                "overlap_frozen": overlap, "overlap_adaptive": transfer_audit,
                "privacy": {"raw_pretraining_streams_included": False, "sealed_evaluation_included": False,
                            "replay_source": "original project-authored prose",
                            "upload_scope": "user-managed private Kaggle input only"},
                "limitations": ["Authored replay monitoring is a proxy, not original-corpus retention.",
                                "Pattern screening is not a proof of absence of arbitrary personal information.",
                                "Synthetic variation within a family uses shared wording."]}
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(path, file_sha256(path), {name: len(rows) for name, rows in named.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
