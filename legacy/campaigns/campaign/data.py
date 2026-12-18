"""Frozen, original evaluation material with disjoint selection and confirmation prompts."""
from collections import Counter
from fractions import Fraction
import json
import random

from .assets import ROOT, sha, stable_id

PANEL_SEEDS = {"development": 827341, "validation": 739273, "confirmation": 982577, "robustness": 183337}
FEW_SHOT = (("What color is the sky on a clear day?", "blue"), ("What is 4 plus 4?", "8"))
TASKS = ("integer", "fraction", "decimal", "percent", "sequence", "pattern", "copy", "lookup",
         "extraction", "missing", "conflict", "definition", "multiple_choice", "format",
         "reference", "continuation", "greeting")
KNOWLEDGE = {
    "development": [
        ("A model has low training error and high error on unseen examples. A: overfitting. B: normalization. C: tokenization.", "A"),
        ("Which method partitions data into folds? A: dropout. B: cross-validation. C: stemming.", "B"),
        ("Which layer commonly normalizes a Transformer residual stream? A: pooling. B: sigmoid. C: RMSNorm.", "C"),
    ],
    "validation": [
        ("Which optimizer uses estimates of first and second gradient moments? A: Adam. B: plain SGD. C: beam search.", "A"),
        ("Which metric measures squared regression errors? A: recall. B: MSE. C: BLEU.", "B"),
    ],
    "confirmation": [
        ("Choose the operation that prevents future-token access in autoregressive self-attention. A: dropout; B: stemming; C: causal masking.", "C"),
        ("Choose the objective that predicts the following symbol from its prefix. A: next-token prediction; B: image segmentation; C: pooling.", "A"),
        ("Choose the statistic affected strongly by very large outliers. A: median; B: arithmetic mean; C: minimum absolute deviation.", "B"),
    ],
}
COMMON_TEXT = (
    "At dawn, the harbor crew checked the mooring lines before moving the empty ferry.",
    "A thermometer measures temperature. It does not directly measure the amount of heat stored in an object.",
    "The clerk put three blue folders on the top shelf and left the green folder beside the window.",
    "The learner compared two strategies on a fresh set of examples and recorded both their errors.",
    "After two rainy afternoons, small pools of water remained in the shaded gaps between the bricks.",
    "A sequence of numbers can follow a rule. A finite prefix can fit more than one rule.",
)
GOLDEN_TEXT = ("A quiet afternoon by the river.", "Question: What is two plus two?\nAnswer:",
               "User: The red folder is on the desk. Where is the red folder?\nAssistant:",
               "The next words in this short passage are deliberately left open.")


def panel(split, count):
    rng = random.Random(PANEL_SEEDS[split])
    confirmation = split == "confirmation"
    validation = split == "validation"
    out = []
    for index in range(count):
        task = TASKS[index % len(TASKS)]
        cycle = index // len(TASKS)
        level = cycle % 4
        a = rng.randrange(2, 10 ** (1 + level))
        b = rng.randrange(2, 6 + 9 * level)
        code = ("CED" if confirmation else "LIM" if validation else "INK") + str(rng.randrange(100_000, 999_999))
        entity = ("corridor" if confirmation else "warehouse" if validation else "instrument") + f" {cycle + 1}"
        kind = "exact"
        if task == "integer":
            prompt, answer = ((f"A box contains {a} clips. Someone removes {b} clips. Give the signed number left.", a - b)
                              if confirmation else (f"Compute {a} + {b}. Return the number only.", a + b))
            kind = "numeric"
        elif task == "fraction":
            prompt, answer = ((f"Reduce the ratio {a * b}:{b * b} to a single fraction.", Fraction(a, b))
                              if confirmation else (f"Add {a}/{b} and 1/{b}.", Fraction(a + 1, b)))
            kind = "numeric"
        elif task == "decimal":
            prompt, answer = ((f"A length of {a}.75 cm loses 0.50 cm. Write the new measurement as a decimal.", f"{a}.25")
                              if confirmation else (f"Evaluate {a}.25 + 0.50.", f"{a}.75"))
            kind = "numeric"
        elif task == "percent":
            prompt, answer = ((f"Only one half of {2*a} seats are occupied. How many seats are occupied?", a)
                              if confirmation else (f"What is 25 percent of {4*a}?", a))
            kind = "numeric"
        elif task == "sequence":
            step = b if confirmation else -b
            seq = [a + step * n for n in range(5)]
            prompt = (f"Give the number immediately after {', '.join(map(str, seq))} if the constant difference continues."
                      if confirmation else f"Complete this arithmetic progression with a single number: {', '.join(map(str, seq))},")
            answer, kind = a + 5 * step, "numeric"
        elif task == "pattern":
            prompt, answer = ((f"The tiles alternate fern and gold. After fern gold fern gold, name the next tile.", "fern")
                              if confirmation else ("Repeat the cycle sun rain snow. What follows sun rain snow sun rain?", "snow"))
        elif task == "copy":
            prompt = (f"Transcribe the ledger mark between brackets. [{code}]" if confirmation
                      else f"Copy this identifier exactly, with no extra words: {code}")
            answer, kind = code, "literal"
        elif task in {"lookup", "extraction", "missing", "conflict", "reference"}:
            distractors = " ".join(f"Record {n}: tag Z{rng.randrange(100000, 999999)}." for n in range(level))
            if task == "missing":
                prompt, answer = ((f"The inventory lists {entity} and its color violet. Give the serial number, or unknown if absent.", "unknown")
                                  if confirmation else (f"The registry says {entity} has owner Ren. Its tag is unlisted. Return its tag or unknown.", "unknown"))
            elif task == "conflict":
                prompt, answer = ((f"Two equally authoritative logs assign {entity} different keys, {code} and Z9999. If they disagree, write conflict.", "conflict")
                                  if confirmation else (f"{entity} has conflicting serial values {code} and Z0001. If incompatible, answer conflict.", "conflict"))
            elif task == "reference":
                prompt, answer = ((f"First turn: {entity} is called {code}. Clarification: refer to the same object. Which name did I use?", code)
                                  if confirmation else (f"User: Remember the tag for {entity} is {code}.\nAssistant: OK.\nUser: What tag did I give it?", code))
            elif confirmation:
                prompt, answer = (f"Archive entry [{entity} | access {code} | open]. {distractors} Transcribe the access field.", code)
            else:
                prompt, answer = (f"{distractors} Item {entity}: tag {code}. What is the tag for {entity}?", code)
        elif task == "definition":
            prompt, answer = (("Give the term for a matrix with identical row and column counts.", "square matrix")
                              if confirmation else ("What term describes the rate of correct predictions among predicted positives?", "precision"))
        elif task == "multiple_choice":
            statement, answer = KNOWLEDGE[split if split in KNOWLEDGE else "development"][cycle % len(KNOWLEDGE.get(split, KNOWLEDGE["development"]))]
            prompt = statement + (" Select a letter." if confirmation else " Reply with A, B, or C only.")
        elif task == "format":
            prompt = (f'Express entry {a} as a JSON object whose sole field is "count".' if confirmation
                      else f'Return only a JSON object with key "count" and integer {a}.')
            answer, kind = str(a), "json"
        elif task == "continuation":
            prompt, answer = (("Fill the final word: frozen water is called", "ice")
                              if confirmation else ("Complete the sentence with one word. A dog is a type of", "animal"))
        else:
            prompt, answer, kind = (("Good evening.", "good evening", "greeting")
                                    if confirmation else ("Hello!", "hello", "greeting"))
        # Authored cloze/knowledge items repeat by cycle. Keep one copy per split.
        if any(item["prompt"] == prompt for item in out):
            continue
        out.append({"id": f"{split}-{index:04d}", "prompt": prompt, "answer": str(answer),
                    "task": task, "template": f"{split}-{task}", "difficulty": level, "kind": kind})
    rng.shuffle(out)
    return out


def freeze(root=ROOT):
    panels = {name: panel(name, count) for name, count in
              (("development", 610), ("validation", 120), ("confirmation", 360), ("robustness", 204))}
    # Robustness may share templates with development. It uses held-out inputs and is diagnostic.
    seen = set()
    for split in ("confirmation", "development", "validation", "robustness"):
        panels[split] = [row for row in panels[split] if row["prompt"] not in seen]
        seen.update(row["prompt"] for row in panels[split])
    payload = {"panels": panels, "common_text": COMMON_TEXT, "golden_text": GOLDEN_TEXT,
               "few_shot_examples": FEW_SHOT, "split_seeds": PANEL_SEEDS}
    path = root / "frozen_panels.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    manifest = {"version": 1, "file": path.name, "sha256": sha(path),
                "origin": "Original synthetic and authored campaign material",
                "contamination": "Unknown for all checkpoints. No private or sealed corpus was opened.",
                "splits": {k: {"count": len(v), "seed": PANEL_SEEDS[k], "tasks": dict(Counter(r["task"] for r in v))}
                           for k, v in panels.items()},
                "dependence": "Synthetic template clusters. Development and validation can share task templates. Confirmation uses independently phrased authored templates with some shared task families.",
                "standard_benchmark_data": "External, optional, pinned per file and excluded from selection"}
    (root / "EVALUATION_DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read(root=ROOT):
    manifest = json.loads((root / "EVALUATION_DATA_MANIFEST.json").read_text())
    path = root / manifest["file"]
    if sha(path) != manifest["sha256"]:
        raise ValueError("Frozen evaluation panel failed authentication")
    return json.loads(path.read_text())


def context_ids(tokenizer, length, placement, marker="314159"):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    evidence = encode(f" The archive's access code is {marker}.")
    tail = encode("\nQuestion: What is the archive access code?\nAnswer:")
    distractor = encode(" Inventory entry audited and returned to the shelf.")
    fill = length - len(evidence) - len(tail)
    if fill < 0:
        raise ValueError("Context is too short for required evidence")
    junk = (distractor * (fill // len(distractor) + 1))[:fill]
    offset = int(fill * placement)
    return junk[:offset] + evidence + junk[offset:] + tail


def perturb(row, mode):
    base = row["prompt"]
    variants = {
        "case": base.swapcase(), "whitespace": "  " + base.replace(" ", "  ") + "  ",
        "punctuation": base.rstrip(".?!") + "?!", "distractor": "A note about paint was filed yesterday. " + base,
        "typo": base.replace("the ", "teh ", 1) if "the " in base else "Pleese respond. " + base,
        "instruction_after": base + "\nReply with the answer only.",
    }
    return row | {"id": f'{row["id"]}-{mode}', "pair_id": row["id"], "perturbation": mode, "prompt": variants[mode]}


if __name__ == "__main__":
    freeze()
