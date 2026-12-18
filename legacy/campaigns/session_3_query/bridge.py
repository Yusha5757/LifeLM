"""Small verified counterfactual explanations and dialogue follow-through."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import random
import re

from lifelm_v02_week_3.inference.prompting import format_prompt


@dataclass(frozen=True)
class Outcome:
    observation: str
    answer: str
    decision: str
    reason: tuple[str, ...]


@dataclass(frozen=True)
class Family:
    kind: str
    name: str
    question: str
    left: Outcome
    right: Outcome


def M(name, question, left, right):
    return Family("ml", name, question, Outcome(*left), Outcome(*right))


def C(name, question, left, right):
    return Family("conversation", name, question, Outcome(*left), Outcome(*right))


TRAIN = (
    M("fitting", "How would you diagnose {name}?",
      ("training errors are low but errors on new data are high", "This looks like overfitting because it performs worse on new data.", "overfitting", ("new data", "unseen")),
      ("even training errors are consistently high", "This looks like underfitting because it cannot fit the training data well.", "underfitting", ("training data", "training error"))),
    M("layer", "Which activation property matters for {name}?",
      ("needs negative values to become zero with positive values unchanged", "ReLU fits because it clips negative inputs to zero.", "relu", ("negative inputs", "negative values")),
      ("needs an output between zero and one for any real input", "A sigmoid fits because it maps inputs between zero and one.", "sigmoid", ("zero and one", "between 0 and 1"))),
    M("averaging", "Which metric should we report for {name}?",
      ("needs equal weight for each class regardless of how common it is", "Use macro averaging because it gives each class equal weight.", "macro", ("equal weight", "each class")),
      ("needs equal weight for each individual example across all classes", "Use micro averaging because it pools decisions across classes.", "micro", ("pools", "across classes"))),
    M("gradient", "What should the operator of {name} change?",
      ("the parameters jump back and forth after large steps", "Reduce the learning rate because the steps are overshooting.", "reduce", ("overshooting", "too large")),
      ("stable tiny steps make progress unusually slow", "Increase the learning rate cautiously because the steps are too small.", "increase", ("too small", "tiny steps"))),
    M("split", "Which split is appropriate for {name}?",
      ("selects a hyperparameter before locking the model", "Use validation data because hyperparameter selection is still in progress.", "validation", ("hyperparameter", "model selection")),
      ("requires one final estimate after all choices are frozen", "Use the test set because the final estimate should be independent of model selection.", "test set", ("independent", "final estimate"))),
    M("features", "How should we encode the feature in {name}?",
      ("the categories have no inherent order", "Use one-hot encoding because the categories have no intrinsic order.", "one-hot", ("no intrinsic order", "no inherent order", "unordered")),
      ("the labels are clearly ordered from low to high", "Ordinal encoding can preserve the order from low to high.", "ordinal", ("preserve the order", "low to high"))),
    C("communication", "What should I arrange for {name}?",
      ("asks for a written message to read after a shift", "I'll send an email so it can be read after the shift.", "email", ("after the shift", "read later")),
      ("asks to speak live so they can ask questions immediately", "I'll arrange a call so we can handle questions in real time.", "call", ("real time", "immediately"))),
    C("editing", "How should I edit the note for {name}?",
      ("wants a shorter note for a small screen", "I'll make it shorter so it fits comfortably on the small screen.", "shorter", ("small screen", "less space")),
      ("wants more detail for a new teammate", "I'll expand it so the new teammate has the context they need.", "expand", ("new teammate", "more context"))),
    C("meeting", "How should I reply to {name} about the meeting?",
      ("cannot make the old time and asks to meet after lunch", "Let's move the meeting to the afternoon, after lunch.", "afternoon", ("after lunch",)),
      ("must leave at noon and asks to meet before lunch", "Let's schedule it for the morning, before lunch.", "morning", ("before lunch",))),
    C("package", "What's the right next step for {name}?",
      ("asked us to wait until someone confirms the destination", "I'll wait for confirmation before sending the package.", "wait", ("confirmation", "confirmed")),
      ("confirmed the destination and asked us to send it today", "I'll ship it today now that the destination is confirmed.", "ship", ("confirmed", "today"))),
    C("access", "How should I serve {name}'s request?",
      ("needs to read the material without using audio", "I'll provide a transcript so the material can be read.", "transcript", ("read", "without audio")),
      ("needs to listen without looking at a screen", "I'll provide an audio recording so they can listen.", "recording", ("listen", "without looking"))),
    C("records", "What does {name} need me to do?",
      ("asks to keep the existing document as a record of the decision", "I'll archive the document so there is a record of the decision.", "archive", ("record", "preserve")),
      ("asks me to fix the mistaken figure in the current document", "I'll revise the document to correct the mistaken figure.", "revise", ("mistaken figure", "correct the figure"))),
)

# A second authored realization of each training mechanism. It keeps the rule
# and label fixed while varying the setting, rationale wording and user request.
VARIANTS = {
    "fitting": ("its forecasts match historical examples but fail on a later period",
                "it misses clear relationships even in examples it was trained on",
                "Is anything going wrong with the fit for {name}?",
                "It might be overfitting. The forecast looks good in training but fails on unseen examples.",
                "It looks like underfitting. The model still makes large training errors."),
    "layer": ("should leave a positive feature unchanged and remove negative features",
              "needs a bounded score strictly inside the unit interval",
              "What activation would give {name} the described behavior?",
              "Use ReLU to zero out negative values and retain positive ones.",
              "Use a sigmoid to keep the score between 0 and 1."),
    "averaging": ("wants a rare class to influence the score just as much as a common class",
                  "wants to count all classification decisions together",
                  "Which averaging choice fits the reporting goal for {name}?",
                  "Macro averaging weights each class equally, even a rare class.",
                  "Micro averaging pools the decisions across classes before scoring."),
    "gradient": ("validation reveals unstable parameter jumps during optimization",
                 "optimization keeps making tiny, stable improvements long after warm-up",
                 "What learning-rate change would you try for {name}?",
                 "I'd reduce the rate. The current steps look too large.",
                 "Try a small increase. The current steps seem too small to make timely progress."),
    "split": ("is still comparing several regularization settings",
              "has frozen all choices and needs a clean performance estimate",
              "Which held-out data should {name} use at this point?",
              "Use validation data to compare hyperparameter settings.",
              "Use the test set for an independent final estimate."),
    "features": ("stores a color category with no ranking between colors",
                 "stores ratings in a clear sequence from low to high",
                 "What encoding respects the structure of {name}'s labels?",
                 "One-hot encoding is suitable for unordered categories.",
                 "Ordinal encoding reflects the progression from low to high."),
    "communication": ("cannot speak during a shift and asks to read the information later",
                      "is free now and wants a live conversation to resolve a question",
                      "How would you follow up with {name}?",
                      "I'll send an email you can read later.",
                      "Let's arrange a call to discuss it in real time."),
    "editing": ("only has space for a brief update in a compact interface",
                "has an audience unfamiliar with the project and asks for background",
                "What's your editing plan for {name}'s request?",
                "I'll make the update shorter so it takes up less space.",
                "I'll expand the note to give the audience more context."),
    "meeting": ("wants a slot after the lunch break",
                "must finish the conversation before the lunch break",
                "Offer {name} the requested time of day.",
                "How about an afternoon slot after lunch?",
                "Let's meet in the morning, before lunch."),
    "package": ("is unsure which address to use and asks us to hold the parcel for now",
                "verified the recipient's address and wants dispatch before today ends",
                "Confirm your plan for {name}'s parcel.",
                "I'll wait until the destination is confirmed.",
                "I'll ship the package today to the confirmed address."),
    "access": ("will be in a silent room and needs text for the lecture",
               "will have no screen and needs a version to listen to",
               "Which accessible version can you offer {name}?",
               "I'll send the transcript so you can read it without audio.",
               "I'll share an audio recording you can listen to without a screen."),
    "records": ("wants to preserve the note as a record instead of altering it",
                "wants a correction applied to a figure entered in error",
                "Respond to the document request from {name}.",
                "I'll archive the note to preserve a record.",
                "I'll revise the document and correct the figure."),
}

DEV = (
    M("alerts", "Which metric should I focus on for {name}, and why?",
      ("it catches most positives but flags many negatives", "Precision matters here because many flags are false alarms.", "precision", ("false alarms", "false positives", "flags are false")),
      ("it rarely raises a false alarm but misses many positives", "Recall matters here because the model misses many positives.", "recall", ("misses many positives", "missed positives", "false negatives"))),
    M("measurement", "Name a useful error measure for {name} and explain the choice.",
      ("wants a score that heavily penalizes occasional large errors", "Mean squared error penalizes large errors more heavily by squaring them.", "mean squared error", ("squar", "large errors")),
      ("wants each error to count in direct proportion to its magnitude", "Mean absolute error increases linearly with each error's magnitude.", "mean absolute error", ("linearly", "direct proportion"))),
    M("decoding", "Describe the decoding approach that suits {name}.",
      ("needs to choose the most likely next token on every step", "Use greedy decoding because it takes the highest-probability token at each step.", "greedy", ("highest", "most likely")),
      ("needs variation across repeated runs of the same sentence prompt", "Use sampling because drawing from the distribution can produce variation.", "sampling", ("distribution", "draw", "variation"))),
    C("lock", "How should I respond to {name}'s access message?",
      ("wants to keep working but the edit link no longer opens", "I'll send a fresh edit link so you can keep working.", "edit link", ("fresh", "new", "working")),
      ("only needs to check the document and should not change it", "I'll send a view-only link so you can check it without editing.", "view-only", ("without editing", "check", "read"))),
    C("turn", "What would you say back to {name}?",
      ("the instruction is missing the name of the file to summarize", "Which file would you like me to summarize?", "which file", ("summarize", "summary")),
      ("named the file but asks how long the summary should be", "Would you like a brief overview or a longer summary?", "overview", ("longer", "brief"))),
    C("materials", "Confirm the updated plan for {name}.",
      ("expects rain and asks us to cover the outdoor supplies", "I'll put a tarp over the supplies to keep them dry.", "tarp", ("dry", "rain")),
      ("says the supplies are already wet and requests airflow indoors", "I'll use a fan indoors to help dry the wet supplies.", "fan", ("dry", "airflow"))),
)

CONFIRM = (
    M("scaling", "Which preprocessing choice suits {name}, and why?",
      ("needs to center features by their mean and divide by their standard deviation", "Standardization centers features and scales them by standard deviation.", "standardization", ("standard deviation",)),
      ("needs to map the observed feature range into zero to one", "Min-max scaling maps the feature range to the target interval.", "min-max", ("range", "interval"))),
    M("learning", "Which learning setting fits {name}? Explain the clue.",
      ("contains inputs paired with their desired outputs", "Supervised learning fits because the inputs have labeled targets.", "supervised learning", ("labeled", "desired outputs", "targets")),
      ("contains only unlabeled inputs and aims to find structure", "Unsupervised learning fits because there are no target labels to learn from.", "unsupervised learning", ("no target", "unlabeled", "without labels"))),
    M("sequence", "Which mechanism should {name} use? Give a reason.",
      ("requires the next position to be unable to see future tokens", "Use a causal mask because it blocks attention to future tokens.", "causal mask", ("future tokens", "later positions")),
      ("needs ignored pad tokens to have no effect on valid positions", "Use a padding mask because it keeps pad tokens out of attention.", "padding mask", ("pad tokens", "ignore padding"))),
    C("meal", "What's your reply to {name} about lunch?",
      ("says peanuts are unsafe and asks about the meal ingredients", "I'll check for peanuts before suggesting a meal.", "peanuts", ("check", "ingredients")),
      ("asks to avoid animal products and wants a meal suggestion", "I'll look for a vegan meal since it avoids animal products.", "vegan", ("animal products", "plant")),
    ),
    C("visit", "What should I tell {name}?",
      ("says they arrived before opening and asks where to wait", "Please wait in the lobby until the office opens.", "lobby", ("opens", "opening")),
      ("says they are running late and asks how to notify the host", "Please text the host so they know you are running late.", "text", ("late", "delay"))),
    C("handoff", "Reply to {name} with the next action.",
      ("wants someone to approve the draft before it goes outside the team", "I'll ask for approval before sharing the draft externally.", "approval", ("before sharing", "externally")),
      ("approved the draft and asks to make it available to the whole team", "I'll share the approved draft with the team.", "share", ("with the team", "approved"))),
)

NAME_POOLS = {
    "train": "Mara Elise Rowan Levin Soren Nadia Mina Theo Samir Ellis Ewan Anya Talia Nora Jules Rafi".split(),
    "dev": "Inez Niko Orla Farah Kent Alma Bren Celia".split(),
    "confirm": "Daria Ilan Leda Luca Edda Elia Imani Hugo".split(),
}


def groups(split, repeats, production=False):
    families = {"train": TRAIN, "dev": DEV, "confirm": CONFIRM}[split]
    rng = random.Random({"train": 64139, "dev": 98771, "confirm": 14917}[split])
    result = []
    for family in families:
        pairs = list(combinations(NAME_POOLS[split], 2))
        rng.shuffle(pairs)
        for instance, names in enumerate(pairs[:repeats]):
            if rng.randrange(2):
                names = names[::-1]
            if production and split == "train" and instance % 2:
                obs_left, obs_right, ask, answer_left, answer_right = VARIANTS[family.name]
                alternatives = (Outcome(obs_left, answer_left, family.left.decision, family.left.reason),
                                Outcome(obs_right, answer_right, family.right.decision, family.right.reason))
            else:
                alternatives, ask = (family.left, family.right), family.question
            rows = []
            orders = ((0, instance % 2), (1, (instance // 2) % 2)) if split == "train" else tuple((a,b) for a in range(2) for b in range(2))
            for exchange, flip in orders:
                mapping = alternatives if exchange == 0 else alternatives[::-1]
                order = (0, 1) if flip == 0 else (1, 0)
                if production and split == "train" and family.kind == "conversation" and instance % 3 == 1:
                    notes = ["Here are the latest customer messages.", *
                             (f"From {names[i]}: The update is that the customer {mapping[i].observation}." for i in order)]
                else:
                    notes = [f"{names[i]} reports that {mapping[i].observation}." for i in order]
                for i in range(2):
                    right, wrong = mapping[i], mapping[1 - i]
                    question = ask.format(name=names[i])
                    if (instance + exchange) % 2 and split == "train":
                        passage = question + "\n" + " ".join(notes)
                    else:
                        passage = " ".join(notes) + "\n" + question
                    primary = passage
                    if split == "train" and instance % 3 == 0:
                        primary += " Answer briefly in natural language."
                    rows.append(dict(prompt=primary, answer=right.answer,
                                     control_prompt=passage + " Give your own short reply.",
                                     trace_prompt=passage + " State the relevant observation first, then reply.",
                                     trace_answer=f"Relevant observation: {names[i]} reports that {right.observation}.\n{right.answer}",
                                     decision=right.decision, competing=wrong.decision, reason=list(right.reason),
                                     family=family.name, kind=family.kind, group_id=f"{split}-{family.name}-{instance}",
                                     query=names[i], assignment_swap=bool(exchange)))
            result.append(rows)
    rng.shuffle(result)
    return result


def tight(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def phrase(text, value):
    return f" {tight(value)} " in f" {tight(text)} "


def grade_generated(text, stop, row):
    decision = phrase(text, row["decision"]) and not phrase(text, row["competing"])
    reason = any(tight(key) in tight(text) for key in row["reason"])
    trimmed = text.strip()
    return {"decision": decision, "reason": reason, "usable_proxy": bool(
        decision and reason and stop == "eos" and 4 <= len(trimmed.split()) <= 45
        and "relevant observation:" not in trimmed.casefold())}


def prepare(tokenizer, production=False):
    data = {split: groups(split, count, production) for split, count in (("train", 32), ("dev", 4), ("confirm", 4))}
    lived = set()
    result = {}
    for split, panels in data.items():
        lengths = defaultdict(int)
        hashes = set()
        for panel in panels:
            assert len(panel) == (4 if split == "train" else 8) and len({row["answer"] for row in panel}) == 2
            assert all(grade_generated(row["answer"], "eos", row)["usable_proxy"] for row in panel), panel[0]["family"]
            for row in panel:
                key = sha256(tight(row["prompt"]).encode()).hexdigest()
                assert key not in hashes and key not in lived
                hashes.add(key)
                for field, target in (("prompt", "answer"), ("control_prompt", "answer"), ("trace_prompt", "trace_answer")):
                    prefix = format_prompt(row[field], "qa")
                    ids = tokenizer.encode(prefix).ids
                    full = tokenizer.encode(prefix + " " + row[target]).ids
                    assert full[:len(ids)] == ids and len(full) > len(ids) and 0 not in full
                    lengths[field + "_targets"] += len(full) - len(ids)
                    lengths[field + "_input"] += len(full)
        lived.update(hashes)
        result[split] = {"groups": len(panels), "rows": len(hashes), **lengths}
    data["audit"] = result
    return data
