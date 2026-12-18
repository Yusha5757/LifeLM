"""Versioned, objective metrics used by the frozen selection rule."""
from collections import Counter
from fractions import Fraction
import json
import math
import re

VERSION = 1


def normalize(text):
    return " ".join(text.casefold().strip().rstrip(".!?").split())


def objective(text, reference, kind):
    if not text.strip():
        return False
    if kind == "literal":
        return text.strip() == reference
    if kind == "numeric":
        value = text.strip()
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+\s*/\s*[+-]?[0-9]+)", value):
            return False
        try:
            n = value.replace(" ", "")
            if "/" in n:
                num, den = n.split("/")
                return Fraction(int(num), int(den)) == Fraction(reference)
            return Fraction(n) == Fraction(reference)
        except (ValueError, ZeroDivisionError):
            return False
    if kind == "json":
        try:
            pairs = json.loads(text, object_pairs_hook=lambda items: items)
            return (isinstance(pairs, list) and len(pairs) == 1 and type(pairs[0]) is tuple
                    and pairs[0][0] == "count" and type(pairs[0][1]) is int and pairs[0][1] == int(reference))
        except (ValueError, TypeError, IndexError):
            return False
    if kind == "greeting":
        return normalize(text) in {reference, reference + " there", "hi", "hello", "good evening"}
    return normalize(text) == normalize(reference)


def ngram(ids, n):
    return list(zip(*(ids[offset:] for offset in range(n))))


def score(text, row, stop, tokenizer_ids, eos_event=None):
    expected, prompt, kind = row.get("answer"), row.get("prompt", ""), row.get("kind", "exact")
    normalized = normalize(text)
    repeats, distinct = {}, {}
    for n in range(1, 5):
        grams = ngram(tokenizer_ids, n)
        distinct[str(n)] = len(set(grams)) / len(grams) if grams else None
        repeats[str(n)] = 1 - distinct[str(n)] if grams else 0.0
    fragments = [normalize(part) for part in re.split(r"[.!?\n]+", text) if normalize(part)]
    loop = stop == "repetition" or (len(tokenizer_ids) >= 12 and repeats["4"] >= .35)
    echo = bool(normalized) and normalized == normalize(prompt)
    correctness = objective(text, expected, kind) if expected is not None else None
    valid = bool(normalized) and not loop and not echo and stop not in {"time_limit", "cancelled"}
    support = Counter(normalized.split())
    truth = Counter(normalize(expected).split()) if expected is not None else Counter()
    common = sum((support & truth).values())
    denominator = sum(support.values()) + sum(truth.values())
    failure = ("empty" if not normalized else "repetition" if loop else "prompt_copy" if echo else
               "censored" if stop in {"time_limit", "cancelled"} else
               ("wrong_" + row.get("task", kind)) if correctness is False else None)
    return {"version": VERSION, "objective_correct": correctness, "utility": int(correctness and valid) if correctness is not None else None,
            "normalized_exact": normalized == normalize(expected) if expected is not None else None,
            "token_f1": 2 * common / denominator if expected is not None and denominator else None,
            "valid": valid, "degenerate": loop, "echo": echo, "failure": failure, "empty": not normalized,
            "repeated_ngrams": repeats, "distinct_ngrams": distinct,
            "repeated_sentences": len(fragments) - len(set(fragments)),
            "natural_eos": eos_event == "natural", "forced_eos": eos_event == "forced",
            "output_tokens": len(tokenizer_ids), "output_bytes": len(text.encode())}


def prefix_tokens(tokenizer, prompt, continuation):
    # Match the common likelihood-harness boundary convention, including trailing spaces.
    stripped = prompt.rstrip()
    suffix = prompt[len(stripped):] + continuation
    p = tokenizer.encode(stripped, add_special_tokens=False).ids
    full = tokenizer.encode(stripped + suffix, add_special_tokens=False).ids
    if full[:len(p)] != p or not p or len(full) <= len(p):
        raise ValueError("Continuation does not have a verified token boundary")
    return p, full[len(p):]


def bpb(nll, byte_count):
    return nll / (math.log(2) * byte_count) if byte_count > 0 else None
