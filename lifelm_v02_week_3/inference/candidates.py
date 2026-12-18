import re
from collections import Counter

from lifelm_v02_week_3.inference.engine import generate_text


def generate_candidates(
    model,
    prompt_ids,
    tokenizer,
    num_candidates=3,
    seed=42,
    **generation_options
):

    if type(num_candidates) is not int or not 1 <= num_candidates <= 16:
        raise ValueError("Invalid candidate count")

    if type(seed) is not int or not 0 <= seed <= 2**64 - num_candidates:
        raise ValueError("Invalid candidate seed")

    candidates = []

    for index in range(num_candidates):

        candidate_seed = seed + index

        text, ids, reason = generate_text(
            model,
            prompt_ids,
            tokenizer,
            seed=candidate_seed,
            **generation_options
        )

        candidates.append({
            "text": text,
            "ids": ids,
            "reason": reason,
            "seed": candidate_seed
        })

    return candidates



def extract_integer_answer(candidate):

    if candidate["reason"] not in ("eos", "stop_sequence"):
        return None

    lines = candidate["text"].strip().splitlines()

    if not lines:
        return None

    match = re.fullmatch(
        r"Final answer:\s*([+-]?[0-9]{1,32})",
        lines[-1],
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    return int(match.group(1))



def vote_integer_answers(candidates):

    counts = Counter()

    for candidate in candidates:

        answer = extract_integer_answer(candidate)

        if answer is None:
            continue

        counts[answer] += 1

    if not counts:
        return None, {}

    winner = max(counts, key=counts.get)

    if counts[winner] * 2 <= len(candidates):
        return None, dict(counts)

    return winner, dict(counts)


def select_best_candidate(candidates, verifier):

    if not callable(verifier):
        raise ValueError("Invalid verifier")

    for candidate in candidates:

        answer = extract_integer_answer(candidate)

        if answer is None:
            continue

        if verifier(answer):
            return candidate

    return None

def assess_candidate(text, ids, reason, question="", structure="none"):
    """Transparent quality proxies and retry reasons."""
    import json
    from lifelm_v02_week_3.inference.stopping import (
        detect_generation_stop, detect_sentence_boundary, repeated_ngram_rate, repeated_sentences,
    )

    rate = repeated_ngram_rate(ids)
    sentence_repeats = repeated_sentences(text)
    role_echo = detect_generation_stop(text, role_stopping=True)[1] is not None
    reasons = []
    if not text.strip():
        reasons.append("empty")
    if reason == "repetition" or rate is not None and rate >= 0.30:
        reasons.append("token_repetition")
    if sentence_repeats >= 2:
        reasons.append("repeated_sentences")
    if role_echo:
        reasons.append("role_continuation")
    structural_validity = None
    if structure == "json_object":
        try:
            structural_validity = isinstance(json.loads(text), dict)
        except (ValueError, RecursionError):
            structural_validity = False
        if not structural_validity:
            reasons.append("invalid_json_object")
    complete = (reason in {"eos", "sentence_boundary", "stop_sequence", "stop_token"}
                and (detect_sentence_boundary(text) or structural_validity is True))
    if not complete and text.strip():
        reasons.append("possible_incompleteness")
    query_terms = set(re.findall(r"[a-z0-9]{4,}", question.casefold()))
    answer_terms = set(re.findall(r"[a-z0-9]{4,}", text.casefold()))
    coverage = len(query_terms & answer_terms) / max(1, len(query_terms))
    return dict(repeat4=rate, repeated_sentences=sentence_repeats, reasons=reasons, complete_proxy=complete,
                relevance_proxy=coverage, structural_validity=structural_validity)


def rank_candidates(candidates):
    """Prefer fewer quality flags, then completeness, repetition, coverage and order."""
    def key(index):
        item = candidates[index]["quality"]
        return (len(item["reasons"]), not item["complete_proxy"], item["repeat4"] or 0,
                -item["relevance_proxy"], index)

    return min(range(len(candidates)), key=key)


def score_token_ids(model, prompt_ids, continuation_ids, length_penalty=1.0):
    """Score an explicitly defined sequence after a fixed prompt-token prefix."""
    import torch
    if (type(length_penalty) not in (int, float) or not 0 <= length_penalty <= 2
        or not prompt_ids or not continuation_ids or len(continuation_ids) > 256
        or len(prompt_ids) + len(continuation_ids) > model.config["context_length"]):
        raise ValueError("Invalid likelihood scoring request")
    ids = list(prompt_ids) + list(continuation_ids)
    if any(type(token) is not int or not 0 <= token < model.config["vocab_size"] for token in ids):
        raise ValueError("Invalid likelihood token ID")
    start = len(prompt_ids) - 1
    with torch.inference_mode():
        logits = model(torch.tensor([ids[:-1]], dtype=torch.long))[0, start:].float()
        targets = torch.tensor(continuation_ids, dtype=torch.long).unsqueeze(-1)
        values = logits.log_softmax(-1).gather(-1, targets).flatten().tolist()
    total = sum(values)
    return {"candidate_ids": list(continuation_ids), "target_positions": list(range(start + 1, len(ids))),
            "per_token_log_probabilities": values, "total_log_probability": total,
            "mean_log_probability": total / len(values), "normalized_score": total / len(values) ** length_penalty}


def score_continuations(model, tokenizer, prompt, continuations, length_penalty=1.0):
    """Score only candidates whose joined tokenization preserves the fixed prompt boundary."""
    if (not isinstance(prompt, str) or len(prompt) > 8192 or not isinstance(continuations, (list, tuple))
        or not 1 <= len(continuations) <= 8):
        raise ValueError("Invalid candidate collection")
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    rows = []
    for continuation in continuations:
        if not isinstance(continuation, str) or not continuation or len(continuation) > 2048:
            raise ValueError("Invalid continuation")
        joined = tokenizer.encode(prompt + continuation, add_special_tokens=False).ids
        if joined[:len(prefix)] != prefix:
            raise ValueError("Candidate changes prompt tokenization across the boundary")
        rows.append({"text": continuation, **score_token_ids(model, prefix, joined[len(prefix):], length_penalty)})
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["normalized_score"], i))
    return {"provenance": "native_conditional_likelihood", "prompt_ids": prefix, "candidates": rows, "ranking": order}
