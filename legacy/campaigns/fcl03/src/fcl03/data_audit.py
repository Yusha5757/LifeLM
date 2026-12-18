"""Token-level separation and prepared row checks."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

from .curation import norm_text
from .serialization import encode_at_boundary


def prompt_keys(tokenizer, prompt):
    """Index the rendered prompt and the current user text across role formats."""
    prompt = prompt.strip()
    body = prompt.removesuffix("\nAssistant:").removesuffix("\nAnswer:")
    current = body.rsplit("\nUser: ", 1)[-1]
    current = current.removeprefix("User: ").removeprefix("Question: ")
    # Also index contextual questions by their passage-independent question.
    question = current.rsplit("\nQuestion: ", 1)[-1]
    normalized = {norm_text(text) for text in (prompt, current, question)}
    exact = {hashlib.sha256(text.encode()).digest() for text in normalized if text}
    prefixes = set()
    for text in normalized:
        ids = tokenizer.encode(text).ids
        if len(ids) >= 12:
            prefixes.add(tuple(ids[:12]))
    return exact, prefixes


def overlap_counts(index, candidate):
    return {key: len(index[key] & candidate[key]) for key in index}


def verify_disjoint(index, candidate):
    overlap = overlap_counts(index, candidate)
    if any(overlap.values()):
        raise ValueError(f"Evaluation overlap: {overlap}")


def audit_pack(pack, tokenizer, *, start_row=0):
    errors = Counter()
    sources = Counter()
    capabilities = Counter()
    documents = set()
    openings = Counter()
    pairs = Counter()
    dialogue_fingerprints = Counter()
    source_documents = set()
    source_groups = Counter()
    concepts = Counter()
    unique_answers = set()
    unique_answer_capability = Counter()
    unique_answer_source = Counter()
    conversational_turns = defaultdict(set)
    traced_conversational = set()
    grounded_titles = set()

    observed = []
    index = {key: set() for key in ("exact", "prefix12", "doc", "pair")}
    for i, meta in enumerate(pack.meta_lines()):
        if i < start_row:
            continue
        ids, boundary = pack.sequence_and_boundary(i)
        ids = ids.tolist()
        prompt = tokenizer.decode(ids[:boundary])
        answer = tokenizer.decode(ids[boundary:-1])
        if not prompt.startswith("User: ") or not prompt.endswith("\nAssistant:"):
            errors["noncanonical"] += 1
        if not answer.startswith(" ") or answer.startswith("  "):
            errors["leading_space"] += 1
        if ids[-1] != 0 or 0 in ids[:-1]:
            errors["inline_or_missing_eos"] += 1
        try:
            if encode_at_boundary(tokenizer, prompt, answer[1:]) != (ids[:-1], boundary):
                errors["round_trip"] += 1
        except ValueError:
            errors["round_trip"] += 1
        n = len(ids) - boundary - 1
        source = pack.sources[int(pack.source[i])]
        cap = pack.capabilities[int(pack.capability[i])]
        if source != meta["src"] or cap != meta["cap"] or n != meta["alen"]:
            errors["metadata_mismatch"] += 1
        if not 3 <= n <= 140:
            errors["answer_hard_bounds"] += 1
        if source == "stanfordnlp/coqa":
            errors["coqa"] += 1
        if source == "rajpurkar/squad" and n < 8:
            errors["squad_below_8"] += 1
        if cap in ("ml_explanation", "semantic_inference") and (
                "```" in prompt or "```" in answer):
            errors["ml_sem_code_fence"] += 1
        if cap in ("ml_explanation", "semantic_inference") and (
                re.search(r"(?i)\b(?:summarize|summary|tldr|rewrite|paraphrase|translate)\b",
                                        prompt.rsplit("\nUser: ", 1)[-1])):
            errors["ml_sem_excluded_task_keyword"] += 1
        if not meta["doc"]:
            errors["missing_document_id"] += 1
        sources[source] += n
        capabilities[cap] += n
        answer_digest = hashlib.sha256(norm_text(answer).encode()).digest()
        if answer_digest not in unique_answers:
            unique_answers.add(answer_digest)
            unique_answer_capability[cap] += n
            unique_answer_source[source] += n
        if cap == "conversational" and meta["doc"]:
            conversational_turns[meta["doc"]].add(meta["turn"])
            if meta.get("parent") or meta["doc"].startswith("smol:"):
                traced_conversational.add(meta["doc"])
        if cap == "contextual_comprehension":
            titles = meta.get("section_titles") or ([meta["title"]] if meta.get("title") else [])
            grounded_titles.update(norm_text(title.replace("_", " ")) for title in titles)

        documents.add(meta["doc"])
        source_documents.add((source, meta["doc"]))
        source_groups[(source, meta["group"] or "(unspecified)")] += 1
        if meta.get("concept"):
            concepts[meta["concept"]] += 1
        openings[tuple(ids[boundary:boundary + min(4, n)])] += 1
        pairs[meta["pair"]] += 1
        dialogue_fingerprints[hashlib.sha256(norm_text(prompt + answer).encode()).digest()] += 1
        exact, prefix = prompt_keys(tokenizer, prompt)
        index["exact"].update(exact)
        index["prefix12"].update(prefix)
        index["doc"].add(meta["doc"])
        index["pair"].add(meta["pair"])
        observed.append((exact, prefix))
    if len(observed) != len(pack) - start_row:
        errors["metadata_row_count_mismatch"] += 1
    return {
        "errors": dict(errors), "source_answer_tokens": dict(sources),
        "capability_answer_tokens": dict(capabilities),
        "distinct_normalized_answer_texts": len(unique_answers),
        "unique_normalized_answer_content_by_capability": dict(unique_answer_capability),
        "unique_normalized_answer_content_by_source": dict(unique_answer_source),
        "distinct_grounded_titles": len(grounded_titles),
        "conversational_parent_ids": len(conversational_turns),
        "conversational_parent_ids_with_first_and_later": sum(
            1 in turns and len(turns) > 1 for turns in conversational_turns.values()),
        "conversational_parent_ids_with_trace": len(traced_conversational),

        "documents_or_conversations": len(documents),
        "source_document_counts": dict(Counter(s for s, _ in source_documents)),
        "source_subsets": {f"{s} | {g}": n for (s, g), n in sorted(source_groups.items())},
        "distinct_opening_token_4grams": len(openings),
        "distinct_ml_concept_labels": len(concepts),
        "top_ml_concept_labels": concepts.most_common(10),
        "ml_concept_labels_above_15": sum(n > 15 for n in concepts.values()),
        "top_opening_token_4grams": [[tokenizer.decode(list(ids)), n] for ids, n in openings.most_common(10)],
        "duplicate_pair_rows": sum(count - 1 for count in pairs.values()),
        "duplicate_normalized_serialized_rows": sum(count - 1 for count in dialogue_fingerprints.values()),
    }, index, observed
