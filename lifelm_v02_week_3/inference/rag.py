from lifelm_v02_week_3.inference.retrieval import (
    retrieve_bm25
)

from lifelm_v02_week_3.inference.prompting import (
    format_prompt
)

from lifelm_v02_week_3.inference.context import (
    encode_prompt
)


def prepare_rag_prompt(
    user_text,
    chunks,
    tokenizer,
    context_length=2048,
    max_new_tokens=96,
    top_k=3
):

    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("Invalid user text")

    if not isinstance(chunks, (list, tuple)):
        raise ValueError("Invalid chunk collection")

    documents = []

    for chunk in chunks:

        if not isinstance(chunk, dict) or "text" not in chunk:
            raise ValueError("Invalid chunk")

        documents.append(chunk["text"])

    prompt, ids = encode_prompt(
        user_text,
        tokenizer,
        context_length=context_length,
        max_new_tokens=max_new_tokens,
        mode="qa"
    )

    budget = context_length - max_new_tokens

    hits = retrieve_bm25(
        user_text,
        documents,
        top_k=top_k
    )

    retrieved = []

    for hit in hits:

        chunk = chunks[hit["index"]].copy()

        chunk["score"] = hit["score"]

        retrieved.append(chunk)

    used = []

    for chunk in retrieved:

        candidate_chunks = used + [chunk]

        evidence = [
            item["text"]
            for item in candidate_chunks
        ]

        candidate_prompt = format_prompt(
            user_text,
            mode="grounded",
            evidence=evidence
        )

        candidate_ids = tokenizer.encode(
            candidate_prompt
        ).ids

        if len(candidate_ids) <= budget:

            used.append(chunk)

    mode = "qa"

    if used:

        evidence = [
            chunk["text"]
            for chunk in used
        ]

        prompt, ids = encode_prompt(
            user_text,
            tokenizer,
            context_length=context_length,
            max_new_tokens=max_new_tokens,
            mode="grounded",
            evidence=evidence
        )

        mode = "grounded"

    return {
        "prompt": prompt,
        "ids": ids,
        "mode": mode,
        "retrieved": retrieved,
        "used": used
    }