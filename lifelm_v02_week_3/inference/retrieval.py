import math
import re

from collections import Counter


def tokenize_words(text):

    return re.findall(
        r"[^\W_]+",
        text.casefold()
    )


def retrieve_bm25(query, documents, top_k=3, k1=1.2, b=0.75):

    if not isinstance(query, str):
        raise ValueError("Invalid query")

    if type(top_k) is not int or top_k < 1:
        raise ValueError("Invalid retrieval top-k")

    if not isinstance(documents, (list, tuple)):
        raise ValueError("Invalid document collection")

    query_terms = sorted(set(tokenize_words(query)))

    if not query_terms:
        raise ValueError("Query contains no searchable words")

    if not documents:
        return []

    document_terms = []

    for document in documents:

        if not isinstance(document, str):
            raise ValueError("Invalid document")

        terms = tokenize_words(document)

        if not terms:
            raise ValueError("Document contains no searchable words")

        document_terms.append(terms)

    document_counts = [
        Counter(terms)
        for terms in document_terms
    ]

    document_lengths = [
        len(terms)
        for terms in document_terms
    ]

    n = len(documents)

    avg_length = sum(document_lengths) / n

    idf = {}

    for term in query_terms:

        df = sum(
            term in counts
            for counts in document_counts
        )

        idf[term] = math.log1p(
            (n - df + 0.5) / (df + 0.5)
        )

    results = []

    for index, counts in enumerate(document_counts):

        length = document_lengths[index]

        normalization = (
            1 - b + b * length / avg_length
        )

        score = 0.0

        for term in query_terms:

            frequency = counts[term]
            if not frequency:
                continue

            numerator = frequency * (k1 + 1)

            denominator = (
                frequency + k1 * normalization
            )

            score += (
                idf[term] * numerator / denominator
            )

        if score > 0:

            results.append({
                "index": index,
                "text": documents[index],
                "score": score
            })

    results.sort(
        key=lambda result: (
            -result["score"],
            result["index"]
        )
    )

    return results[:top_k]