import re

from pathlib import Path

from lifelm_v02_week_3.inference.retrieval import (
    tokenize_words
)


def chunk_text(
    text,
    source,
    chunk_size=128,
    overlap=32
):

    if not isinstance(text, str):
        raise ValueError("Invalid document text")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("Invalid document source")

    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Invalid chunk size")

    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    words = list(re.finditer(r"\S+", text))

    stride = chunk_size - overlap

    chunks = []

    for chunk_index, start in enumerate(
        range(0, len(words), stride)
    ):

        end = min(start + chunk_size, len(words))

        passage = text[
            words[start].start():
            words[end - 1].end()
        ]

        if tokenize_words(passage):

            chunks.append({
                "source": source,
                "chunk_index": chunk_index,
                "start_word": start,
                "end_word": end,
                "start_char": words[start].start(),
                "end_char": words[end - 1].end(),
                "text": passage
            })

        if end == len(words):
            break

    return chunks


def load_documents(
    paths,
    chunk_size=128,
    overlap=32
):

    if not isinstance(paths, (list, tuple)) or not paths:
        raise ValueError("Expected document paths")

    chunks = []

    for path in paths:

        if not isinstance(path, (str, Path)):
            raise ValueError("Invalid document path")

        path = Path(path)

        if path.suffix.lower() not in (".txt", ".md"):
            raise ValueError("Unsupported document format")

        text = path.read_text(encoding="utf-8")

        document_chunks = chunk_text(
            text,
            source=str(path),
            chunk_size=chunk_size,
            overlap=overlap
        )

        chunks.extend(document_chunks)

    return chunks