from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Optional, List, Dict, Any
from hashlib import sha256
from pathlib import Path
import os
import re
import stat

from lifelm_v02_week_3.inference.documents import chunk_text
from lifelm_v02_week_3.inference.retrieval import retrieve_bm25, tokenize_words


class EvidenceStatus(Enum):
    SUPPORTED = "supported"
    RELATED = "related"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"
    NO_SOURCES = "no_sources"
    ERROR = "error"


@dataclass(frozen=True)
class LookupConfig:
    enabled: bool = True
    approved_collections: List[str] = field(default_factory=list)
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    top_k: int = 3
    chunk_size: int = 128
    chunk_overlap: int = 32
    min_relevance_threshold: float = 0.0
    max_quoted_passages: int = 3
    max_evidence_tokens: int = 384
    show_scores: bool = True
    show_source_offsets: bool = True
    show_citations: bool = True
    related_excerpt_mode: bool = True
    evidence_only_mode: bool = False
    abstention_enabled: bool = True
    phrase_weight: float = 0
    coverage_weight: float = 0
    title_weight: float = 0
    synonyms: bool = False
    categories: tuple[str, ...] = ()


DEFAULT_LOOKUP_CONFIG = LookupConfig()


@dataclass(frozen=True)
class SourceExcerpt:
    source_id: str
    source_path: str
    chunk_index: int
    start_word: int
    end_word: int
    text: str
    score: float
    status: EvidenceStatus = EvidenceStatus.RELATED
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    components: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class LookupResult:
    query: str
    excerpts: List[SourceExcerpt]
    status: EvidenceStatus
    answer: Optional[str] = None
    explanation: str = ""
    error: Optional[str] = None
    error_code: Optional[str] = None

    def is_error(self) -> bool:
        return self.error is not None

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "status": self.status.value,
            "excerpts": [
                {
                    "source_id": e.source_id,
                    "source_path": e.source_path,
                    "chunk_index": e.chunk_index,
                    "start_word": e.start_word,
                    "end_word": e.end_word,
                    "text": e.text,
                    "start_char": e.start_char,
                    "end_char": e.end_char,
                    "components": e.components,
                    "score": e.score,
                    "status": e.status.value,
                }
                for e in self.excerpts
            ],
            "answer": self.answer,
            "explanation": self.explanation,
            "error": self.error,
            "error_code": self.error_code,
        }


class DocumentIndex:
    def __init__(self, config: LookupConfig, approved_root: Optional[Path] = None,
                 approved_sources: Optional[Dict[str, dict]] = None):
        self.approved_root = approved_root.resolve() if approved_root is not None else None
        self.approved_sources = dict(approved_sources or {})
        self.config = config
        self.chunks: List[Dict[str, Any]] = []
        self.document_texts: List[str] = []
        self.source_paths: List[str] = []
        self._built = False

    def add_documents(self, paths: List[Path]) -> int:
        if self.approved_root is None or not 1 <= len(paths) <= 16:
            raise ValueError("A bounded, approved source collection is required")
        new_chunks = []
        for path in paths:
            path = Path(path)
            if path.is_absolute() or ".." in path.parts or path.as_posix() not in self.approved_sources:
                raise ValueError("Source path is outside the allowlist")
            metadata = self.approved_sources[path.as_posix()]
            descriptors = []
            try:
                directory = os.open(self.approved_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                descriptors.append(directory)
                for part in path.parts[:-1]:
                    directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                    descriptors.append(directory)
                file_descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                with os.fdopen(file_descriptor, "rb") as handle:
                    info = os.fstat(handle.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                        raise ValueError("Invalid approved source type or size")
                    data = handle.read(65537)
            except OSError as error:
                raise ValueError("Approved source is inaccessible or is a symlink") from error
            finally:
                for descriptor in reversed(descriptors):
                    os.close(descriptor)
            if len(data) > 65536 or sha256(data).hexdigest() != metadata["sha256"]:
                raise ValueError("Approved source identity changed")
            for chunk in chunk_text(data.decode("utf-8"), path.as_posix(), self.config.chunk_size, self.config.chunk_overlap):
                new_chunks.append(chunk | {"source_id": metadata["id"], "title": metadata["title"],
                                           "category": metadata["topic"]})
        if len(self.chunks) + len(new_chunks) > 2048:
            raise ValueError("Index chunk limit exceeded")
        self.chunks.extend(new_chunks)
        self.document_texts.extend(chunk["text"] for chunk in new_chunks)
        self.source_paths.extend(chunk["source"] for chunk in new_chunks)
        self._built = True
        return len(new_chunks)

    def clear(self):
        self.chunks.clear()
        self.document_texts.clear()
        self.source_paths.clear()
        self._built = False

    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        if self.is_empty():
            return []

        config = self.config
        eligible = [i for i, chunk in enumerate(self.chunks)
                    if not config.categories or chunk.get("category") in config.categories]
        if not eligible:
            return []
        words = tokenize_words(query)
        if len(words) > 128 or len(query) > 2048:
            raise ValueError("Lookup query exceeds workload limit")
        aliases = {"gd": "gradient descent", "sgd": "stochastic gradient descent", "ml": "machine learning"}
        expanded = " ".join([query] + [aliases[w] for w in set(words) & aliases.keys()]) if config.synonyms else query
        results = []
        phrase = " ".join(w for w in words if w not in {"what", "is", "the", "a", "an", "explain"})
        bm25 = {hit["index"]: hit["score"] for hit in retrieve_bm25(
            expanded, [self.document_texts[i] for i in eligible], top_k=len(eligible), k1=config.bm25_k1, b=config.bm25_b)}
        query_terms = set(tokenize_words(expanded))
        for position, index in enumerate(eligible):
            chunk = self.chunks[index].copy()
            text_words = tokenize_words(chunk["text"])
            coverage = len(query_terms & set(text_words)) / max(1, len(query_terms))
            title = len(query_terms & set(tokenize_words(chunk.get("title", "")))) / max(1, len(query_terms))
            exact_phrase = bool(phrase and f" {phrase} " in f" {' '.join(text_words)} ")
            components = {"bm25": bm25.get(position, 0), "phrase": config.phrase_weight * exact_phrase,
                          "coverage": config.coverage_weight * coverage, "title": config.title_weight * title}
            score = sum(components.values())
            if score > 0 and score >= config.min_relevance_threshold:
                results.append(chunk | {"score": score, "components": components})
        return sorted(results, key=lambda item: -item["score"])[:top_k or config.top_k]


GLOBAL_INDEX = DocumentIndex(DEFAULT_LOOKUP_CONFIG)


def initialize_index(paths: List[Path], config: Optional[LookupConfig] = None) -> DocumentIndex:
    global GLOBAL_INDEX
    if config is not None:
        GLOBAL_INDEX = DocumentIndex(config)
    else:
        GLOBAL_INDEX.clear()
    added = GLOBAL_INDEX.add_documents(paths)
    return GLOBAL_INDEX


def get_index() -> DocumentIndex:
    return GLOBAL_INDEX


# Only these field names and explicit sentence patterns can establish support.
FIELD_NAMES = (
    "registration fee", "room fee", "locker code", "learning rate", "vocabulary size",
    "context length", "eos token id", "attention heads", "layers", "temperature",
    "fee", "room", "count", "value",
)
FIELD_PATTERN = "|".join(map(re.escape, FIELD_NAMES))
AMBIGUOUS = re.compile(r"\b(?:not|never|no|neither|except|may|might|could|or|and|either|unknown|varies)\b", re.I)


def _question_field(query):
    match = re.fullmatch(rf"(?:what is|what are)\s+(?:the\s+)?({FIELD_PATTERN})(?:\s+(?:for|of|in)\s+(.+))?",
                         query.casefold().strip().removesuffix("?").strip())
    return match.groups() if match else (None, None)


def _source_values(text, field, entity):
    field_pattern = re.escape(field)
    if entity:
        target = re.escape(entity)
        subject = rf"(?:{field_pattern} (?:for|of|in) (?:the )?{target}|{target}(?:'s)? {field_pattern})"
    else:
        subject = field_pattern
    pattern = rf"(?:the )?{subject}\s*(?:is |are |equals? |: *)\s*(.+)"
    values = set()
    for sentence in re.split(r"(?<=[.!?])\s+|[\n;]+", text):
        match = re.fullmatch(pattern, sentence.strip().rstrip(".!?"), re.I)
        if re.fullmatch(rf"(?:there (?:is|are) no|no) {subject}", sentence.strip().rstrip(".!?"), re.I):
            values.add(None)
        if match:
            value = match[1].strip().casefold()
            if AMBIGUOUS.search(value) or "," in value and not re.fullmatch(r"[\d.,]+(?: \w+)?", value):
                values.add(None)
            elif field in {"room", "locker code"} or re.fullmatch(
                r"[$€£]?[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?(?: [a-z%]+)?", value
            ):
                values.add(value.replace(",", ""))
    return values


def _verify_answer_in_sources(query: str, excerpts: List[SourceExcerpt]) -> EvidenceStatus:
    if not excerpts:
        return EvidenceStatus.NO_SOURCES
    field, entity = _question_field(query)
    if not field:
        return EvidenceStatus.RELATED
    values = [_source_values(excerpt.text, field, entity) for excerpt in excerpts]
    distinct = set().union(*values)
    if len(distinct - {None}) > 1:
        return EvidenceStatus.CONFLICTING
    if distinct and None not in distinct and values[0]:
        return EvidenceStatus.SUPPORTED
    return EvidenceStatus.RELATED


def lookup(query: str, config: Optional[LookupConfig] = None,
           index: Optional[DocumentIndex] = None) -> LookupResult:
    if index is None:
        index = GLOBAL_INDEX
    if config is None:
        config = index.config

    if not config.enabled:
        return LookupResult(
            query=query,
            excerpts=[],
            status=EvidenceStatus.ERROR,
            error="Lookup is disabled",
            error_code="LOOKUP_DISABLED"
        )

    if not query or not query.strip():
        return LookupResult(
            query=query,
            excerpts=[],
            status=EvidenceStatus.ERROR,
            error="Empty query",
            error_code="EMPTY_QUERY"
        )

    if index.is_empty():
        return LookupResult(
            query=query,
            excerpts=[],
            status=EvidenceStatus.NO_SOURCES,
            explanation="No documents loaded in the index"
        )

    try:
        hits = index.search(query, top_k=config.top_k)

        if not hits:
            return LookupResult(
                query=query,
                excerpts=[],
                status=EvidenceStatus.NO_SOURCES,
                explanation="No relevant sources found for the query"
            )

        excerpts = []
        for hit in hits:

            status = EvidenceStatus.RELATED
            excerpt = SourceExcerpt(
                source_id=f"{hit.get('source_id', hit['source'])}#{hit['chunk_index']}",
                source_path=hit["source"],
                chunk_index=hit["chunk_index"],
                start_word=hit.get("start_word", 0),
                end_word=hit.get("end_word", 0),
                text=hit["text"],
                score=hit["score"],
                status=status,
                start_char=hit.get("start_char"),
                end_char=hit.get("end_char"),
                components=hit.get("components", {})
            )
            excerpts.append(excerpt)

        evidence_status = (EvidenceStatus.RELATED if config.evidence_only_mode else
                           _verify_answer_in_sources(query, excerpts))
        if evidence_status == EvidenceStatus.SUPPORTED:
            field, entity = _question_field(query)
            all_values = set().union(*(
                _source_values(chunk["text"], field, entity) for chunk in index.chunks
                if not index.config.categories or chunk.get("category") in index.config.categories
            ))
            if len(all_values - {None}) > 1:
                evidence_status = EvidenceStatus.CONFLICTING
            elif None in all_values:
                evidence_status = EvidenceStatus.RELATED
        # Confirm support only against excerpts the user can actually see.
        visible = []
        words_remaining = config.max_evidence_tokens
        for excerpt in excerpts:
            words = list(re.finditer(r"\S+", excerpt.text))
            if len(visible) >= config.max_quoted_passages or not words_remaining:
                break
            if len(words) > words_remaining:
                end = words[words_remaining - 1].end()
                excerpt = replace(excerpt, text=excerpt.text[:end],
                                  end_char=None if excerpt.start_char is None else excerpt.start_char + end,
                                  end_word=excerpt.start_word + words_remaining)
            words_remaining -= min(len(words), words_remaining)
            visible.append(excerpt)
        if evidence_status == EvidenceStatus.SUPPORTED:
            evidence_status = _verify_answer_in_sources(query, visible)
        if not config.related_excerpt_mode and not config.evidence_only_mode and evidence_status != EvidenceStatus.SUPPORTED:
            visible = []
        excerpts = [replace(excerpt, status=evidence_status if i == 0 else EvidenceStatus.RELATED)
                    for i, excerpt in enumerate(visible)]

        answer = None
        explanation = ""
        if evidence_status == EvidenceStatus.SUPPORTED:
            answer = excerpts[0].text
            explanation = f"Found supported answer in source: {excerpts[0].source_path}"
        elif evidence_status == EvidenceStatus.CONFLICTING:
            explanation = "Sources contain conflicting values for the requested information"
        elif evidence_status == EvidenceStatus.RELATED:
            explanation = "Found related excerpts but could not verify the exact answer"
        elif evidence_status == EvidenceStatus.NO_SOURCES:
            explanation = "No relevant sources found"
        else:
            explanation = "Insufficient evidence to answer the query"

        if config.abstention_enabled and evidence_status in (EvidenceStatus.INSUFFICIENT, EvidenceStatus.CONFLICTING, EvidenceStatus.NO_SOURCES):
            answer = None

        return LookupResult(
            query=query,
            excerpts=excerpts,
            status=evidence_status,
            answer=answer,
            explanation=explanation
        )

    except Exception as e:
        return LookupResult(
            query=query,
            excerpts=[],
            status=EvidenceStatus.ERROR,
            error=f"Lookup failed: {str(e)}",
            error_code="LOOKUP_ERROR"
        )


def format_lookup_result(result: LookupResult, config: Optional[LookupConfig] = None) -> str:
    if config is None:
        config = DEFAULT_LOOKUP_CONFIG

    if result.is_error():
        return f"Error: {result.error}"

    if not result.excerpts:
        return result.explanation or f"No sources found for: {result.query}"

    lines = [f"Query: {result.query}"]
    lines.append(f"Status: {result.status.value}")
    lines.append(f"Explanation: {result.explanation}")
    lines.append("")

    if result.answer:
        lines.append(f"Supported source text: {result.answer}")
        lines.append("")

    for i, excerpt in enumerate(result.excerpts):
        lines.append(f"--- Source {i+1} ---")
        if config.show_citations:
            lines.append(f"Source: {excerpt.source_id}")
        if config.show_scores:
            lines.append(f"Score: {excerpt.score:.4f}")
        if config.show_source_offsets:
            lines.append(f"Words: {excerpt.start_word}-{excerpt.end_word}")
        lines.append(f"Status: {excerpt.status.value}")
        lines.append(f"Excerpt: {excerpt.text}")
        lines.append("")

    return "\n".join(lines).strip()


def load_synthetic_fixture() -> List[Dict[str, Any]]:
    docs = [
        ("ml_basics.md", "Gradient descent is an optimization algorithm that minimizes a loss function by iteratively updating parameters in the direction of the negative gradient. The learning rate controls the step size."),
        ("optimizer_config.md", "The default learning rate for Adam optimizer is 0.001. The beta1 parameter is 0.9 and beta2 is 0.999. Epsilon is 1e-8."),
        ("transformer.md", "The transformer architecture uses self-attention mechanisms. It has 16 layers, 10 attention heads, and 640-dimensional embeddings. The context length is 2048 tokens."),
        ("tokenizer.md", "The tokenizer uses BPE with a vocabulary size of 16384 tokens. The EOS token ID is 0. Special tokens include <|endoftext|> for end of sequence."),
        ("training.md", "The model was trained for 11 hours on 8 GPUs. The final validation loss was 2.34. The dataset contained 50M tokens."),
        ("room_assignment.md", "Fenlow and Ospen share a room. The room is called North Annex."),
        ("fee_info.md", "The registration fee for the conference is $150. Early bird discount of 20% applies before March 1st."),
    ]

    chunks = []
    for source, text in docs:
        doc_chunks = chunk_text(text, source, chunk_size=128, overlap=32)
        chunks.extend(doc_chunks)

    return chunks


if __name__ == "__main__":
    print("=== Lookup Tests ===")

    index = DocumentIndex(DEFAULT_LOOKUP_CONFIG)
    fixture_chunks = load_synthetic_fixture()
    for chunk in fixture_chunks:
        index.chunks.append(chunk)
        index.document_texts.append(chunk["text"])
        index.source_paths.append(chunk["source"])
    index._built = True

    test_queries = [
        ("What is the learning rate for Adam?", EvidenceStatus.SUPPORTED),
        ("What optimizer settings are used?", EvidenceStatus.SUPPORTED),
        ("How many layers does the transformer have?", EvidenceStatus.SUPPORTED),
        ("What is the vocabulary size?", EvidenceStatus.SUPPORTED),
        ("What room do Fenlow and Ospen share?", EvidenceStatus.SUPPORTED),
        ("What is the conference fee?", EvidenceStatus.SUPPORTED),
        ("What is the fee for the workshop?", EvidenceStatus.NO_SOURCES),
        ("Who is the president?", EvidenceStatus.NO_SOURCES),
        ("gradient descent", EvidenceStatus.RELATED),
    ]

    for query, expected_status in test_queries:
        result = lookup(query, index=index)
        status = "✓" if result.status == expected_status else "✗"
        print(f"{status} '{query}' -> {result.status.value} (expected: {expected_status.value})")
        if result.status != expected_status:
            print(f"  Explanation: {result.explanation}")

    print("\n=== Config Tests ===")
    disabled_config = LookupConfig(enabled=False)
    result = lookup("test", config=disabled_config)
    print(f"Lookup disabled -> {result.error_code}")

    empty_config = LookupConfig()
    empty_index = DocumentIndex(empty_config)
    result = lookup("test", index=empty_index)
    print(f"Empty index -> {result.status.value}")

    print("\n=== Formatted Output ===")
    result = lookup("What is the learning rate for Adam?", index=index)
    print(format_lookup_result(result))

    print("\n=== Conflicting sources test ===")
    conflict_index = DocumentIndex(DEFAULT_LOOKUP_CONFIG)
    conflict_chunks = [
        {"source": "doc1.md", "chunk_index": 0, "start_word": 0, "end_word": 10, "text": "The value is 100"},
        {"source": "doc2.md", "chunk_index": 0, "start_word": 0, "end_word": 10, "text": "The value is 200"},
    ]
    for c in conflict_chunks:
        conflict_index.chunks.append(c)
        conflict_index.document_texts.append(c["text"])
        conflict_index.source_paths.append(c["source"])
    conflict_index._built = True

    result = lookup("What is the value?", index=conflict_index)
    print(f"Conflicting sources -> {result.status.value}: {result.explanation}")

    print("\n=== Lookup tests complete ===")