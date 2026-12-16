import secrets
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from lifelm_v02_week_3.inference.config import validate_config, get_default_config, merge_configs
from lifelm_v02_week_3.inference.context import ConversationHistory, build_conversation_config_from_dict
from lifelm_v02_week_3.inference.lookup import DocumentIndex, LookupConfig
from lifelm_v02_week_3.inference.calculator import CalculatorConfig


@dataclass
class CancelToken:
    """Thread-safe cancellation token."""
    _event: threading.Event = field(default_factory=threading.Event)

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        self._event.set()

    def clear(self) -> None:
        self._event.clear()


@dataclass
class RunState:
    """Per-pane run state with isolated RNG, conversation, calculator, and cancellation."""
    run_id: str
    pane_id: str
    model_id: str
    config: dict[str, Any]
    history: list[dict[str, Any]]
    user_input: str
    cancel_token: CancelToken = field(default_factory=CancelToken)
    rng_seed: int = field(default_factory=lambda: secrets.randbits(64))
    _previous_calculation: Optional[Any] = field(default=None, repr=False)
    _conversation: Optional[ConversationHistory] = field(default=None, repr=False)
    _lookup_index: Optional[DocumentIndex] = field(default=None, repr=False)
    _calculator_config: Optional[CalculatorConfig] = field(default=None, repr=False)

    def __post_init__(self):
        # Build conversation history from input
        self._conversation = ConversationHistory(build_conversation_config_from_dict(self.config))
        for turn in self.history:
            self._conversation.add_turn(
                user_message=turn.get("role") == "user" and turn.get("text", "") or "",
                assistant_message=turn.get("role") == "assistant" and turn.get("text", "") or "",
                calculator_result=turn.get("tool_state", {}).get("calculator_last", {}).get("expression"),
                retrieved_evidence=turn.get("tool_state", {}).get("retrieved_evidence"),
                metadata=turn.get("metadata", {}),
            )

        # Build lookup index if enabled
        if self.config.get("lookup_enabled", True):
            self._lookup_index = self._build_lookup_index()

        # Build calculator config
        self._calculator_config = CalculatorConfig(
            enabled=self.config.get("calculator_enabled", True),
            decimal_precision=self.config.get("calculator_decimal_precision", 34),
            rounding_mode=self.config.get("calculator_rounding_mode", "ROUND_HALF_EVEN"),
            show_exact_rational=self.config.get("show_exact_rational", True),
            show_decimal_approximation=self.config.get("show_decimal_approximation", True),
            decimal_places=self.config.get("decimal_places", 10),
            use_scientific_notation=self.config.get("use_scientific_notation", False),
            angle_unit=self.config.get("angle_unit", "radians"),
            show_parsed_expression=self.config.get("show_parsed_expression", True),
            show_approximation_indicator=self.config.get("show_approximation_indicator", True),
        )

    def _build_lookup_index(self) -> DocumentIndex:
        from lifelm_v02_week_3.inference.lookup import DocumentIndex, LookupConfig
        import json
        from pathlib import Path

        KNOWLEDGE = Path(__file__).resolve().parents[5] / "lifelm_v02_week_3" / "inference" / "knowledge"

        lookup_config = LookupConfig(
            enabled=self.config.get("lookup_enabled", True),
            bm25_k1=self.config.get("lookup_bm25_k1", 1.2),
            bm25_b=self.config.get("lookup_bm25_b", 0.75),
            top_k=self.config.get("lookup_top_k", 3),
            chunk_size=self.config.get("lookup_chunk_size", 128),
            chunk_overlap=self.config.get("lookup_chunk_overlap", 32),
            min_relevance_threshold=self.config.get("min_relevance_threshold", 0),
            max_quoted_passages=self.config.get("max_quoted_passages", 3),
            max_evidence_tokens=self.config.get("max_evidence_tokens", 384),
            show_scores=self.config.get("show_scores", True),
            show_source_offsets=self.config.get("show_source_offsets", True),
            show_citations=self.config.get("show_citations", True),
            related_excerpt_mode=self.config.get("related_excerpt_mode", True),
            evidence_only_mode=self.config.get("evidence_only_mode", False),
            phrase_weight=self.config.get("lookup_phrase_weight", 0),
            coverage_weight=self.config.get("lookup_coverage_weight", 0),
            title_weight=self.config.get("lookup_title_weight", 0),
            synonyms=self.config.get("lookup_synonyms", False),
            categories=tuple(self.config.get("lookup_categories", [])),
        )

        sources_path = KNOWLEDGE / "manifest.json"
        if sources_path.exists():
            sources = json.loads(sources_path.read_text())
        else:
            sources = []

        index = DocumentIndex(lookup_config, KNOWLEDGE, sources)
        if lookup_config.enabled and sources:
            index.add_documents(list(sources))
        return index

    @property
    def conversation(self) -> ConversationHistory:
        return self._conversation

    @property
    def lookup_index(self) -> Optional[DocumentIndex]:
        return self._lookup_index

    @property
    def calculator_config(self) -> CalculatorConfig:
        return self._calculator_config

    @property
    def previous_calculation(self) -> Optional[Any]:
        return self._previous_calculation

    @previous_calculation.setter
    def previous_calculation(self, value: Any) -> None:
        self._previous_calculation = value

    def is_cancelled(self) -> bool:
        return self.cancel_token.is_set()

    def cancel(self) -> None:
        self.cancel_token.set()