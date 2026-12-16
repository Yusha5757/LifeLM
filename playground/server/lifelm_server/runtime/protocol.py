from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Protocol


class CancelToken(Protocol):
    def is_set(self) -> bool: ...
    def set(self) -> None: ...


class EventSink(Protocol):
    """Called from the worker thread. Must never block for long; P2 appends to a ring buffer."""
    def phase(self, name: str) -> None: ...                       # model_loading|model_ready|prefill|decode|tool|scoring
    def prompt(self, info: dict[str, Any]) -> None: ...           # B6.2 pane.prompt fields
    def route(self, info: dict[str, Any]) -> None: ...            # B6.2 pane.route fields
    def tool_result(self, info: dict[str, Any]) -> None: ...      # B6.2 pane.tool_result fields
    def delta(self, text: str, token_ids: list[int] | None, provenance: str, *, replace_from: int) -> None: ...
    def diagnostic(self, step: dict[str, Any]) -> None: ...       # B6.2 pane.diagnostic fields


@dataclass
class ValidationResult:
    valid: bool
    effective_config: dict[str, Any]              # full resolved config
    changed_from_default: list[str]
    errors: list[dict[str, Any]] = field(default_factory=list)    # {path, code, message}
    warnings: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PaneRunRequest:
    pane_id: str
    model_id: str                                 # canonical
    config: dict[str, Any]                        # FULL effective config, already validated
    history: list[dict[str, Any]]                 # B5.1 history items
    user_input: str
    run_id: str


@dataclass
class PaneResult:                                 # becomes pane.completed (P2 adds run_id/seq/t_ms)
    provenance: str
    final_text: str
    segments: list[dict[str, str]]
    stop_reason: str
    partial: bool
    counts: dict[str, int]
    metrics: dict[str, float | int | None]
    repetition: dict[str, Any]
    seed_used: int | None
    routing: dict[str, Any]
    model: dict[str, Any]


class RuntimeError_(Exception): code = "internal"
class ModelUnavailable(RuntimeError_): code = "model_unavailable"
class ModelLoadFailed(RuntimeError_): code = "model_load_failed"
class PoolBusy(RuntimeError_): code = "model_pool_busy"
class GenerationFailed(RuntimeError_): code = "generation_failed"


class RuntimeService(Protocol):
    contract_version: str
    registry_version: str
    def catalog(self) -> list[dict[str, Any]]: ...                # B2.4 items incl. runtime_state
    def config_schema(self) -> dict[str, Any]: ...                # backend schema incl. per-model disabled_fields
    def default_config(self) -> dict[str, Any]: ...
    def presets(self) -> dict[str, dict[str, Any]]: ...           # preset_id -> {overrides, resolved}
    def validate(self, model_id: str, config: dict[str, Any], *, mode: str) -> ValidationResult: ...
    def tokenize(self, model_id: str, text: str) -> list[dict[str, Any]]: ...          # {id,text,start,end}
    def preview_prompt(self, model_id: str, config: dict[str, Any],
                       history: list[dict[str, Any]], user_input: str) -> dict[str, Any]: ...
    def run_pane(self, req: PaneRunRequest, sink: EventSink, cancel: CancelToken) -> PaneResult: ...
    def resident(self) -> list[dict[str, Any]]: ...               # [{model_id, state, leases, rss_mb|None}]
    def health(self) -> dict[str, Any]: ...                       # {"ok":bool,"degraded":bool,"detail":...}
    def close(self) -> None: ...