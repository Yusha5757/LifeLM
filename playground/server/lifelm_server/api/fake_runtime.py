import hashlib
import time
import secrets
import threading
from typing import Any, Optional

from ..runtime.protocol import (
    RuntimeService, CancelToken, EventSink, ValidationResult,
    PaneRunRequest, PaneResult, RuntimeError_, ModelUnavailable, ModelLoadFailed,
    PoolBusy, GenerationFailed
)


class FakeCancelToken:
    def __init__(self):
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True


class FakeRuntime(RuntimeService):
    """Deterministic synthetic runtime for testing without real weights."""

    def __init__(self):
        self.contract_version = "1.0.0"
        self.registry_version = "1.0.0"
        # Model catalog with both canonical IDs and legacy aliases
        self._models = {
            "final": {"model_id": "final", "display_name": "FCL-03 Final (default)", "status": "available", "runtime_alias": "fcl03_final"},
            "base": {"model_id": "base", "display_name": "Base Pretrained", "status": "available", "runtime_alias": "base"},
            # Legacy aliases
            "fcl03_final": {"model_id": "final", "display_name": "FCL-03 Final (default)", "status": "available", "runtime_alias": "fcl03_final"},
            "fcl03_s075": {"model_id": "base", "display_name": "FCL-03 s075 (fallback)", "status": "available", "runtime_alias": "fcl03_s075"},
        }
        # Map legacy aliases to canonical IDs
        self._alias_map = {
            "fcl03_final": "final",
            "fcl03_s075": "base",
        }
        self._fail_model: Optional[str] = None
        self._stall_model: Optional[str] = None
        self._slow_factor = 1.0

        # Load public limits for validation
        import json
        with open("playground/contract/public_limits.json") as f:
            self._public_limits = json.load(f)

    def set_fail_model(self, model_id: str) -> None:
        self._fail_model = model_id

    def set_stall_model(self, model_id: str) -> None:
        self._stall_model = model_id

    def set_slow_factor(self, factor: float) -> None:
        self._slow_factor = factor

    def catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": "final",
                "display_name": "FCL-03 Final (default)",
                "family": "lifelm-v02-transformer",
                "stage": "post_training",
                "description": "Selected default checkpoint.",
                "parameter_count": 99631744,
                "tokenizer_id": "bpe16k_fcl05",
                "context_ceiling": 2048,
                "precision": "fp32",
                "artifact_sha256": "abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
                "registry_version": self.registry_version,
                "status": "available",
                "status_reason": None,
                "runtime_state": "cold",
                "is_default": True,
                "capabilities": {"generation": True, "kv_cache": True, "optimized_inference": True, "tools": True, "lookup": True, "logit_controls": True, "diagnostics": True, "candidates": True, "int8": False, "max_context": 2048},
                "disabled_fields": {},
                "research": {"benchmarks": True, "head_ablation": True, "components": True, "context": True, "tools": True, "representation": True, "drift_spectra": True, "numerical": True},
            },
            {
                "model_id": "base",
                "display_name": "Base Pretrained",
                "family": "lifelm-v02-transformer",
                "stage": "pretraining",
                "description": "Selected pretrained Base checkpoint.",
                "parameter_count": 99631744,
                "tokenizer_id": "bpe16k_fcl05",
                "context_ceiling": 2048,
                "precision": "fp32",
                "artifact_sha256": "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef",
                "registry_version": self.registry_version,
                "status": "available",
                "status_reason": None,
                "runtime_state": "cold",
                "is_default": False,
                "capabilities": {"generation": True, "kv_cache": True, "optimized_inference": True, "tools": True, "lookup": True, "logit_controls": True, "diagnostics": True, "candidates": True, "int8": False, "max_context": 2048},
                "disabled_fields": {},
                "research": {"benchmarks": True, "head_ablation": True, "components": True, "context": True, "tools": True, "representation": True, "drift_spectra": True, "numerical": True},
            },
        ]

    def config_schema(self) -> dict[str, Any]:
        # Return minimal schema for testing
        return {
            "temperature": {"category": "sampling", "type": "float", "default": 0.0, "min_value": 0.0, "max_value": 2.0},
            "top_k": {"category": "sampling", "type": "integer", "default": None, "min_value": 1},
            "top_p": {"category": "sampling", "type": "float", "default": 1.0, "min_value": 0.0, "max_value": 1.0},
            "max_new_tokens": {"category": "generation", "type": "integer", "default": 96, "min_value": 0, "max_value": 2048},
            "seed": {"category": "sampling", "type": "integer", "default": 42},
            "repetition_penalty": {"category": "repetition", "type": "float", "default": 1.12, "min_value": 1.0, "max_value": 2.0},
            "repetition_guard": {"category": "repetition", "type": "boolean", "default": True},
            "native_only_mode": {"category": "model", "type": "boolean", "default": False},
            "calculator_enabled": {"category": "model", "type": "boolean", "default": True},
            "lookup_enabled": {"category": "model", "type": "boolean", "default": True},
        }

    def default_config(self) -> dict[str, Any]:
        return {
            "temperature": 0.0,
            "top_k": None,
            "top_p": 1.0,
            "min_p": 0.0,
            "seed": 42,
            "repetition_penalty": 1.12,
            "repetition_window": 64,
            "repetition_scope": "generated",
            "repetition_guard": True,
            "max_new_tokens": 96,
            "min_new_tokens": 0,
            "prompt_mode": "chat",
            "native_only_mode": False,
            "calculator_enabled": True,
            "lookup_enabled": True,
            "effective_context": 2048,
        }

    def presets(self) -> dict[str, dict[str, Any]]:
        return {
            "default_optimized": {"overrides": {}, "resolved": self.default_config()},
            "native_baseline": {"overrides": {"repetition_penalty": 1.0, "repetition_guard": False, "native_only_mode": True}, "resolved": {"repetition_penalty": 1.0, "repetition_guard": False, "native_only_mode": True}},
        }

    def validate(self, model_id: str, config: dict[str, Any], *, mode: str) -> ValidationResult:
        # Resolve legacy alias to canonical model ID
        canonical_id = self._alias_map.get(model_id, model_id)
        
        if canonical_id not in self._models:
            return ValidationResult(
                valid=False,
                effective_config={},
                changed_from_default=[],
                errors=[{"path": "model_id", "code": "unknown_model", "message": f"Unknown model: {model_id}"}],
            )
        if canonical_id == self._fail_model:
            return ValidationResult(
                valid=False,
                effective_config={},
                changed_from_default=[],
                errors=[{"path": "model_id", "code": "model_unavailable", "message": "Model configured to fail"}],
            )

        defaults = self.default_config()
        preset_name = config.pop("preset", None)
        if preset_name and preset_name in self.presets():
            defaults = {**defaults, **self.presets()[preset_name]["resolved"]}

        effective = {**defaults, **config}
        changed = [k for k in effective if effective[k] != defaults.get(k)]

        # Apply public limits
        _, limit_errors = self._apply_public_limits(effective)
        if limit_errors:
            return ValidationResult(
                valid=False,
                effective_config=effective,
                changed_from_default=changed,
                errors=limit_errors,
                warnings=[{"code": "deprecated_alias"}] if model_id in ["fcl03_final", "fcl03_s075"] else [],
            )

        return ValidationResult(
            valid=True,
            effective_config=effective,
            changed_from_default=changed,
            errors=[],
            warnings=[{"code": "deprecated_alias"}] if model_id in ["fcl03_final", "fcl03_s075"] else [],
        )

    def _apply_public_limits(self, config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Apply public limits to config, return (filtered_config, errors)."""
        from playground.server.lifelm_server.api.exposure import apply_public_limits
        return apply_public_limits(config, self._public_limits)

    def tokenize(self, model_id: str, text: str) -> list[dict[str, Any]]:
        # Simple fake tokenizer - each char = 1 token
        tokens = []
        for i, ch in enumerate(text):
            tokens.append({"id": ord(ch) % 16384, "text": ch, "start": i, "end": i + 1})
        return tokens

    def preview_prompt(self, model_id: str, config: dict[str, Any], history: list[dict[str, Any]], user_input: str) -> dict[str, Any]:
        prompt_text = f"User: {user_input}\nAssistant:"
        return {
            "prompt_text": prompt_text,
            "prompt_tokens": len(prompt_text),
            "effective_context": config.get("effective_context", 2048),
            "output_reservation": config.get("output_reservation", 96),
            "history_tokens_used": 0,
            "history_turns_dropped": 0,
            "truncated": False,
        }

    def run_pane(self, req: PaneRunRequest, sink: EventSink, cancel: CancelToken) -> PaneResult:
        model_id = req.model_id
        config = req.config
        pane_id = req.pane_id

        # Emit phase events
        sink.phase("model_loading")
        time.sleep(0.01 * self._slow_factor)
        if cancel.is_set():
            return self._make_cancelled_result(pane_id, model_id)

        sink.phase("model_ready")
        sink.prompt({
            "pane_id": pane_id,
            "prompt_tokens": 10,
            "effective_context": 2048,
            "output_reservation": 96,
            "history_tokens_used": 0,
            "history_turns_dropped": 0,
            "truncated": False,
        })

        # Check for calculator route
        user_input = req.user_input.strip()
        if user_input.startswith("/calc ") and config.get("calculator_enabled", True):
            return self._run_calculator(pane_id, model_id, user_input, sink, cancel)

        # Native generation
        return self._run_native_generation(req, sink, cancel)

    def _run_calculator(self, pane_id: str, model_id: str, user_input: str, sink: EventSink, cancel: CancelToken) -> PaneResult:
        sink.phase("tool")
        sink.route({"pane_id": pane_id, "route": "calculator", "reason": "Explicit /calc command", "provenance": "calculator"})

        expr = user_input[6:].strip()
        try:
            result = eval(expr, {"__builtins__": {}}, {})
            text = str(result)
            structured = {"exact": result if isinstance(result, int) else None, "approximate": float(result) if isinstance(result, float) else None, "parsed": expr}
        except Exception as e:
            text = f"Error: {e}"
            structured = {"error": str(e)}

        sink.tool_result({"pane_id": pane_id, "provenance": "calculator", "text": text, "structured": structured})

        return PaneResult(
            provenance="calculator",
            final_text=text,
            segments=[{"text": text, "provenance": "calculator"}],
            stop_reason="tool_route",
            partial=False,
            counts={"prompt_tokens": 0, "generated_tokens": 0, "context_used": 0, "context_limit": 2048},
            metrics={"queue_ms": 0, "load_ms": 0, "prefill_ms": 1, "decode_ms": 0, "total_ms": 5, "prefill_tokens_per_s": 0, "decode_tokens_per_s": 0},
            repetition={"repeated_4gram_fraction": None, "guard_triggered": False},
            seed_used=None,
            routing={"route": "calculator", "reason": "Explicit /calc command"},
            model={"model_id": model_id, "artifact_sha256": "fake", "registry_version": self.registry_version},
        )

    def _run_native_generation(self, req: PaneRunRequest, sink: EventSink, cancel: CancelToken) -> PaneResult:
        pane_id = req.pane_id
        model_id = req.model_id
        config = req.config

        sink.phase("prefill")
        time.sleep(0.02 * self._slow_factor)
        if cancel.is_set():
            return self._make_cancelled_result(pane_id, model_id)

        sink.route({"pane_id": pane_id, "route": "native", "reason": "default", "provenance": "native"})

        # Generate deterministic fake tokens based on input hash
        seed = config.get("seed", 42)
        max_tokens = config.get("max_new_tokens", 96)
        text = self._generate_fake_text(req.user_input, max_tokens, seed)

        # Emit tokens incrementally
        words = text.split()
        accumulated = ""
        for i, word in enumerate(words):
            if cancel.is_set():
                return self._make_cancelled_result(pane_id, model_id)
            chunk = word + (" " if i < len(words) - 1 else "")
            sink.delta(chunk, [hash(chunk) % 16384] if config.get("collect_token_ids") else None, "native", replace_from=len(accumulated))
            accumulated += chunk
            time.sleep(0.01 * self._slow_factor)

        return PaneResult(
            provenance="native",
            final_text=text,
            segments=[{"text": text, "provenance": "native"}],
            stop_reason="eos",
            partial=False,
            counts={"prompt_tokens": 10, "generated_tokens": len(words), "context_used": 10 + len(words), "context_limit": 2048},
            metrics={"queue_ms": 0, "load_ms": 10, "prefill_ms": 20, "decode_ms": len(words) * 10, "total_ms": 30 + len(words) * 10, "prefill_tokens_per_s": 500, "decode_tokens_per_s": 100},
            repetition={"repeated_4gram_fraction": 0.0, "guard_triggered": False},
            seed_used=seed,
            routing={"route": "native", "reason": "default"},
            model={"model_id": model_id, "artifact_sha256": "fake", "registry_version": self.registry_version},
        )

    def _generate_fake_text(self, prompt: str, max_tokens: int, seed: int) -> str:
        # Deterministic fake generation based on hash
        h = hashlib.md5(f"{prompt}:{seed}".encode()).hexdigest()
        templates = [
            "The answer is based on the input provided.",
            "This is a generated response from the model.",
            "Gradient descent optimizes the loss function.",
            "Machine learning models learn from data.",
            "The transformer architecture uses attention.",
        ]
        idx = int(h, 16) % len(templates)
        return templates[idx]

    def _make_cancelled_result(self, pane_id: str, model_id: str) -> PaneResult:
        return PaneResult(
            provenance="native",
            final_text="",
            segments=[],
            stop_reason="cancelled",
            partial=True,
            counts={"prompt_tokens": 0, "generated_tokens": 0, "context_used": 0, "context_limit": 2048},
            metrics={"queue_ms": 0, "load_ms": 0, "prefill_ms": 0, "decode_ms": 0, "total_ms": 0, "prefill_tokens_per_s": None, "decode_tokens_per_s": None},
            repetition={"repeated_4gram_fraction": None, "guard_triggered": False},
            seed_used=None,
            routing={"route": "cancelled", "reason": "cancelled"},
            model={"model_id": model_id, "artifact_sha256": "fake", "registry_version": self.registry_version},
        )

    def resident(self) -> list[dict[str, Any]]:
        return []

    def health(self) -> dict[str, Any]:
        return {"ok": True, "degraded": False, "detail": {}}

    def close(self) -> None:
        pass