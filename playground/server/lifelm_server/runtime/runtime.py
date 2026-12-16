import time
import hashlib
import secrets
import threading
from typing import Any, Optional

from lifelm_v02_week_3.inference.config import (
    validate_config, get_default_config, get_config_schema, get_preset,
    PRESETS, SCHEMA_VERSION, generate_config_inventory
)
from lifelm_v02_week_3.inference.context import ConversationHistory, build_conversation_config_from_dict
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.inference.engine import generate_ids, generate_text
from lifelm_v02_week_3.inference.sampling import ConstraintError
from lifelm_v02_week_3.inference.stopping import (
    detect_repetition, repeated_ngram_rate, repeated_sentences,
    detect_short_repetition, detect_sentence_boundary, detect_generation_stop
)
from lifelm_v02_week_3.inference.routing import route_input, RouteType, RoutingConfig
from lifelm_v02_week_3.inference.calculator import calculate, CalculatorConfig
from lifelm_v02_week_3.inference.lookup import lookup, DocumentIndex, LookupConfig
from lifelm_v02_week_3.inference.quantization import quantize_model_dynamic

from .protocol import (
    RuntimeService, CancelToken, EventSink, ValidationResult,
    PaneRunRequest, PaneResult, RuntimeError_, ModelUnavailable, ModelLoadFailed,
    PoolBusy, GenerationFailed
)
from .registry import Registry, load_registry
from .artifacts import ArtifactStore
from .pool import ModelPool
from .loader import load_model_from_safetensors
from .run_state import RunState
from .incremental_decode import IncrementalDecoder


class RealRuntime:
    def __init__(
        self,
        registry_path: str,
        schema_path: str,
        model_dir: str,
        max_resident: int = 2,
        intra_threads: int = 2,
        inter_threads: int = 1,
    ):
        self.contract_version = "1.0.0"
        self._registry = load_registry(registry_path, schema_path)
        self._artifact_store = ArtifactStore(model_dir)
        self._pool = ModelPool(self._registry, self._artifact_store, max_resident=max_resident)
        self._intra_threads = intra_threads
        self._inter_threads = inter_threads
        self._lock = threading.Lock()
        self._torch_threads_set = False

    @property
    def registry_version(self) -> str:
        return self._registry.registry_version

    def _set_torch_threads(self) -> None:
        if not self._torch_threads_set:
            import torch
            torch.set_num_threads(self._intra_threads)
            torch.set_num_interop_threads(self._inter_threads)
            self._torch_threads_set = True

    def catalog(self) -> list[dict[str, Any]]:
        entries = self._registry.catalog_entries()
        # Update runtime_state from pool
        resident_info = {r["model_id"]: r["state"] for r in self._pool.get_resident_info()}
        for entry in entries:
            entry["runtime_state"] = resident_info.get(entry["model_id"], "cold")
        return entries

    def config_schema(self) -> dict[str, Any]:
        schema = get_config_schema()
        # Add per-model disabled_fields (empty for all current models)
        return schema

    def default_config(self) -> dict[str, Any]:
        return get_default_config()

    def presets(self) -> dict[str, dict[str, Any]]:
        result = {}
        for preset_id, overrides in PRESETS.items():
            resolved = validate_config(overrides)
            result[preset_id] = {
                "overrides": overrides,
                "resolved": resolved,
            }
        # Add native_baseline overlay preset (Contract B3.3)
        native_baseline_overrides = {
            "repetition_penalty": 1.0,
            "repetition_guard": False,
            "native_only_mode": True,
        }
        result["native_baseline"] = {
            "overrides": native_baseline_overrides,
            "resolved": validate_config(native_baseline_overrides),
        }
        return result

    def validate(self, model_id: str, config: dict[str, Any], *, mode: str) -> ValidationResult:
        canonical_id = self._registry.canonicalize(model_id)
        model = self._registry.get_model(canonical_id)

        # Start with defaults
        defaults = get_default_config()
        # Apply preset if specified
        preset_name = config.pop("preset", None)
        if preset_name:
            if preset_name not in PRESETS and preset_name != "native_baseline":
                return ValidationResult(
                    valid=False,
                    effective_config={},
                    changed_from_default=[],
                    errors=[{"path": "preset", "code": "unknown_preset", "message": f"Unknown preset: {preset_name}"}],
                )
            if preset_name == "native_baseline":
                preset_overrides = {"repetition_penalty": 1.0, "repetition_guard": False, "native_only_mode": True}
            else:
                preset_overrides = PRESETS[preset_name]
            defaults = validate_config(preset_overrides)

        # Apply config overrides
        try:
            effective = validate_config(defaults | config)
        except ValueError as e:
            return ValidationResult(
                valid=False,
                effective_config={},
                changed_from_default=[],
                errors=[{"path": "config", "code": "validation_failed", "message": str(e)}],
            )

        # Apply model capabilities (disabled_fields)
        for field_name in model.disabled_fields:
            if field_name in effective and effective[field_name] != model.disabled_fields.get(field_name):
                return ValidationResult(
                    valid=False,
                    effective_config=effective,
                    changed_from_default=[],
                    errors=[{"path": field_name, "code": "field_not_permitted", "message": f"Field disabled for this model: {model.disabled_fields[field_name]}"}],
                )

        # Check if model is available
        if model.status != "available":
            return ValidationResult(
                valid=False,
                effective_config=effective,
                changed_from_default=[],
                errors=[{"path": "model_id", "code": "model_unavailable", "message": f"Model not available: {model.status_reason or model.status}"}],
            )

        # Determine changed from default
        default_config = get_default_config()
        changed = [k for k in effective if effective[k] != default_config.get(k)]

        # Legacy alias warning
        warnings = []
        if self._registry.is_alias(model_id):
            warnings.append({"code": "deprecated_alias", "message": f"'{model_id}' is a legacy alias; use '{canonical_id}'"})

        return ValidationResult(
            valid=True,
            effective_config=effective,
            changed_from_default=changed,
            errors=[],
            warnings=warnings,
        )

    def tokenize(self, model_id: str, text: str) -> list[dict[str, Any]]:
        canonical_id = self._registry.canonicalize(model_id)
        model = self._registry.get_model(canonical_id)
        tokenizer_info = self._artifact_store.resolve(self._registry.get_tokenizer(model.tokenizer_id).filename)
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_info.path))

        encoding = tokenizer.encode(text)
        result = []
        for i, (token_id, token_text) in enumerate(zip(encoding.ids, encoding.tokens)):
            result.append({
                "id": token_id,
                "text": token_text,
                "start": encoding.offsets[i][0],
                "end": encoding.offsets[i][1],
            })
        return result

    def preview_prompt(self, model_id: str, config: dict[str, Any],
                       history: list[dict[str, Any]], user_input: str) -> dict[str, Any]:
        canonical_id = self._registry.canonicalize(model_id)
        model = self._registry.get_model(canonical_id)
        tokenizer_info = self._artifact_store.resolve(self._registry.get_tokenizer(model.tokenizer_id).filename)
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_info.path))

        # Build conversation config
        conv_config = build_conversation_config_from_dict(config)
        conversation = ConversationHistory(conv_config)
        for turn in history:
            conversation.add_turn(
                user_message=turn.get("role") == "user" and turn.get("text", "") or "",
                assistant_message=turn.get("role") == "assistant" and turn.get("text", "") or "",
            )

        mode = "raw" if config.get("raw_continuation") else config.get("prompt_mode", "chat")
        separator = config.get("turn_separator", "\n")
        system = config.get("system_prefix", "") + separator if config.get("system_prefix") and mode != "raw" else ""
        budget = config.get("effective_context", 2048) - max(config.get("max_new_tokens", 96), config.get("output_reservation", 96))

        def pack(current_text):
            if mode == "chat":
                current = config.get("user_prefix", "User: ") + current_text + separator + config.get("assistant_prefix_final", "Assistant:")
            else:
                current = format_prompt(current_text, mode, config.get("few_shot_examples", []), ())
            if mode != "raw":
                current += config.get("answer_prefix", "")
            return conversation.pack(
                tokenizer, current=current, system=system, prompt_budget=budget, chat=mode == "chat",
                user_prefix=config.get("user_prefix", "User: "), assistant_prefix=config.get("assistant_prefix", "Assistant: "), turn_separator=separator
            )

        policy = config.get("input_truncation", "error")
        try:
            prompt, ids, dropped = pack(user_input)
            truncated = False
        except ValueError as e:
            if policy == "error" or not str(e).startswith("Prompt needs "):
                raise
            # Truncation logic would go here
            raise

        return {
            "prompt_text": prompt,
            "prompt_tokens": len(ids),
            "effective_context": config.get("effective_context", 2048),
            "output_reservation": config.get("output_reservation", 96),
            "history_tokens_used": 0,  # Simplified
            "history_turns_dropped": dropped,
            "truncated": False,
        }

    def run_pane(self, req: PaneRunRequest, sink: EventSink, cancel: CancelToken) -> PaneResult:
        self._set_torch_threads()

        # Acquire model lease
        try:
            assets = self._pool.acquire(req.model_id, cancel)
        except (ModelLoadFailed, PoolBusy) as e:
            raise GenerationFailed(str(e))

        try:
            return self._run_pane_internal(req, sink, cancel, assets)
        finally:
            self._pool.release(req.model_id)

    def _run_pane_internal(self, req: PaneRunRequest, sink: EventSink, cancel: CancelToken, assets) -> PaneResult:
        model = assets.model
        tokenizer = assets.tokenizer
        eos_id = assets.eos_token_id
        config = req.config
        model_id = req.model_id

        start_time = time.perf_counter()
        queue_ms = 0  # Would be set by API layer
        load_ms = None  # Model already loaded

        sink.phase("model_ready")

        # Build conversation history
        conv_config = build_conversation_config_from_dict(config)
        conversation = ConversationHistory(conv_config)
        for turn in req.history:
            conversation.add_turn(
                user_message=turn.get("role") == "user" and turn.get("text", "") or "",
                assistant_message=turn.get("role") == "assistant" and turn.get("text", "") or "",
            )

        # Route input
        routing_config = RoutingConfig(
            auto_routing_enabled=config.get("auto_routing_enabled", True),
            calculator_enabled=config.get("calculator_enabled", True),
            auto_calculator_detection=config.get("auto_calculator_detection", True),
            explicit_calculator_command=config.get("explicit_calculator_command", True),
            lookup_enabled=config.get("lookup_enabled", True),
            native_only_mode=config.get("native_only_mode", False),
            explicit_route_override=config.get("explicit_route_override"),
        )
        calc_config = CalculatorConfig(
            enabled=config.get("calculator_enabled", True),
            decimal_precision=config.get("calculator_decimal_precision", 34),
            rounding_mode=config.get("calculator_rounding_mode", "ROUND_HALF_EVEN"),
        )
        decision = route_input(req.user_input, routing_config, calc_config)

        sink.route({
            "pane_id": req.pane_id,
            "route": decision.route.value,
            "reason": decision.explanation,
            "provenance": "native" if decision.route == RouteType.NATIVE else decision.route.value,
        })

        if decision.route != RouteType.NATIVE:
            # Handle calculator/lookup
            return self._handle_tool_route(req, sink, cancel, assets, decision, config, conversation, start_time, queue_ms, load_ms)

        # Native generation
        return self._run_native_generation(req, sink, cancel, assets, config, conversation, decision, start_time, queue_ms, load_ms)

    def _handle_tool_route(self, req, sink, cancel, assets, decision, config, conversation, start_time, queue_ms, load_ms):
        tokenizer = assets.tokenizer
        eos_id = assets.eos_token_id

        if decision.route == RouteType.CALCULATOR:
            sink.phase("tool")
            calculation = calculate(decision.normalized_input, calc_config=CalculatorConfig(
                enabled=True, decimal_precision=config.get("calculator_decimal_precision", 34),
                rounding_mode=config.get("calculator_rounding_mode", "ROUND_HALF_EVEN"),
            ))
            payload = calculation.to_dict()
            structured = {
                "exact": payload.get("value") if payload["value_type"] in {"fraction", "integer"} else None,
                "approximate": float(payload["value"]) if payload["value_type"] == "decimal" else None,
                "parsed": payload.get("expression"),
            }
            sink.tool_result({
                "pane_id": req.pane_id,
                "provenance": "calculator",
                "text": calculation.formatted_output or calculation.error,
                "structured": structured,
            })

            total_ms = int((time.perf_counter() - start_time) * 1000)
            return PaneResult(
                provenance="calculator",
                final_text=calculation.formatted_output or calculation.error,
                segments=[{"text": calculation.formatted_output or calculation.error, "provenance": "calculator"}],
                stop_reason="tool_route",
                partial=False,
                counts={"prompt_tokens": 0, "generated_tokens": 0, "context_used": 0, "context_limit": 2048},
                metrics={
                    "queue_ms": queue_ms,
                    "load_ms": load_ms,
                    "prefill_ms": 0,
                    "decode_ms": 0,
                    "total_ms": total_ms,
                    "prefill_tokens_per_s": None,
                    "decode_tokens_per_s": None,
                },
                repetition={"repeated_4gram_fraction": None, "guard_triggered": False},
                seed_used=None,
                routing={"route": "calculator", "reason": decision.explanation},
                model={"model_id": req.model_id, "artifact_sha256": assets.metadata.get("weights_sha256"), "registry_version": self.registry_version},
            )

        elif decision.route == RouteType.LOOKUP:
            sink.phase("tool")
            # Build lookup index
            lookup_config = LookupConfig(
                enabled=True, bm25_k1=config.get("lookup_bm25_k1", 1.2),
                bm25_b=config.get("lookup_bm25_b", 0.75), top_k=config.get("lookup_top_k", 3),
                chunk_size=config.get("lookup_chunk_size", 128), chunk_overlap=config.get("lookup_chunk_overlap", 32),
                min_relevance_threshold=config.get("min_relevance_threshold", 0),
                max_quoted_passages=config.get("max_quoted_passages", 3),
                max_evidence_tokens=config.get("max_evidence_tokens", 384),
                show_scores=config.get("show_scores", True),
                show_source_offsets=config.get("show_source_offsets", True),
                show_citations=config.get("show_citations", True),
                related_excerpt_mode=config.get("related_excerpt_mode", True),
                evidence_only_mode=config.get("evidence_only_mode", False),
                phrase_weight=config.get("lookup_phrase_weight", 0),
                coverage_weight=config.get("lookup_coverage_weight", 0),
                title_weight=config.get("lookup_title_weight", 0),
                synonyms=config.get("lookup_synonyms", False),
                categories=tuple(config.get("lookup_categories", [])),
            )
            from pathlib import Path
            KNOWLEDGE = Path(__file__).resolve().parents[5] / "lifelm_v02_week_3" / "inference" / "knowledge"
            import json
            sources = json.loads((KNOWLEDGE / "manifest.json").read_text()) if (KNOWLEDGE / "manifest.json").exists() else []
            index = DocumentIndex(lookup_config, KNOWLEDGE, sources)
            if sources:
                index.add_documents(list(sources))

            found = lookup(decision.normalized_input, index=index)
            from lifelm_v02_week_3.inference.lookup import format_lookup_result
            text = format_lookup_result(found, lookup_config)
            structured = {
                "passages": [{"text": e.text, "source": e.source, "score": e.score} for e in found.excerpts],
                "citations": [e.source for e in found.excerpts],
                "offsets": [e.offsets for e in found.excerpts],
                "abstained": found.status.value == "abstained",
                "conflict": found.status.value == "conflict",
            }
            sink.tool_result({
                "pane_id": req.pane_id,
                "provenance": "lookup",
                "text": text,
                "structured": structured,
            })

            total_ms = int((time.perf_counter() - start_time) * 1000)
            return PaneResult(
                provenance="lookup",
                final_text=text,
                segments=[{"text": text, "provenance": "lookup"}],
                stop_reason="tool_route",
                partial=False,
                counts={"prompt_tokens": 0, "generated_tokens": 0, "context_used": 0, "context_limit": 2048},
                metrics={
                    "queue_ms": queue_ms,
                    "load_ms": load_ms,
                    "prefill_ms": 0,
                    "decode_ms": 0,
                    "total_ms": total_ms,
                    "prefill_tokens_per_s": None,
                    "decode_tokens_per_s": None,
                },
                repetition={"repeated_4gram_fraction": None, "guard_triggered": False},
                seed_used=None,
                routing={"route": "lookup", "reason": decision.explanation},
                model={"model_id": req.model_id, "artifact_sha256": assets.metadata.get("weights_sha256"), "registry_version": self.registry_version},
            )

        # Fallback
        total_ms = int((time.perf_counter() - start_time) * 1000)
        return PaneResult(
            provenance="error",
            final_text="Unknown route",
            segments=[{"text": "Unknown route", "provenance": "error"}],
            stop_reason="error",
            partial=False,
            counts={"prompt_tokens": 0, "generated_tokens": 0, "context_used": 0, "context_limit": 2048},
            metrics={"queue_ms": queue_ms, "load_ms": load_ms, "prefill_ms": 0, "decode_ms": 0, "total_ms": total_ms, "prefill_tokens_per_s": None, "decode_tokens_per_s": None},
            repetition={"repeated_4gram_fraction": None, "guard_triggered": False},
            seed_used=None,
            routing={"route": "error", "reason": "unknown"},
            model={"model_id": req.model_id, "artifact_sha256": assets.metadata.get("weights_sha256"), "registry_version": self.registry_version},
        )

    def _run_native_generation(self, req, sink, cancel, assets, config, conversation, decision, start_time, queue_ms, load_ms):
        model = assets.model
        tokenizer = assets.tokenizer
        eos_id = assets.eos_token_id

        # Prepare prompt
        mode = "raw" if config.get("raw_continuation") else config.get("prompt_mode", "chat")
        separator = config.get("turn_separator", "\n")
        system = config.get("system_prefix", "") + separator if config.get("system_prefix") and mode != "raw" else ""
        budget = config.get("effective_context", 2048) - max(config.get("max_new_tokens", 96), config.get("output_reservation", 96))

        def pack(current_text):
            if mode == "chat":
                current = config.get("user_prefix", "User: ") + current_text + separator + config.get("assistant_prefix_final", "Assistant:")
            else:
                current = format_prompt(current_text, mode, config.get("few_shot_examples", []), ())
            if mode != "raw":
                current += config.get("answer_prefix", "")
            return conversation.pack(
                tokenizer, current=current, system=system, prompt_budget=budget, chat=mode == "chat",
                user_prefix=config.get("user_prefix", "User: "), assistant_prefix=config.get("assistant_prefix", "Assistant: "), turn_separator=separator
            )

        policy = config.get("input_truncation", "error")
        try:
            prompt_text, prompt_ids, dropped = pack(req.user_input)
            truncated = False
        except ValueError as e:
            if policy == "error" or not str(e).startswith("Prompt needs "):
                raise
            raise

        sink.prompt({
            "pane_id": req.pane_id,
            "prompt_tokens": len(prompt_ids),
            "effective_context": config.get("effective_context", 2048),
            "output_reservation": config.get("output_reservation", 96),
            "history_tokens_used": 0,
            "history_turns_dropped": dropped,
            "truncated": truncated,
        })

        # Generation options
        adaptive = config.get("adaptive_repetition", {})
        if adaptive and adaptive.get("enabled", True):
            from lifelm_v02_week_3.inference.engine import AdaptiveRepetition
            adaptive_obj = AdaptiveRepetition(**adaptive)
        else:
            adaptive_obj = None

        forced = config.get("forced_token_ids", []) or ([config["forced_first_token"]] if config.get("forced_first_token") is not None else [])
        if config.get("forced_answer_prefix"):
            forced = tokenizer.encode(config["forced_answer_prefix"], add_special_tokens=False).ids

        allowed = config.get("allowed_tokens")
        banned = set(config.get("banned_tokens", []))
        answer_options = [tuple(tokenizer.encode(opt, add_special_tokens=False).ids) for opt in config.get("answer_options", [])]

        options = {
            "temperature": config.get("temperature", 0.0),
            "top_k": config.get("top_k"),
            "top_p": config.get("top_p", 1.0),
            "min_p": config.get("min_p", 0.0),
            "eta": config.get("eta", 0.0),
            "epsilon": config.get("epsilon", 0.0),
            "typical_p": config.get("typical_p", 1.0),
            "frequency_penalty": config.get("frequency_penalty", 0.0),
            "presence_penalty": config.get("presence_penalty", 0.0),
            "dynamic_temperature_min": config.get("dynamic_temperature_min"),
            "repetition_penalty": config.get("repetition_penalty", 1.12),
            "repetition_window": config.get("repetition_window", 64),
            "no_repeat_ngram_size": config.get("no_repeat_ngram_size", 0),
            "repetition_scope": config.get("repetition_scope", "generated"),
            "repetition_guard": config.get("repetition_guard", True),
            "repetition_threshold": config.get("repetition_threshold", 3),
            "sentence_repetition_threshold": config.get("sentence_repetition_threshold", 0),
            "short_cycle_detection": config.get("short_cycle_detection", False),
            "eos_stopping": config.get("eos_stopping", True),
            "eos_logit_bias": config.get("eos_logit_bias", 0.0),
            "min_new_tokens": config.get("min_new_tokens", 0),
            "max_new_tokens": config.get("max_new_tokens", 96),
            "logit_bias": config.get("logit_bias", {}),
            "banned_tokens": banned,
            "allowed_tokens": allowed,
            "kv_cache_enabled": config.get("kv_cache_enabled", True),
            "soft_stop_tokens": config.get("soft_stop_tokens"),
            "device": "cpu",
            "time_limit": config.get("time_limit", 60.0),
            "use_optimized": config.get("optimized_inference", True),
        }

        seed = secrets.randbits(64) if config.get("randomize_seed") else config.get("seed", 42)
        count = config.get("candidate_count", 1)
        retry = config.get("quality_retry", False)

        sink.phase("prefill")

        # Incremental decoder for stable text emission
        decoder = IncrementalDecoder(tokenizer)
        diagnostics = {"steps": [], "model_steps": 0} if (config.get("collect_probabilities") or config.get("collect_top_k") or config.get("collect_entropy")) else None
        diagnostic_steps = config.get("diagnostic_steps", 8) if diagnostics else 0
        collect_top_k = config.get("collect_top_k", 5) if diagnostics else 0

        candidates = []
        deadline = time.perf_counter() + config.get("time_limit", 60.0)

        for attempt in range(max(count, 1 + retry)):
            if cancel.is_set() or time.perf_counter() >= deadline:
                break

            run_options = options.copy()
            if attempt and retry:
                run_options.update(
                    no_repeat_ngram_size=max(3, options["no_repeat_ngram_size"]),
                    repetition_penalty=max(1.12, options["repetition_penalty"]),
                    adaptive=None,
                )

            candidate_seed = (seed + attempt) % (2**64) if attempt else seed
            run_options["time_limit"] = max(0, deadline - time.perf_counter())

            gen_start = time.perf_counter()
            prefill_start = time.perf_counter()

            try:
                generated_ids, reason = generate_ids(
                    model=model,
                    prompt_ids=prompt_ids,
                    tokenizer=tokenizer,
                    seed=candidate_seed,
                    cancellation=cancel,
                    diagnostics=diagnostics,
                    **run_options,
                )
            except ConstraintError as e:
                if not attempt or not retry:
                    raise
                generated_ids, reason = [], "constraint_error"
                if diagnostics:
                    diagnostics["steps"].append({"error": str(e)})

            prefill_ms = int((time.perf_counter() - prefill_start) * 1000)
            decode_ms = int((time.perf_counter() - gen_start - prefill_ms / 1000) * 1000)

            # Emit tokens incrementally
            for token_id in generated_ids:
                chunk = decoder.add_token(token_id)
                if chunk:
                    sink.delta(chunk, [token_id] if config.get("collect_token_ids") else None, "native", replace_from=len(decoder._emitted_text) - len(chunk))

            text = tokenizer.decode(generated_ids)
            if diagnostics:
                # Trim diagnostics to diagnostic_steps
                if len(diagnostics["steps"]) > diagnostic_steps:
                    diagnostics["steps"] = diagnostics["steps"][:diagnostic_steps]

            candidates.append({
                "text": text,
                "generated_ids": generated_ids,
                "reason": reason,
                "timing": {"total_seconds": time.perf_counter() - gen_start, "generated_tokens": len(generated_ids)},
                "diagnostics": diagnostics,
                "settings": {**run_options, "seed": candidate_seed, "attempt_index": attempt},
            })

            if reason in ("cancelled", "time_limit") or (retry and attempt == 0):
                break

        # Select best candidate (simplified - just use last)
        if not candidates:
            reason = "cancelled" if cancel.is_set() else "time_limit"
            return PaneResult(
                provenance="error",
                final_text="",
                segments=[],
                stop_reason=reason,
                partial=True,
                counts={"prompt_tokens": len(prompt_ids), "generated_tokens": 0, "context_used": len(prompt_ids), "context_limit": 2048},
                metrics={"queue_ms": queue_ms, "load_ms": load_ms, "prefill_ms": 0, "decode_ms": 0, "total_ms": int((time.perf_counter() - start_time) * 1000), "prefill_tokens_per_s": None, "decode_tokens_per_s": None},
                repetition={"repeated_4gram_fraction": None, "guard_triggered": False},
                seed_used=None,
                routing={"route": "native", "reason": "default"},
                model={"model_id": req.model_id, "artifact_sha256": assets.metadata.get("weights_sha256"), "registry_version": self.registry_version},
            )

        selected = candidates[-1]
        final_text = decoder.finalize() or selected["text"]

        sink.delta(final_text[len(selected["text"]):], None, "native", replace_from=len(selected["text"])) if final_text != selected["text"] else None

        # Compute repetition metric
        repeated_4gram = None
        if len(selected["generated_ids"]) >= 4:
            repeated_4gram = repeated_ngram_rate(selected["generated_ids"], n=4)

        total_ms = int((time.perf_counter() - start_time) * 1000)
        prefill_ms = total_ms  # Simplified

        return PaneResult(
            provenance="native",
            final_text=final_text,
            segments=[{"text": final_text, "provenance": "native"}],
            stop_reason=selected["reason"],
            partial=False,
            counts={
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(selected["generated_ids"]),
                "context_used": len(prompt_ids) + len(selected["generated_ids"]),
                "context_limit": 2048,
            },
            metrics={
                "queue_ms": queue_ms,
                "load_ms": load_ms,
                "prefill_ms": prefill_ms,
                "decode_ms": total_ms - prefill_ms,
                "total_ms": total_ms,
                "prefill_tokens_per_s": len(prompt_ids) / (prefill_ms / 1000) if prefill_ms > 0 else None,
                "decode_tokens_per_s": len(selected["generated_ids"]) / ((total_ms - prefill_ms) / 1000) if total_ms > prefill_ms else None,
            },
            repetition={
                "repeated_4gram_fraction": repeated_4gram,
                "guard_triggered": selected["reason"] in ("repetition", "short_repetition", "sentence_repetition"),
            },
            seed_used=selected["settings"]["seed"],
            routing={"route": "native", "reason": "default"},
            model={"model_id": req.model_id, "artifact_sha256": assets.metadata.get("weights_sha256"), "registry_version": self.registry_version},
        )

    def resident(self) -> list[dict[str, Any]]:
        return self._pool.get_resident_info()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "degraded": False,
            "detail": {
                "resident_models": len([r for r in self._pool.get_resident_info() if r["state"] == "resident"]),
                "max_resident": self._pool.max_resident,
            },
        }

    def close(self) -> None:
        self._pool.close()