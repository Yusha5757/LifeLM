import time
import hashlib
import secrets
import threading
from typing import Any, Optional

from lifelm_v02_week_3.inference.config import (
    validate_config, merge_configs, get_default_config, get_config_schema, get_preset,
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
            if torch.get_num_interop_threads() != self._inter_threads:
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
        config = config.copy()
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
            effective = merge_configs(defaults, config)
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
        tok = self._registry.get_tokenizer(model.tokenizer_id)
        tokenizer_info = self._artifact_store.verify(tok.filename, tok.sha256)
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
        tok = self._registry.get_tokenizer(model.tokenizer_id)
        tokenizer_info = self._artifact_store.verify(tok.filename, tok.sha256)
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_info.path))

        from lifelm_v02_week_3.inference.app import LifeLMApplication
        application = LifeLMApplication(config, knowledge_enabled=False)
        _restore_history(application.conversation, history)
        prompt, ids, dropped, truncated = application._pack_prompt(user_input, tokenizer, ())
        return {"prompt_text":prompt,"prompt_tokens":len(ids),"effective_context":config["effective_context"],"output_reservation":config["output_reservation"],"history_tokens_used":None,"history_turns_dropped":dropped,"truncated":truncated}

    def run_pane(self, req: PaneRunRequest, sink: EventSink, cancel: CancelToken) -> PaneResult:
        """Reuse the existing inference application's prompt/decoding implementation.

        The pooled, authenticated assets are injected per request. No private lookup
        corpus is loaded. Unsupported commands/grounded routes fail explicitly.
        """
        c = req.config.copy()
        start = time.perf_counter()
        registry_model = self._registry.get_model(req.model_id)
        if c.get("precision") != "fp32":
            raise GenerationFailed("Only FP32 pooled inference has been implemented")
        if c.get("prompt_mode") == "grounded":
            raise GenerationFailed("Approved grounded corpus not provisioned")
        routing = RoutingConfig(**{k: c[k] for k in RoutingConfig.__dataclass_fields__})
        calc = CalculatorConfig(enabled=c["calculator_enabled"], decimal_precision=c["calculator_decimal_precision"], rounding_mode=c["calculator_rounding_mode"], **{k: c[k] for k in ("show_exact_rational", "show_decimal_approximation", "decimal_places", "use_scientific_notation", "angle_unit", "show_parsed_expression", "show_approximation_indicator")})
        decision = route_input(req.user_input, routing, calc)
        if decision.is_error():
            raise GenerationFailed("Input route rejected")
        load_ms = None
        meta = {"model_id": req.model_id, "artifact_sha256": registry_model.artifact.get("sha256"), "registry_version": self.registry_version}
        sink.route({"route": decision.route.value, "reason": decision.explanation, "provenance": "calculator" if decision.route == RouteType.CALCULATOR else "native"})
        if decision.route == RouteType.CALCULATOR:
            sink.phase("tool")
            result = calculate(decision.normalized_input, calc)
            if result.is_error():
                raise GenerationFailed(result.error or "Invalid calculation")
            payload = result.to_dict()
            text = result.formatted_output
            if payload["value_type"] == "integer":
                expression = result.normalized_expression.replace("**", "^").replace("*", "×").replace("/", "÷")
                text = f"{expression} = {payload['value']}"
            sink.tool_result({"provenance": "calculator", "text": text, "structured": payload})
            return PaneResult("calculator", text, [{"text": text, "provenance": "calculator"}], "tool_route", False,
                {"prompt_tokens": 0, "generated_tokens": 0, "context_used": 0, "context_limit": c["effective_context"]},
                {"queue_ms": None, "load_ms": None, "prefill_ms": None, "decode_ms": None, "total_ms": int((time.perf_counter()-start)*1000), "prefill_tokens_per_s": None, "decode_tokens_per_s": None},
                {"repeated_4gram_fraction": None, "guard_triggered": False}, None, {"route": "calculator", "reason": decision.explanation}, meta)
        if decision.route != RouteType.NATIVE or c.get("tools_only_mode"):
            raise GenerationFailed("This route is not enabled in the repaired reference profile")
        from lifelm_v02_week_3.inference.app import LifeLMApplication
        from lifelm_v02_week_3.inference.load_model import ModelMetadata
        self._set_torch_threads()
        c["intra_op_threads"], c["inter_op_threads"] = self._intra_threads, self._inter_threads
        sink.phase("model_loading")
        loading = time.perf_counter()
        assets = self._pool.acquire(req.model_id, cancel)
        load_ms = int((time.perf_counter()-loading)*1000)
        try:
            sink.phase("model_ready")
            # Application uses validated config and canonical conversation packing.
            # checkpoint remains the CLI default only inside the config; injected
            # assets and provenance identify the requested registry model.
            metadata = ModelMetadata(model_id=req.model_id, name=registry_model.display_name,
                checkpoint_path="", checkpoint_sha256=assets.metadata.get("checkpoint_sha256") or "",
                weights_sha256=assets.metadata["weights_sha256"], description=registry_model.description,
                vocab_size=assets.model_config["vocab_size"], d_model=assets.model_config["d_model"],
                num_heads=assets.model_config["num_heads"], transformer_blocks=assets.model_config["transformer_blocks"],
                context_length=assets.model_config["context_length"], eos_token_id=assets.eos_token_id,
                parameter_count=registry_model.parameter_count)
            application = LifeLMApplication(c, asset_provider=lambda _: (assets.model, assets.tokenizer, assets.model_config, assets.eos_token_id, metadata), knowledge_enabled=False)
            _restore_history(application.conversation, req.history)
            prompt, ids, dropped, truncated = application._pack_prompt(decision.normalized_input, assets.tokenizer, ())
            sink.prompt({"prompt_tokens":len(ids), "effective_context":c["effective_context"], "output_reservation":c["output_reservation"], "history_tokens_used": None, "history_turns_dropped":dropped, "truncated":truncated})
            sink.phase("prefill")
            def event(e):
                sink.delta(e["text"], [e["token_id"]] if c.get("collect_token_ids") and e.get("token_id") is not None else None, "native", replace_from=e["replace_from"])
            result = application.process_input(req.user_input, on_event=event, cancellation=cancel)
            reason = result.get("reason", "")
            if not result.get("success") and reason not in {"cancelled", "time_limit"} and "generated_ids" not in result:
                raise GenerationFailed("Reference generation failed")
            generated = result.get("generated_ids", [])
            text = result.get("text", "") if "generated_ids" in result else ""
            timing = result.get("timing", {})
            for step in result.get("diagnostics", {}).get("steps", []): sink.diagnostic(step)
            def milliseconds(key):
                value = timing.get(key)
                return int(value*1000) if value is not None else None
            return PaneResult("native", text, [{"text":text,"provenance":"native"}], reason or "error", reason in {"cancelled","time_limit"},
                {"prompt_tokens":len(ids), "generated_tokens":len(generated), "context_used":len(ids)+len(generated), "context_limit":c["effective_context"]},
                {"queue_ms":None,"load_ms":load_ms,"prefill_ms":milliseconds("prefill_seconds"),"decode_ms":milliseconds("decode_seconds"),"total_ms":int((time.perf_counter()-start)*1000),"prefill_tokens_per_s":timing.get("prefill_tokens_per_second"),"decode_tokens_per_s":timing.get("decode_tokens_per_second")},
                {"repeated_4gram_fraction":repeated_ngram_rate(generated,n=4) if len(generated)>=4 else None,"guard_triggered":reason in {"repetition","short_repetition","sentence_repetition"}}, result.get("settings",{}).get("seed"), {"route":"native","reason":decision.explanation}, meta)
        finally:
            self._pool.release(req.model_id)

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

def _restore_history(conversation, items):
    if len(items) % 2 or any(item.get("role") != ("user" if i%2 == 0 else "assistant") for i,item in enumerate(items)):
        raise ValueError("History must contain complete alternating user/assistant pairs")
    for i in range(0,len(items),2):
        conversation.add_turn(items[i]["text"],items[i+1]["text"])
