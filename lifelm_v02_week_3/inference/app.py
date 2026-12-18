"""Session-local LifeLM backend and terminal interface."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from queue import Queue
import re
import secrets
import sys
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Any, Callable, Iterator, Optional

from importlib.metadata import version, PackageNotFoundError
import torch

from lifelm_v02_week_3.inference.calculator import CalculatorConfig, calculate
from lifelm_v02_week_3.inference.candidates import assess_candidate, rank_candidates, score_continuations
from lifelm_v02_week_3.inference.config import (
    PRESETS, SCHEMA_VERSION, config_from_json, generate_config_inventory, get_preset, merge_configs, validate_config,
)
from lifelm_v02_week_3.inference.context import ConversationHistory, build_conversation_config_from_dict
from lifelm_v02_week_3.inference.cpu_runtime import configure_cpu_threads, measure_text_generation
from lifelm_v02_week_3.inference.engine import AdaptiveRepetition, generate_text
from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, get_model_metadata, load_model
from lifelm_v02_week_3.inference.lookup import DocumentIndex, EvidenceStatus, LookupConfig, format_lookup_result, lookup
from lifelm_v02_week_3.inference.math_tools import mathematical_tool
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.inference.quantization import quantize_model_dynamic
from lifelm_v02_week_3.inference.routing import NUMBER, RouteType, RoutingConfig, get_help_text, route_input
from lifelm_v02_week_3.inference.sampling import ConstraintError


MODEL_SLOT = Lock()
ASSET_CACHE = None  # A single authenticated runtime, with no session data.
MAX_INPUT_CHARS = 8192
KNOWLEDGE = Path(__file__).with_name("knowledge")
REFERENCE = re.compile(rf"(?:now\s+)?divide\s+that\s+by\s+({NUMBER})\??", re.I)


def _tokenizer_version():
    try: return version("tokenizers")
    except PackageNotFoundError: return None


def _error(code, message, route="error", **details):
    return {"success": False, "route": route, "provenance": "application", "error_code": code,
            "error": message, "text": message, **details}


def _operator_threads(intra, inter):
    if torch.get_num_interop_threads() != inter:
        configure_cpu_threads(intra, inter)
    elif torch.get_num_threads() != intra:
        torch.set_num_threads(intra)


def _assets(config):
    global ASSET_CACHE
    key = config["checkpoint"], config["precision"]
    if ASSET_CACHE is None or ASSET_CACHE[0] != key:
        ASSET_CACHE = None
        model, tokenizer, model_config, eos_id, metadata = load_model(model_id=key[0], device=config["device"])
        if key[1] == "int8_dynamic":
            model = quantize_model_dynamic(model, quantize_lm_head=True)
        ASSET_CACHE = key, (model, tokenizer, model_config, eos_id, metadata)
    return ASSET_CACHE[1]


class LifeLMApplication:
    def __init__(self, config: Optional[dict[str, Any]] = None, *, asset_provider=None, knowledge_enabled=True):
        self._config = validate_config({} if config is None else config)
        self._asset_provider = asset_provider
        self._knowledge_enabled = knowledge_enabled
        self._request_lock = Lock()
        self._cancel = None
        self._previous_calculation = None
        self.conversation = ConversationHistory(build_conversation_config_from_dict(self._config))
        self.lookup_index = self._build_index(self._config) if self._knowledge_enabled else None

    def _get_assets(self, config):
        # Resolve the default at request time; explicit runtime injection is
        # honored by generation, replay, and local research alike.
        provider = _assets if self._asset_provider is None else self._asset_provider
        return provider(config)

    @property
    def config(self) -> dict:
        return deepcopy(self._config)

    @property
    def metadata(self):
        return get_model_metadata(self._config["checkpoint"])

    @property
    def model_config(self):
        return {"context_length": self._config["context_length"]}

    @staticmethod
    def _build_index(config):
        lookup_config = LookupConfig(
            enabled=config["lookup_enabled"], bm25_k1=config["lookup_bm25_k1"], bm25_b=config["lookup_bm25_b"],
            top_k=config["lookup_top_k"], chunk_size=config["lookup_chunk_size"], chunk_overlap=config["lookup_chunk_overlap"],
            min_relevance_threshold=config["min_relevance_threshold"], max_quoted_passages=config["max_quoted_passages"],
            max_evidence_tokens=config["max_evidence_tokens"], show_scores=config["show_scores"],
            show_source_offsets=config["show_source_offsets"], show_citations=config["show_citations"],
            related_excerpt_mode=config["related_excerpt_mode"], evidence_only_mode=config["evidence_only_mode"],
            phrase_weight=config["lookup_phrase_weight"], coverage_weight=config["lookup_coverage_weight"],
            title_weight=config["lookup_title_weight"], synonyms=config["lookup_synonyms"],
            categories=tuple(config["lookup_categories"]),
        )
        sources = json.loads((KNOWLEDGE / "manifest.json").read_text())
        index = DocumentIndex(lookup_config, KNOWLEDGE, sources)
        if lookup_config.enabled:
            index.add_documents(list(sources))
        return index

    def update_config(self, override: dict) -> dict:
        """Apply a validated session override atomically."""
        if type(override) is not dict:
            raise ValueError("Configuration override must be an object")
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Session is busy")
        try:
            return self._update_config(override)
        finally:
            self._request_lock.release()

    def _update_config(self, override):
        updated = merge_configs(self._config, override)
        changed = {key for key in updated if updated[key] != self._config[key]}
        if any(key.startswith(("lookup_", "show_source", "show_citations", "show_scores", "max_evidence",
                               "min_relevance", "max_quoted", "related_excerpt", "evidence_only"))
               for key in changed):
            index = self._build_index(updated)
        else:
            index = self.lookup_index
        history_config = build_conversation_config_from_dict(updated)
        if "checkpoint" in changed:
            self.conversation.clear()
            self._previous_calculation = None
        self.conversation.config = history_config
        self.conversation._trim_history()
        self.lookup_index = index
        self._config = updated
        return self.config

    def cancel_generation(self) -> bool:
        """Signal the active request. Returns whether a request was active."""
        cancel = self._cancel
        if cancel is None:
            return False
        cancel.set()
        return True

    def _pack_prompt(self, user_text, tokenizer, evidence):
        config = self._config
        mode = "raw" if config["raw_continuation"] else config["prompt_mode"]
        separator = config["turn_separator"]
        system = config["system_prefix"] + separator if config["system_prefix"] and mode != "raw" else ""
        budget = config["effective_context"] - max(config["max_new_tokens"], config["output_reservation"])

        def pack(current_text):
            if mode == "chat":
                current = config["user_prefix"] + current_text + separator + config["assistant_prefix_final"]
            else:
                current = format_prompt(current_text, mode, config["few_shot_examples"], evidence)
            if mode != "raw":
                current += config["answer_prefix"]
            return self.conversation.pack(
                tokenizer, current=current, system=system, prompt_budget=budget, chat=mode == "chat",
                user_prefix=config["user_prefix"], assistant_prefix=config["assistant_prefix"], turn_separator=separator)

        policy = config["input_truncation"]
        try:
            prompt, ids, dropped = pack(user_text)
            return prompt, ids, dropped, False
        except ValueError as original:
            if policy == "error" or not str(original).startswith("Prompt needs "):
                raise
            left, right = 1, len(user_text) - 1
            best = None
            while left <= right:
                size = (left + right) // 2
                truncated = user_text[-size:] if policy == "left" else user_text[:size]
                try:
                    best = pack(truncated)
                except ValueError as error:
                    if not str(error).startswith(("Prompt needs ", "Prompt cannot be empty")):
                        raise
                    right = size - 1
                else:
                    left = size + 1
            if best is None:
                raise original
            return *best, True

    def _generation_options(self, tokenizer, eos_id):
        c = self._config
        adaptive = c["adaptive_repetition"].copy()
        if adaptive and adaptive.pop("enabled", True):
            adaptive = AdaptiveRepetition(**adaptive)
        else:
            adaptive = None
        forced = c["forced_token_ids"] or ([c["forced_first_token"]] if c["forced_first_token"] is not None else [])
        if c["forced_answer_prefix"]:
            forced = tokenizer.encode(c["forced_answer_prefix"], add_special_tokens=False).ids
            if not forced:
                raise ConstraintError("Forced answer prefix encoded to no tokens")
        allowed = c["allowed_tokens"]
        banned = set(c["banned_tokens"])
        if any(i == eos_id or i in banned or allowed is not None and i not in allowed for i in forced):
            raise ConstraintError("Forced answer prefix violates token constraints")
        answer_options = [tuple(tokenizer.encode(option, add_special_tokens=False).ids) for option in c["answer_options"]]
        if any(not ids or len(ids) < c["min_new_tokens"] or eos_id in ids or
               any(i in banned or allowed is not None and i not in allowed for i in ids) for ids in answer_options):
            raise ConstraintError("An enumerated answer violates token constraints")
        options = {key: c[key] for key in (
            "temperature", "top_k", "top_p", "min_p", "eta", "epsilon", "typical_p", "frequency_penalty",
            "presence_penalty", "dynamic_temperature_min", "repetition_penalty", "repetition_window", "no_repeat_ngram_size",
            "repetition_scope", "repetition_guard", "repetition_threshold", "sentence_repetition_threshold",
            "short_cycle_detection", "eos_stopping", "eos_logit_bias", "min_new_tokens", "max_new_tokens",
            "logit_bias", "banned_tokens", "allowed_tokens", "kv_cache_enabled", "soft_stop_tokens", "device",
            "time_limit",
        )}
        return options | {
            "context_length": c["effective_context"], "eos_id": eos_id, "vocab_size": tokenizer.get_vocab_size(),
            "use_optimized": c["optimized_inference"], "initial_eos_suppression": c["eos_suppression"],
            "stop_sequences": tuple(c["custom_stop_strings"]), "stop_token_ids": tuple(c["custom_stop_tokens"]),
            "role_stopping": c["role_delimiter_stopping"], "include_stop_text": c["stop_string_display"] == "include",
            "forced_ids": forced, "answer_options": answer_options, "adaptive": adaptive,
            "diagnostic_steps": c["diagnostic_steps"] if (c["collect_probabilities"] or c["collect_top_k"]
                                                         or c["collect_entropy"]) else 0,
            "diagnostic_top_k": c["collect_top_k"] or 5,
        }

    def _generate_native(self, user_text, cancel, emit, evidence=()):
        if not MODEL_SLOT.acquire(blocking=False):
            return _error("MODEL_BUSY", "The shared runtime is busy")
        try:
            c = self._config
            if cancel.is_set():
                return _error("CANCELLED", "Request cancelled", reason="cancelled")
            _operator_threads(c["intra_op_threads"], c["inter_op_threads"])
            model, tokenizer, _, eos_id, metadata = self._get_assets(c)
            prompt, prompt_ids, dropped, truncated = self._pack_prompt(user_text, tokenizer, evidence)
            if not prompt_ids:
                raise ValueError("Prompt encoded to no tokens")
            options = self._generation_options(tokenizer, eos_id)
            seed = secrets.randbits(64) if c["randomize_seed"] else c["seed"]
            count = c["candidate_count"]
            retry = c["quality_retry"]
            candidates = []
            deadline = perf_counter() + c["time_limit"]
            displayed = ""

            def send(text, ids, final=False):
                nonlocal displayed
                if emit is None:
                    return
                prefix = 0
                while prefix < min(len(text), len(displayed)) and text[prefix] == displayed[prefix]:
                    prefix += 1
                emit({"event": "text" if final else "token", "position": len(ids) - 1 if ids else None,
                      "token_id": None if final else ids[-1], "replace_from": prefix, "text": text[prefix:]})
                displayed = text

            def on_token(ids):
                send(tokenizer.decode(list(ids)), ids)

            retry_reason = None
            for i in range(max(count, 1 + retry)):
                if cancel.is_set() or perf_counter() >= deadline:
                    break
                diagnostics = {}
                run_options = options.copy()
                if i and retry:
                    run_options.update(no_repeat_ngram_size=max(3, options["no_repeat_ngram_size"]),
                                       repetition_penalty=max(1.12, options["repetition_penalty"]), adaptive=None)
                effective = {key: vars(value) if isinstance(value, AdaptiveRepetition) else value
                             for key, value in run_options.items()}
                candidate_seed = (seed + i) % (2**64) if i else seed
                run_options["time_limit"] = max(0, deadline - perf_counter())
                started = perf_counter()
                try:
                    text, ids, reason, timing = measure_text_generation(
                        model=model, prompt_ids=prompt_ids, tokenizer=tokenizer, seed=candidate_seed,
                        cancellation=cancel, diagnostics=diagnostics,
                        on_token=on_token if emit is not None and count == 1 and not retry else None, **run_options,
                    )
                except ConstraintError as error:
                    if not i or not retry:
                        raise
                    text, ids, reason = "", [], "constraint_error"
                    timing = {"total_seconds": perf_counter() - started, "generated_tokens": 0}
                    diagnostics["error"] = str(error)
                for step in diagnostics["steps"]:
                    if not c["collect_entropy"]:
                        for distribution in ("raw", "sampling"):
                            step[distribution].pop("entropy_nats", None)
                    if not c["collect_probabilities"]:
                        for distribution in ("raw", "sampling"):
                            for key in ("selected_probability", "selected_log_probability"):
                                step[distribution].pop(key, None)
                    if not c["collect_top_k"] and not c["collect_probabilities"]:
                        for distribution in ("raw", "sampling"):
                            step[distribution].pop("top", None)
                quality = assess_candidate(text, ids, reason, user_text, c["required_structure"])
                effective.update(seed=candidate_seed, attempt_index=i, time_limit=run_options["time_limit"])
                candidates.append(dict(text=text, generated_ids=ids, reason=reason, timing=timing,
                                       quality=quality, diagnostics=diagnostics, settings=effective))
                if reason in ("cancelled", "time_limit") or retry and not quality["reasons"]:
                    break
                if retry and i == 0:
                    retry_reason = quality["reasons"]
            if not candidates:
                reason = "cancelled" if cancel.is_set() else "time_limit"
                return _error(reason.upper(), "Generation interrupted", reason=reason)
            last_reason = candidates[-1]["reason"]
            interrupted = last_reason in ("cancelled", "time_limit") or cancel.is_set()
            selected = len(candidates) - 1 if interrupted else rank_candidates(candidates)
            result = candidates[selected]
            if cancel.is_set():
                result["reason"] = "cancelled"
            send(result["text"], result["generated_ids"], final=True)
            replay = {"schema_version": SCHEMA_VERSION, "config": self.config, "model": metadata.to_dict(),
                      "tokenizer_sha256": TOKENIZER_SHA256, "seed": result["settings"]["seed"],
                      "torch": str(torch.__version__), "tokenizers": _tokenizer_version(),
                      "python": sys.version.split()[0], "precision": c["precision"], "stop_reason": result["reason"]}
            if c["collect_token_ids"]:
                replay.update(prompt_ids=prompt_ids, generated_ids=result["generated_ids"])
            failed_quality = retry and all(candidate["quality"]["reasons"] for candidate in candidates)
            status = ("interrupted" if interrupted else "degenerate" if failed_quality else
                      "degraded" if result["quality"]["reasons"] else "complete_proxy")
            return {**result, "success": not interrupted and not failed_quality, "route": "native", "status": status,
                    "provenance": "evidence_grounded_native" if evidence else "native",
                    "dropped_turns": dropped, "input_truncated": truncated,
                    "prompt_token_count": len(prompt_ids), "record": replay,
                    "selection": {"selected": selected, "retry_reason": retry_reason,
                                  "rationale": "Fewer quality flags, completion, lower repetition, query term overlap, then original order",
                                  "attempts": candidates if count > 1 or retry else [],
                                  "model_steps": sum(x["diagnostics"]["model_steps"] for x in candidates),
                                  "total_seconds": sum(x["timing"]["total_seconds"] for x in candidates)},
                    **({"error_code": result["reason"].upper(), "error": "Generation interrupted"} if interrupted else
                       {"error_code": "DEGENERATE_OUTPUT", "error": "Both attempts failed quality checks"} if failed_quality else {})}
        finally:
            MODEL_SLOT.release()

    def process_input(self, user_input: str, *, on_event: Optional[Callable[[dict], None]] = None,
                      cancellation: Optional[Event] = None) -> dict:
        if not isinstance(user_input, str) or len(user_input) > MAX_INPUT_CHARS:
            return _error("INPUT_LIMIT", f"Input must be a string of at most {MAX_INPUT_CHARS} characters")
        if not self._request_lock.acquire(blocking=False):
            return _error("SESSION_BUSY", "Session already has an active request")
        cancel = cancellation if cancellation is not None else Event()
        self._cancel = cancel
        try:
            return self._process_input(user_input, cancel, on_event)
        except ConstraintError as error:
            return _error("UNSATISFIABLE_CONSTRAINT", str(error))
        except ValueError as error:
            return _error("INVALID_REQUEST", str(error))
        except (OSError, RuntimeError) as error:
            return _error("RUNTIME_ERROR", str(error))
        finally:
            self._cancel = None
            self._request_lock.release()

    def _process_input(self, user_input, cancel, emit):
        c = self._config
        if cancel.is_set():
            return _error("CANCELLED", "Request cancelled", reason="cancelled")
        routing = RoutingConfig(**{key: c[key] for key in RoutingConfig.__dataclass_fields__})
        calc_config = CalculatorConfig(enabled=c["calculator_enabled"], decimal_precision=c["calculator_decimal_precision"],
                                       rounding_mode=c["calculator_rounding_mode"], **{key: c[key] for key in (
            "show_exact_rational", "show_decimal_approximation", "decimal_places", "use_scientific_notation",
            "angle_unit", "show_parsed_expression", "show_approximation_indicator",
        )})
        decision = route_input(user_input, routing, calc_config)
        reference = REFERENCE.fullmatch(user_input.strip())
        expression = decision.normalized_input
        if (decision.route == RouteType.NATIVE and reference and c["tool_references"]
            and c["calculator_enabled"] and not c["native_only_mode"] and c["auto_routing_enabled"]
            and c["auto_calculator_detection"] and not c["explicit_route_override"]):
            if self._previous_calculation is None:
                return _error("MISSING_TOOL_REFERENCE", "No previous successful exact calculator result")
            expression = f"({self._previous_calculation})/({reference[1]})"
            decision = route_input("/calc " + expression, RoutingConfig(), calc_config)
        route = decision.route
        if decision.is_error():
            return _error(decision.error_code, decision.error)
        if route == RouteType.COMMAND:
            result = self._handle_command(expression)
        elif route == RouteType.CALCULATOR:
            calculation = calculate(expression, calc_config)
            payload = calculation.to_dict()
            if not calculation.is_error() and not cancel.is_set():
                self._previous_calculation = calculation.value if payload["value_type"] in {"fraction", "integer"} else None
                if c["include_calculator_results"]:
                    self.conversation.add_turn(user_input, "", calculator_result=calculation.formatted_output)
            result = {"success": not calculation.is_error(), "route": "calculator", "provenance": "deterministic_calculator",
                      "text": calculation.formatted_output or calculation.error, "result": payload}
        elif route == RouteType.MATH:
            payload = mathematical_tool(user_input.strip().split(maxsplit=1)[1])
            result = {"success": payload["success"], "route": "math", "provenance": "deterministic_math",
                      "text": json.dumps(payload, ensure_ascii=False), "result": payload}
        elif route == RouteType.LOOKUP:
            if not self._knowledge_enabled:
                return _error("MISSING_EVIDENCE", "Approved knowledge not provisioned")
            found = lookup(expression, index=self.lookup_index)
            if found.excerpts and c["include_retrieved_evidence"] and not cancel.is_set():
                self.conversation.add_turn(user_input, "", retrieved_evidence="\n".join(e.text for e in found.excerpts))
            result = {"success": not found.is_error(), "route": "lookup", "provenance": "source_excerpts",
                      "text": format_lookup_result(found, self.lookup_index.config), "result": found.to_dict()}
        else:
            if c["tools_only_mode"]:
                return _error("NATIVE_DISABLED", "This preset only handles deterministic tools and commands")
            evidence = ()
            found = None
            if c["prompt_mode"] == "grounded" and not c["raw_continuation"]:
                if not self._knowledge_enabled or c["native_only_mode"] or not c["lookup_enabled"]:
                    return _error("TOOL_DISABLED", "Evidence retrieval is disabled")
                found = lookup(expression, index=self.lookup_index)
                evidence = tuple(e.text for e in found.excerpts if e.status in (EvidenceStatus.RELATED, EvidenceStatus.SUPPORTED))
                if not evidence:
                    return _error("MISSING_EVIDENCE", "No approved excerpts available for grounded generation")
            if c["raw_continuation"] or c["prompt_mode"] == "raw":
                expression = user_input
            result = self._generate_native(expression, cancel, emit, evidence)
            if found is not None:
                result["evidence"] = found.to_dict()
                result["verification"] = {"status": "unverified_synthesis", "source_status": found.status.value}
            if result["success"] and result.get("text", "").strip() and not cancel.is_set():
                self.conversation.add_turn(expression, result["text"].strip())
        if c["show_routing_decision"]:
            result["decision"] = {"route": route.value, "explanation": decision.explanation}
        return result

    def stream_input(self, user_input: str, *, cancellation: Optional[Event] = None) -> Iterator[dict]:
        """Yield token/text patches and one final result. Closing cancels the worker."""
        cancel = cancellation if cancellation is not None else Event()
        events = Queue(maxsize=260)

        def worker():
            try:
                result = self.process_input(user_input, cancellation=cancel, on_event=events.put)
            except Exception:
                result = _error("RUNTIME_ERROR", "Unexpected streaming failure")
            events.put({"event": "final", "result": result})

        thread = Thread(target=worker, name="lifelm-stream", daemon=True)
        thread.start()
        try:
            while True:
                event = events.get()
                yield event
                if event["event"] == "final":
                    return
        finally:
            cancel.set()
            thread.join()

    def score_candidates(self, prompt: str, continuations: list[str], length_penalty: float = 1.0) -> dict:
        with self._local_model() as (model, tokenizer, _, _, _):
            return score_continuations(model, tokenizer, prompt, continuations, length_penalty)

    def verify_answer(self, kind: str, query: str, proposed: str) -> dict:
        """Check exact arithmetic, a recognized source field, or JSON-object structure."""
        if not isinstance(query, str) or not isinstance(proposed, str) or max(len(query), len(proposed)) > 2048:
            raise ValueError("Verification input exceeds limit")
        result = {"provenance": "independent_verification", "proposed": proposed, "status": "unverified"}
        if kind == "math":
            if self._config["native_only_mode"] or not self._config["calculator_enabled"]:
                return result | {"status": "tool_disabled"}
            expected = calculate(query)
            candidate = calculate(proposed)
            if (not expected.is_error() and not candidate.is_error()
                and expected.to_dict()["value_type"] != "decimal" and candidate.to_dict()["value_type"] != "decimal"):
                return result | {"status": "verified" if expected.value == candidate.value else "mismatch",
                                 "reference": expected.to_dict()}
        elif kind == "source":
            from lifelm_v02_week_3.inference.lookup import _question_field, _source_values
            if self._config["native_only_mode"] or not self._config["lookup_enabled"]:
                return result | {"status": "tool_disabled"}
            found = lookup(query, index=self.lookup_index)
            if found.status == EvidenceStatus.SUPPORTED:
                field, entity = _question_field(query)
                values = _source_values(found.excerpts[0].text, field, entity)
                result["status"] = "verified" if proposed.strip().casefold().replace(",", "") in values else "unsupported"
            result["evidence"] = found.to_dict()
        elif kind == "json_object":
            try:
                valid = isinstance(json.loads(proposed), dict)
            except (ValueError, RecursionError):
                valid = False
            result["status"] = "verified_structure" if valid else "invalid_structure"
        else:
            raise ValueError("Unknown verification kind")
        return result

    def compare_configurations(self, prompt: str, overrides: list[dict]) -> list[dict]:
        """Run 2–4 independent local sessions with a shared 512-token and 60-second budget."""
        if not isinstance(overrides, list) or not 2 <= len(overrides) <= 4:
            raise ValueError("Provide two to four configuration overrides")
        configs = [merge_configs(self.config, change) for change in overrides]
        if any(any(config[key] != configs[0][key] for key in ("checkpoint", "precision", "intra_op_threads",
                                                             "inter_op_threads")) for config in configs):
            raise ValueError("A comparison must share one model and runtime")
        tokens = sum(c["max_new_tokens"] * max(c["candidate_count"], 1 + c["quality_retry"]) for c in configs)
        if tokens > 512:
            raise ValueError("Comparison exceeds 512 total generated tokens")
        deadline = perf_counter() + 60
        outcomes = []
        for config in configs:
            remaining = deadline - perf_counter()
            if remaining < .001:
                break
            config["time_limit"] = min(config["time_limit"], remaining)
            config["conversation_enabled"] = False
            outcomes.append(create_app(config).process_input(prompt))
        return outcomes

    def compare_embeddings(self, token_id: int, other_checkpoint: str) -> dict:
        """Compare the same authenticated tokenizer ID across the two FP32 checkpoints."""
        left = self.research("embeddings", token_id=token_id, neighbors=0)
        other = create_app({"checkpoint": other_checkpoint, "intra_op_threads": self._config["intra_op_threads"],
                            "inter_op_threads": self._config["inter_op_threads"]})
        right = other.research("embeddings", token_id=token_id, neighbors=0)
        a = torch.tensor(left.pop("embedding"))
        b = torch.tensor(right.pop("embedding"))
        cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0)) if left["norm"] and right["norm"] else None
        return {"provenance": "learned_embeddings", "checkpoint": self.metadata.model_id,
                "other_checkpoint": other_checkpoint, "left": left, "right": right, "cosine": cosine}

    def research(self, operation: str, **options) -> dict:
        """Run a bounded, local-only research operation without mutating model weights."""
        from lifelm_v02_week_3.inference import research

        with self._local_model() as (model, tokenizer, _, _, _):
            if self._config["precision"] != "fp32":
                raise ValueError("Research intervention and statistics APIs require FP32")
            if operation == "transformer":
                return research.inspect_transformer(model, **options)
            if operation == "next_token":
                return research.next_token(model, **options)
            if operation == "manual_tokens":
                branch = options.pop("branch", None)
                if not isinstance(branch, research.ManualTokens):
                    raise ValueError("Expected a ManualTokens branch")
                return branch.inspect(model, **options)
            if operation == "embeddings":
                return research.embedding_similarity(model, tokenizer, **options)
            if operation == "parameters":
                return research.parameter_statistics(model, **options)
            if operation == "loss":
                return research.per_token_loss(model, **options)
            raise ValueError("Unknown research operation")

    @contextmanager
    def _local_model(self):
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Session is busy")
        try:
            if not MODEL_SLOT.acquire(blocking=False):
                raise RuntimeError("The shared runtime is busy")
            try:
                _operator_threads(self._config["intra_op_threads"], self._config["inter_op_threads"])
                yield self._get_assets(self._config)
            finally:
                MODEL_SLOT.release()
        finally:
            self._request_lock.release()

    def replay(self, record: dict, settings: dict) -> dict:
        """Replay an opted-in prompt-token record using its selected attempt settings."""
        if record.get("schema_version") != SCHEMA_VERSION or record.get("tokenizer_sha256") != TOKENIZER_SHA256:
            raise ValueError("Incompatible replay record")
        if record.get("model", {}).get("checkpoint_sha256") != self.metadata.checkpoint_sha256:
            raise ValueError("Replay model identity mismatch")
        config = validate_config(record["config"])
        if config["precision"] != self._config["precision"]:
            raise ValueError("Replay precision mismatch")
        prompt_ids = record.get("prompt_ids")
        if not isinstance(prompt_ids, list) or not prompt_ids or len(prompt_ids) > config["effective_context"]:
            raise ValueError("Replay requires an opted-in prompt token record")
        with self._local_model() as (model, tokenizer, _, eos_id, _):
            original = self._config
            try:
                self._config = config
                options = self._generation_options(tokenizer, eos_id)
            finally:
                self._config = original
            seed = settings.get("seed")
            if type(seed) is not int or not -(2**63) <= seed < 2**64:
                raise ValueError("Invalid replay seed")
            attempt_index = settings.get("attempt_index", 0)
            if type(attempt_index) is not int or not 0 <= attempt_index < max(config["candidate_count"], 1 + config["quality_retry"]):
                raise ValueError("Invalid replay attempt index")
            if config["quality_retry"] and attempt_index == 1:
                options.update(adaptive=None, no_repeat_ngram_size=max(3, options["no_repeat_ngram_size"]),
                               repetition_penalty=max(1.12, options["repetition_penalty"]))
            text, ids, reason = generate_text(model, prompt_ids, tokenizer, seed=seed, **options)
        return {"provenance": "native_replay", "generated_ids": ids, "text": text, "reason": reason,
                "token_parity": ids == record.get("generated_ids")}

    def _handle_command(self, command):
        result = {"success": True, "route": "command", "provenance": "application",
                  "result": {"command": command.removeprefix("/")}}
        if command == "/reset":
            self.conversation.clear()
            self._previous_calculation = None
            result["text"] = "Conversation history and tool reference cleared."
        elif command == "/help":
            result["text"] = get_help_text() + "\n/math JSON runs bounded algebra, statistics, conversions, and linear algebra."
        elif command == "/quit":
            result.update(text="Goodbye!", should_exit=True)
        elif command == "/settings":
            result["result"]["config"] = self.config
            result["text"] = json.dumps(self.config, indent=2)
        elif command == "/config":
            result["result"]["inventory"] = generate_config_inventory()
            result["text"] = json.dumps(result["result"]["inventory"], indent=2)
        elif command.startswith("/mode "):
            mode = command.split(maxsplit=1)[1]
            try:
                self._update_config({"prompt_mode": mode, "raw_continuation": False})
            except ValueError as error:
                return _error("INVALID_MODE", str(error))
            result["result"].update(command="mode", mode=mode)
            result["text"] = f"Mode changed to {mode}."
        return result

    def run_cli(self):
        print(f"LifeLM v0.2 · {self.metadata.name} · {self.metadata.parameter_count:,} parameters")
        print("Type /help for commands, /quit to exit.")
        while True:
            try:
                query = input("You: ")
                if not query.strip():
                    continue
                if self._config["stream_tokens"]:
                    provisional = ""
                    for event in self.stream_input(query):
                        if event["event"] == "final":
                            result = event["result"]
                        else:
                            provisional = provisional[:event["replace_from"]] + event["text"]
                            print("\rLifeLM: " + provisional.replace("\n", " ") + "\033[K", end="", flush=True)
                    if provisional:
                        print()
                    else:
                        print(f"LifeLM: {result['text']}")
                else:
                    result = self.process_input(query)
                    print(f"LifeLM [{result['route']}]: {result['text']}")
                if result.get("should_exit"):
                    break
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break


def create_app(config: Optional[dict[str, Any]] = None) -> LifeLMApplication:
    return LifeLMApplication(config)


def main():
    parser = argparse.ArgumentParser(description="LifeLM v0.2 local application")
    parser.add_argument("--preset", choices=PRESETS, default="default_optimized")
    parser.add_argument("--model", choices=["fcl03_final", "fcl03_s075"])
    parser.add_argument("--mode", choices=["chat", "qa", "raw", "native", "definition", "worked_solution", "few_shot", "grounded"])
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--show-config", action="store_true")
    args = parser.parse_args()
    if args.show_config:
        print(json.dumps(generate_config_inventory(), indent=2))
        return
    config = get_preset(args.preset)
    if args.config:
        config = config_from_json(args.config.read_text())  # A file defines a complete versioned profile.
    overrides = dict(checkpoint=args.model, temperature=args.temperature, max_new_tokens=args.max_tokens,
                     repetition_penalty=args.repetition_penalty, intra_op_threads=args.threads)
    if args.mode and args.mode != "native":
        overrides["prompt_mode"] = args.mode
    if args.native_only or args.mode == "native":
        overrides["native_only_mode"] = True
    if args.no_tools:
        overrides.update(calculator_enabled=False, lookup_enabled=False)
    create_app(merge_configs(config, {k: v for k, v in overrides.items() if v is not None})).run_cli()


if __name__ == "__main__":
    main()
