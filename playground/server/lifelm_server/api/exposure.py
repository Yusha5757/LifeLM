import json
from pathlib import Path
from typing import Any


def load_config_exposure(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def load_public_limits(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def filter_config_for_exposure(config: dict[str, Any], exposure: dict[str, Any], mode: str = "public") -> dict[str, Any]:
    """Filter config to only include fields allowed by exposure class."""
    allowed_classes = {"basic", "advanced", "experimental", "display_only"}
    if mode == "local":
        allowed_classes.add("local_only")

    result = {}
    for key, value in config.items():
        if key in exposure:
            field_info = exposure[key]
            if field_info.get("class") in allowed_classes:
                result[key] = value
    return result


def apply_public_limits(config: dict[str, Any], limits: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply public limits to config, return (filtered_config, errors)."""
    errors = []

    # Check max_new_tokens
    max_new = config.get("max_new_tokens", 96)
    if max_new > limits.get("max_new_tokens", 160):
        errors.append({
            "path": "max_new_tokens",
            "code": "limit_exceeded",
            "message": f"max_new_tokens exceeds limit of {limits['max_new_tokens']}",
            "limit": limits["max_new_tokens"],
            "value": max_new,
        })

    # Check candidate_count
    candidate_count = config.get("candidate_count", 1)
    if candidate_count > limits.get("candidate_count", 2):
        errors.append({
            "path": "candidate_count",
            "code": "limit_exceeded",
            "message": f"candidate_count exceeds limit of {limits['candidate_count']}",
            "limit": limits["candidate_count"],
            "value": candidate_count,
        })

    # Check temperature
    temperature = config.get("temperature", 0.0)
    if temperature > limits.get("temperature_max", 2.0):
        errors.append({
            "path": "temperature",
            "code": "limit_exceeded",
            "message": f"temperature exceeds limit of {limits['temperature_max']}",
            "limit": limits["temperature_max"],
            "value": temperature,
        })

    # Check diagnostic_top_k
    diag_top_k = config.get("collect_top_k", 0)
    if diag_top_k > limits.get("diagnostic_top_k", 10):
        errors.append({
            "path": "collect_top_k",
            "code": "limit_exceeded",
            "message": f"collect_top_k exceeds limit of {limits['diagnostic_top_k']}",
            "limit": limits["diagnostic_top_k"],
            "value": diag_top_k,
        })

    # Check diagnostic_steps
    diag_steps = config.get("diagnostic_steps", 8)
    if diag_steps > limits.get("diagnostic_steps", 16):
        errors.append({
            "path": "diagnostic_steps",
            "code": "limit_exceeded",
            "message": f"diagnostic_steps exceeds limit of {limits['diagnostic_steps']}",
            "limit": limits["diagnostic_steps"],
            "value": diag_steps,
        })

    # Check lookup_top_k
    lookup_k = config.get("lookup_top_k", 3)
    if lookup_k > limits.get("lookup_top_k", 5):
        errors.append({
            "path": "lookup_top_k",
            "code": "limit_exceeded",
            "message": f"lookup_top_k exceeds limit of {limits['lookup_top_k']}",
            "limit": limits["lookup_top_k"],
            "value": lookup_k,
        })

    # Check calculator_decimal_precision
    calc_prec = config.get("calculator_decimal_precision", 34)
    if calc_prec > limits.get("calculator_decimal_precision", 50):
        errors.append({
            "path": "calculator_decimal_precision",
            "code": "limit_exceeded",
            "message": f"calculator_decimal_precision exceeds limit of {limits['calculator_decimal_precision']}",
            "limit": limits["calculator_decimal_precision"],
            "value": calc_prec,
        })

    # Check decimal_places
    dec_places = config.get("decimal_places", 10)
    if dec_places > limits.get("decimal_places", 30):
        errors.append({
            "path": "decimal_places",
            "code": "limit_exceeded",
            "message": f"decimal_places exceeds limit of {limits['decimal_places']}",
            "limit": limits["decimal_places"],
            "value": dec_places,
        })

    # Check max_quoted_passages
    max_quoted = config.get("max_quoted_passages", 3)
    if max_quoted > limits.get("max_quoted_passages", 5):
        errors.append({
            "path": "max_quoted_passages",
            "code": "limit_exceeded",
            "message": f"max_quoted_passages exceeds limit of {limits['max_quoted_passages']}",
            "limit": limits["max_quoted_passages"],
            "value": max_quoted,
        })

    # Check max_evidence_tokens
    max_ev = config.get("max_evidence_tokens", 384)
    if max_ev > limits.get("max_evidence_tokens", 384):
        errors.append({
            "path": "max_evidence_tokens",
            "code": "limit_exceeded",
            "message": f"max_evidence_tokens exceeds limit of {limits['max_evidence_tokens']}",
            "limit": limits["max_evidence_tokens"],
            "value": max_ev,
        })

    # Check logit_bias_entries
    logit_bias = config.get("logit_bias", {})
    if len(logit_bias) > limits.get("logit_bias_entries", 16):
        errors.append({
            "path": "logit_bias",
            "code": "limit_exceeded",
            "message": f"logit_bias entries exceed limit of {limits['logit_bias_entries']}",
            "limit": limits["logit_bias_entries"],
            "value": len(logit_bias),
        })

    # Check token_list_len for banned/allowed/forced_token_ids
    for key in ["banned_tokens", "allowed_tokens", "forced_token_ids"]:
        tokens = config.get(key) or []
        if len(tokens) > limits.get("token_list_len", 64):
            errors.append({
                "path": key,
                "code": "limit_exceeded",
                "message": f"{key} length exceeds limit of {limits['token_list_len']}",
                "limit": limits["token_list_len"],
                "value": len(tokens),
            })

    # Check stop_strings
    stop_strings = config.get("custom_stop_strings", [])
    if len(stop_strings) > limits.get("stop_strings", {}).get("count", 4):
        errors.append({
            "path": "custom_stop_strings",
            "code": "limit_exceeded",
            "message": f"custom_stop_strings count exceeds limit",
            "limit": limits.get("stop_strings", {}).get("count", 4),
            "value": len(stop_strings),
        })
    for s in stop_strings:
        if len(s) > limits.get("stop_strings", {}).get("chars", 32):
            errors.append({
                "path": "custom_stop_strings",
                "code": "limit_exceeded",
                "message": f"custom_stop_strings item exceeds char limit",
                "limit": limits.get("stop_strings", {}).get("chars", 32),
                "value": len(s),
            })

    # Check few_shot_pairs
    few_shot = config.get("few_shot_examples", [])
    if len(few_shot) > limits.get("few_shot_pairs", 3):
        errors.append({
            "path": "few_shot_examples",
            "code": "limit_exceeded",
            "message": f"few_shot_examples count exceeds limit",
            "limit": limits.get("few_shot_pairs", 3),
            "value": len(few_shot),
        })

    # Check answer_options
    answer_opts = config.get("answer_options", [])
    if len(answer_opts) > limits.get("answer_options_count", 4):
        errors.append({
            "path": "answer_options",
            "code": "limit_exceeded",
            "message": f"answer_options count exceeds limit of {limits['answer_options_count']}",
            "limit": limits["answer_options_count"],
            "value": len(answer_opts),
        })

    for key, cap_key in (("time_limit", "time_limit_s"), ("effective_context", "effective_context"), ("diagnostic_top_k", "diagnostic_top_k")):
        value = config.get(key)
        if value is not None and value > limits[cap_key]:
            errors.append({"path":key,"code":"limit_exceeded","message":f"{key} exceeds policy limit"})
    for key, cap in (("system_prefix", limits["system_prefix_chars"]), *[(k,limits["template_field_chars"]) for k in ("user_prefix","assistant_prefix","assistant_prefix_final","turn_separator","answer_prefix")]):
        if len(config.get(key, "")) > cap:
            errors.append({"path":key,"code":"limit_exceeded","message":f"{key} exceeds text limit"})
    if any(len(part)>limits["few_shot_chars_each"] for pair in few_shot for part in pair):
        errors.append({"path":"few_shot_examples","code":"limit_exceeded","message":"Example exceeds text limit"})
    if any(len(option)>limits["answer_option_chars"] for option in answer_opts):
        errors.append({"path":"answer_options","code":"limit_exceeded","message":"Answer option exceeds text limit"})

    # Check work_tokens_per_run (approximate)
    work_tokens = max_new * max(candidate_count, 1)
    if work_tokens > limits.get("work_tokens_per_run", 320):
        errors.append({
            "path": "config",
            "code": "limit_exceeded",
            "message": f"work_tokens_per_run ({work_tokens}) exceeds limit of {limits['work_tokens_per_run']}",
            "limit": limits["work_tokens_per_run"],
            "value": work_tokens,
        })

    return config, errors


def sanitize_config_for_public(config: dict[str, Any], exposure: dict[str, Any]) -> dict[str, Any]:
    """Return only public-facing config fields."""
    return filter_config_for_exposure(config, exposure, mode="public")


def sanitize_error_for_public(error: dict[str, Any]) -> dict[str, Any]:
    """Sanitize error response for public API."""
    # Remove internal details
    sanitized = {k: v for k, v in error.items() if k != "details"}
    if "details" in error:
        sanitized["details"] = [
            {k: v for k, v in d.items() if k not in ["internal_stack_trace"]}
            for d in error["details"]
        ]
    return sanitized