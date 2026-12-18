"""Single source of truth for the FCL-03 configuration.

The JSON file is validated strictly: unknown keys are rejected, all objective
coefficient sets must sum to 1.0 (within tolerance), the answer-token mixture
must sum to 1.0, and the frozen architecture invariants must match the known
LifeLM values.  Nothing in the training code re-declares a hyperparameter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ALLOWED_TOP = {
    "schema_version", "campaign_id", "created_utc", "campaign", "model",
    "serialization", "objective", "optimizer", "distributed", "context",
    "data", "controller", "evaluation", "paths",
}

REQUIRED_TOP = ALLOWED_TOP - {"created_utc"}


class ConfigError(ValueError):
    pass


def _get(mapping: Mapping[str, Any], dotted: str) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ConfigError(f"missing configuration key: {dotted}")
        node = node[part]
    return node


def _sum_close(values: Mapping[str, float], tolerance: float) -> bool:
    return abs(sum(float(v) for v in values.values()) - 1.0) <= tolerance


@dataclass(frozen=True)
class Config:
    raw: dict
    path: Path

    def __getitem__(self, key: str) -> Any:
        return _get(self.raw, key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return _get(self.raw, key)
        except ConfigError:
            return default

    # Frequently used views -------------------------------------------------
    @property
    def model_config(self) -> dict:
        return dict(self.raw["model"]["config"])

    @property
    def capability_codes(self) -> list[str]:
        return list(self.raw["data"]["capability_codes"])

    @property
    def answer_mixture(self) -> dict[str, float]:
        return dict(self.raw["data"]["answer_token_mixture"])

    @property
    def eos_id(self) -> int:
        return int(self.raw["model"]["eos_token_id"])

    @property
    def base_sha256(self) -> str:
        return self.raw["model"]["base_sha256"]

    @property
    def tokenizer_sha256(self) -> str:
        return self.raw["model"]["tokenizer_sha256"]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration not found: {path}") from exc
    validate_config(raw)
    return Config(raw=raw, path=path)


def validate_config(raw: dict) -> None:
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be an object")
    unknown = set(raw) - ALLOWED_TOP
    if unknown:
        raise ConfigError(f"unknown top-level configuration keys: {sorted(unknown)}")
    missing = REQUIRED_TOP - set(raw)
    if missing:
        raise ConfigError(f"missing top-level configuration keys: {sorted(missing)}")

    tolerance = float(_get(raw, "objective.coefficient_tolerance"))
    for name in ("primary", "fallback", "protected", "prose_free"):
        coeffs = _get(raw, f"objective.{name}")
        for key in ("sft", "replay", "prose"):
            if key not in coeffs:
                raise ConfigError(f"objective.{name} missing {key}")
            if float(coeffs[key]) < 0.0:
                raise ConfigError(f"objective.{name}.{key} must be non-negative")
        if not _sum_close(coeffs, tolerance):
            raise ConfigError(f"objective.{name} coefficients do not sum to 1.0")

    mixture = _get(raw, "data.answer_token_mixture")
    if not _sum_close(mixture, 1e-6):
        raise ConfigError("data.answer_token_mixture must sum to 1.0")
    capabilities = _get(raw, "data.capability_codes")
    if set(mixture) != set(capabilities):
        raise ConfigError("answer_token_mixture keys must equal capability_codes")

    model = _get(raw, "model.config")
    expected = {
        "vocab_size": 16384,
        "d_model": 640,
        "num_heads": 10,
        "transformer_blocks": 16,
        "context_length": 2048,
    }
    if model != expected:
        raise ConfigError(f"frozen architecture mismatch: {model!r} != {expected!r}")
    if int(_get(raw, "model.expected_parameter_count")) != 99_631_744:
        raise ConfigError("expected_parameter_count must be 99631744")
    if int(_get(raw, "model.eos_token_id")) != 0:
        raise ConfigError("EOS token id must be 0")
    if len(_get(raw, "model.base_sha256")) != 64:
        raise ConfigError("base_sha256 must be a full SHA-256 hex digest")
    if len(_get(raw, "model.tokenizer_sha256")) != 64:
        raise ConfigError("tokenizer_sha256 must be a full SHA-256 hex digest")

    dist = _get(raw, "distributed")
    mb = int(dist["sft_microbatch_per_gpu"])
    acc = int(dist["sft_accum_steps"])
    world = int(dist["world_size"])
    if mb * acc * world != int(dist["sft_global_batch_sequences"]):
        raise ConfigError(
            "microbatch * accumulation * world_size must equal the global SFT batch"
        )
    if int(dist["sft_global_batch_sequences"]) % world != 0:
        raise ConfigError("global SFT batch must be divisible by world size")
    if int(dist["replay_windows_global"]) % world != 0:
        raise ConfigError("global replay windows must be divisible by world size")
    per_rank_windows = int(dist["replay_windows_global"]) // world
    if per_rank_windows % len(_get(raw, "data.replay_domains")) != 0:
        raise ConfigError("replay windows per rank must divide evenly across domains")
    if int(dist.get("prose_windows_global", 2)) % world != 0:
        raise ConfigError("prose windows must be divisible by world size")
    for capability, weights in _get(raw, "data.source_mixture").items():
        if capability not in capabilities:
            raise ConfigError(f"source_mixture has unknown capability {capability}")
        if not weights or any(float(value) < 0 for value in weights.values()):
            raise ConfigError(f"source_mixture[{capability}] must be non-negative")
        if not _sum_close(weights, 1e-6):
            raise ConfigError(f"source_mixture[{capability}] must sum to 1.0")
        for source in weights:
            if source not in _get(raw, "data.per_source_reuse_caps"):
                raise ConfigError(f"source_mixture source lacks a declared reuse cap: {source}")

    sched = _get(raw, "campaign")
    if not (0 < int(sched["training_deadline_minute"]) < int(sched["hard_deadline_minutes"])):
        raise ConfigError("training deadline must fall inside the hard deadline")
    if int(sched["final_eval_deadline_minute"]) > int(sched["hard_deadline_minutes"]):
        raise ConfigError("final evaluation must end before the hard deadline")
    tier_b = sched["tier_b_times_minutes"]
    tier_c = sched["tier_c_times_minutes"]
    if (not tier_b or tier_b != sorted(set(tier_b)) or tier_c != sorted(set(tier_c))
            or any(type(p) is not int or not 0 < p <= sched["training_deadline_minute"] for p in tier_b)
            or not set(tier_c) <= set(tier_b)):
        raise ConfigError("Tier B minutes must be ordered integers and include all Tier C checks")

    controller = _get(raw, "controller")
    ret = controller["retention"]
    if not (
        float(ret["formal_gate_max_drift"])
        < float(ret["severe_drift"])
    ):
        raise ConfigError("severe retention threshold must exceed formal gate")
    if not (
        float(ret["early_warning_band_low"])
        < float(ret["early_warning_single"])
        < float(ret["severe_drift"])
    ):
        raise ConfigError("early-warning thresholds must be ordered")

    lengths = _get(raw, "data.answer_length")
    if int(lengths["overall_median_min"]) > int(lengths["overall_median_max"]):
        raise ConfigError("answer median bounds are inverted")
    if int(lengths["max_answer_tokens"]) > int(_get(raw, "serialization.max_sequence_tokens")):
        raise ConfigError("answer cap cannot exceed the sequence cap")

    if _get(raw, "schema_version") != "fcl03-config-1.0.0":
        raise ConfigError("unsupported configuration schema")


def resolve_paths(config: Config, root: str | Path) -> dict[str, Path]:
    root = Path(root)
    return {key: (root / rel) for key, rel in config.raw["paths"].items()}
