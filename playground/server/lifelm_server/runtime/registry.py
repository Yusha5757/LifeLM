import json
import jsonschema
from pathlib import Path
from typing import Any
from dataclasses import dataclass

from .protocol import RuntimeError_


@dataclass(frozen=True)
class RegistryModel:
    model_id: str
    runtime_alias: str
    eval_id: str
    display_name: str
    family: str
    stage: str
    description: str
    architecture: str
    parameter_count: int
    arch_config: dict[str, Any]
    tokenizer_id: str
    context_ceiling: int
    precision: str
    artifact: dict[str, Any]
    status: str
    status_reason: str | None
    capabilities: dict[str, Any]
    disabled_fields: dict[str, str]
    research: dict[str, bool]
    approved_for_public: bool


@dataclass(frozen=True)
class RegistryTokenizer:
    tokenizer_id: str
    filename: str
    sha256: str
    vocab_size: int
    eos_id: int


class RegistryError(RuntimeError_):
    code = "registry_error"


class Registry:
    def __init__(self, registry_path: str | Path, schema_path: str | Path):
        self.registry_path = Path(registry_path)
        self.schema_path = Path(schema_path)
        self._data: dict[str, Any] = {}
        self._models: dict[str, RegistryModel] = {}
        self._tokenizers: dict[str, RegistryTokenizer] = {}
        self._load()

    def _load(self) -> None:
        with self.schema_path.open() as f:
            schema = json.load(f)
        with self.registry_path.open() as f:
            self._data = json.load(f)
        jsonschema.validate(self._data, schema)

        # Check for duplicate model_ids and runtime_aliases
        seen_ids = set()
        seen_aliases = set()
        for m in self._data["models"]:
            if m["model_id"] in seen_ids:
                raise RegistryError(f"Duplicate model_id: {m['model_id']}")
            if m["runtime_alias"] in seen_aliases:
                raise RegistryError(f"Duplicate runtime_alias: {m['runtime_alias']}")
            seen_ids.add(m["model_id"])
            seen_aliases.add(m["runtime_alias"])

            self._models[m["model_id"]] = RegistryModel(**m)

        for t in self._data["tokenizers"]:
            if t["tokenizer_id"] in self._tokenizers:
                raise RegistryError("Duplicate tokenizer ID")
            self._tokenizers[t["tokenizer_id"]] = RegistryTokenizer(**t)
        for model in self._models.values():
            if model.tokenizer_id not in self._tokenizers:
                raise RegistryError("Unknown model tokenizer")
            if model.runtime_alias in self._models and model.runtime_alias != model.model_id:
                raise RegistryError("Alias collides with canonical model ID")

    @property
    def registry_version(self) -> str:
        return self._data["registry_version"]

    @property
    def models(self) -> dict[str, RegistryModel]:
        return self._models

    @property
    def tokenizers(self) -> dict[str, RegistryTokenizer]:
        return self._tokenizers

    def get_model(self, model_id: str) -> RegistryModel:
        """Resolve model_id or runtime_alias to RegistryModel."""
        if model_id in self._models:
            return self._models[model_id]
        for m in self._models.values():
            if m.runtime_alias == model_id:
                return m
        raise RegistryError(f"Unknown model_id or runtime_alias: {model_id}")

    def get_tokenizer(self, tokenizer_id: str) -> RegistryTokenizer:
        if tokenizer_id not in self._tokenizers:
            raise RegistryError(f"Unknown tokenizer_id: {tokenizer_id}")
        return self._tokenizers[tokenizer_id]

    def catalog_entries(self) -> list[dict[str, Any]]:
        """Return public catalog entries (B2.4) with runtime_state placeholder."""
        entries = []
        for model in self._models.values():
            entries.append(self._to_catalog_entry(model))
        return entries

    def _to_catalog_entry(self, model: RegistryModel) -> dict[str, Any]:
        artifact = model.artifact
        return {
            "model_id": model.model_id,
            "runtime_alias": model.runtime_alias,
            "display_name": model.display_name,
            "family": model.family,
            "stage": model.stage,
            "description": model.description,
            "parameter_count": model.parameter_count,
            "tokenizer_id": model.tokenizer_id,
            "context_ceiling": model.context_ceiling,
            "precision": model.precision,
            "artifact_sha256": artifact.get("sha256"),
            "registry_version": self.registry_version,
            "status": model.status,
            "status_reason": model.status_reason,
            "runtime_state": "cold",  # Updated by runtime
            "is_default": model.model_id == "final",
            "capabilities": model.capabilities,
            "disabled_fields": model.disabled_fields,
            "research": model.research,
        }

    def canonicalize(self, model_id: str) -> str:
        """Convert runtime_alias to canonical model_id."""
        if model_id in self._models:
            return model_id
        for m in self._models.values():
            if m.runtime_alias == model_id:
                return m.model_id
        raise RegistryError(f"Unknown model identifier: {model_id}")

    def is_alias(self, model_id: str) -> bool:
        return model_id not in self._models and any(m.runtime_alias == model_id for m in self._models.values())


def load_registry(registry_path: str | Path, schema_path: str | Path) -> Registry:
    return Registry(registry_path, schema_path)