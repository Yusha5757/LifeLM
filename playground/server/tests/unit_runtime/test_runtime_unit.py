#!/usr/bin/env python3
"""
Unit tests for LifeLM Runtime components (FIXTURE-based, no real weights).
"""

import json
import tempfile
import threading
from pathlib import Path

import pytest

from playground.server.lifelm_server.runtime.registry import load_registry, RegistryError
from playground.server.lifelm_server.runtime.artifacts import ArtifactStore, ArtifactError
from playground.server.lifelm_server.runtime.loader import _tensor_identity_hash
from playground.server.lifelm_server.runtime.pool import ModelPool, ModelState, PoolBusy, ModelLoadFailed
from playground.server.lifelm_server.runtime.incremental_decode import IncrementalDecoder
from playground.server.lifelm_server.runtime.protocol import RuntimeService, CancelToken, EventSink, ValidationResult, PaneRunRequest, PaneResult


class MockCancelToken:
    def __init__(self):
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True


class MockEventSink:
    def __init__(self):
        self.events = []

    def phase(self, name: str) -> None:
        self.events.append(("phase", name))

    def prompt(self, info: dict) -> None:
        self.events.append(("prompt", info))

    def route(self, info: dict) -> None:
        self.events.append(("route", info))

    def tool_result(self, info: dict) -> None:
        self.events.append(("tool_result", info))

    def delta(self, text: str, token_ids: list | None, provenance: str, *, replace_from: int) -> None:
        self.events.append(("delta", text, token_ids, provenance, replace_from))

    def diagnostic(self, step: dict) -> None:
        self.events.append(("diagnostic", step))


class TestRegistry:
    def test_load_registry(self):
        registry_path = Path(__file__).parents[3] / "registry" / "registry.json"
        schema_path = Path(__file__).parents[3] / "registry" / "registry.schema.json"
        registry = load_registry(registry_path, schema_path)
        assert registry.registry_version == "1.0.0"
        assert len(registry.models) == 17

    def test_canonicalize(self):
        registry_path = Path(__file__).parents[3] / "registry" / "registry.json"
        schema_path = Path(__file__).parents[3] / "registry" / "registry.schema.json"
        registry = load_registry(registry_path, schema_path)

        assert registry.canonicalize("final") == "final"
        assert registry.canonicalize("fcl03_final") == "final"
        assert registry.canonicalize("s075") == "s075"
        assert registry.canonicalize("fcl03_s075") == "s075"

    def test_alias_detection(self):
        registry_path = Path(__file__).parents[3] / "registry" / "registry.json"
        schema_path = Path(__file__).parents[3] / "registry" / "registry.schema.json"
        registry = load_registry(registry_path, schema_path)

        assert registry.is_alias("fcl03_final") is True
        assert registry.is_alias("fcl03_s075") is True
        assert registry.is_alias("final") is False
        assert registry.is_alias("s075") is False

    def test_get_model(self):
        registry_path = Path(__file__).parents[3] / "registry" / "registry.json"
        schema_path = Path(__file__).parents[3] / "registry" / "registry.schema.json"
        registry = load_registry(registry_path, schema_path)

        model = registry.get_model("final")
        assert model.model_id == "final"
        assert model.runtime_alias == "fcl03_final"
        assert model.parameter_count == 99631744

    def test_unknown_model(self):
        registry_path = Path(__file__).parents[3] / "registry" / "registry.json"
        schema_path = Path(__file__).parents[3] / "registry" / "registry.schema.json"
        registry = load_registry(registry_path, schema_path)

        with pytest.raises(RegistryError):
            registry.get_model("nonexistent")


class TestArtifactStore:
    def test_resolve_existing_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            test_file = model_dir / "test.safetensors"
            test_file.write_bytes(b"test content")

            store = ArtifactStore(model_dir)
            info = store.resolve("test.safetensors")
            assert info.path == test_file
            assert info.size_bytes == 12

    def test_resolve_missing_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ArtifactStore(Path(tmpdir))
            with pytest.raises(ArtifactError):
                store.resolve("missing.safetensors")

    def test_resolve_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ArtifactStore(Path(tmpdir))
            with pytest.raises(ArtifactError):
                store.resolve("../etc/passwd")
            with pytest.raises(ArtifactError):
                store.resolve("/absolute/path")

    def test_unsupported_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            test_file = model_dir / "test.pt"
            test_file.write_bytes(b"test")

            store = ArtifactStore(model_dir)
            with pytest.raises(ArtifactError):
                store.resolve("test.pt")


class TestTensorIdentityHash:
    def test_identity_hash(self):
        import torch
        state_dict = {
            "a.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "b.bias": torch.tensor([1.0, 2.0]),
        }
        hash1 = _tensor_identity_hash(state_dict)
        hash2 = _tensor_identity_hash(state_dict)
        assert hash1 == hash2

        # Different tensor -> different hash
        state_dict2 = {
            "a.weight": torch.tensor([[1.0, 2.0], [3.0, 5.0]]),  # Different value
            "b.bias": torch.tensor([1.0, 2.0]),
        }
        hash3 = _tensor_identity_hash(state_dict2)
        assert hash1 != hash3


class TestIncrementalDecoder:
    def test_ascii_text(self):
        class MockTokenizer:
            def decode(self, ids):
                return "".join(chr(i) for i in ids if i < 128)

        decoder = IncrementalDecoder(MockTokenizer())
        chunks = []
        for c in "Hello":
            chunk = decoder.add_token(ord(c))
            if chunk:
                chunks.append(chunk)
        chunks.append(decoder.finalize())
        assert "".join(chunks) == "Hello"

    def test_incremental_emission(self):
        class MockTokenizer:
            def decode(self, ids):
                return "".join(chr(i) for i in ids if i < 128)

        decoder = IncrementalDecoder(MockTokenizer())
        chunks = []
        for c in "Hello":
            chunk = decoder.add_token(ord(c))
            if chunk:
                chunks.append(chunk)
        chunks.append(decoder.finalize())
        assert "".join(chunks) == "Hello"


class TestProtocol:
    def test_validation_result(self):
        result = ValidationResult(
            valid=True,
            effective_config={"temperature": 0.0},
            changed_from_default=[],
        )
        assert result.valid is True

    def test_pane_run_request(self):
        req = PaneRunRequest(
            pane_id="a",
            model_id="final",
            config={"temperature": 0.0},
            history=[],
            user_input="test",
            run_id="run_123",
        )
        assert req.pane_id == "a"

    def test_pane_result(self):
        result = PaneResult(
            provenance="native",
            final_text="test",
            segments=[{"text": "test", "provenance": "native"}],
            stop_reason="eos",
            partial=False,
            counts={"prompt_tokens": 5, "generated_tokens": 3, "context_used": 8, "context_limit": 2048},
            metrics={"total_ms": 100, "prefill_ms": 10, "decode_ms": 90, "prefill_tokens_per_s": 500, "decode_tokens_per_s": 33.3},
            repetition={"repeated_4gram_fraction": 0.0, "guard_triggered": False},
            seed_used=42,
            routing={"route": "native"},
            model={"model_id": "final"},
        )
        assert result.provenance == "native"


# Integration test with a tiny fake model
class TestRuntimeConformance:
    """Test RuntimeService conformance with a fake model."""

    def test_fake_runtime_structure(self):
        """Verify all required methods exist on the protocol."""
        required_methods = [
            "catalog", "config_schema", "default_config", "presets",
            "validate", "tokenize", "preview_prompt", "run_pane",
            "resident", "health", "close",
        ]
        for method in required_methods:
            assert hasattr(RuntimeService, method) or method in ["contract_version", "registry_version"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])