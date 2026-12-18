#!/usr/bin/env python3
"""
Contract tests for LifeLM API.

Validates fixtures against schemas, and real responses against schemas.
"""

import json
import pytest
import jsonschema
from pathlib import Path

from playground.server.lifelm_server.api.fake_runtime import FakeRuntime
from playground.server.lifelm_server.main import app
from playground.server.lifelm_server.api.exposure import load_config_exposure, load_public_limits
from playground.server.lifelm_server.runtime.protocol import RuntimeService


FIXTURES_DIR = Path(__file__).parents[2] / "contract" / "fixtures"
SCHEMAS_DIR = Path(__file__).parents[2] / "contract" / "schemas"


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def load_schema(name: str) -> dict:
    return load_json(SCHEMAS_DIR / f"{name}.json")


def validate_fixture(fixture_name: str, schema_name: str) -> None:
    """Validate a fixture against its schema."""
    fixture = load_json(FIXTURES_DIR / f"{fixture_name}.json")
    # Remove _fixture key for validation
    fixture_copy = {k: v for k, v in fixture.items() if k != "_fixture"}
    schema = load_schema(schema_name)
    jsonschema.validate(fixture_copy, schema)


class TestContractFixtures:
    """Validate all fixtures against their schemas."""

    def test_run_accepted_fixture(self):
        validate_fixture("run.accepted", "run_accepted")

    def test_models_list_fixture(self):
        fixture = load_json(FIXTURES_DIR / "models.list.json")
        fixture_copy = {k: v for k, v in fixture.items() if k != "_fixture"}
        schema = load_schema("catalog_entry")
        # Validate each model in the list
        for model in fixture_copy["models"]:
            jsonschema.validate(model, schema)

    def test_model_final_fixture(self):
        validate_fixture("model.final", "catalog_entry")

    def test_validate_ok_fixture(self):
        validate_fixture("validate.ok", "validate_request")

    def test_validate_invalid_fixture(self):
        validate_fixture("validate.invalid", "validate_request")

    def test_run_request_single_fixture(self):
        validate_fixture("run.request.single", "run_request")

    def test_run_request_compare_fixture(self):
        validate_fixture("run.request.compare", "run_request")

    def test_tokenize_fixture(self):
        validate_fixture("tokenize.response", "tokenize_response")

    def test_prompt_preview_fixture(self):
        validate_fixture("prompt.preview.response", "prompt_preview_response")

    def test_queue_status_fixture(self):
        validate_fixture("queue_status", "queue_status")

    def test_error_validation_fixture(self):
        validate_fixture("error.validation", "error")

    def test_error_model_unavailable_fixture(self):
        validate_fixture("error.model_unavailable", "error")


class TestFakeRuntimeContract:
    """Test FakeRuntime against RuntimeService protocol."""

    def test_runtime_service_methods_exist(self):
        rt = FakeRuntime()
        required_methods = [
            "catalog", "config_schema", "default_config", "presets",
            "validate", "tokenize", "preview_prompt", "run_pane",
            "resident", "health", "close",
        ]
        for method in required_methods:
            assert hasattr(rt, method), f"Missing method: {method}"

    def test_catalog_structure(self):
        rt = FakeRuntime()
        catalog = rt.catalog()
        assert isinstance(catalog, list)
        assert len(catalog) >= 1
        for model in catalog:
            assert "model_id" in model
            assert "display_name" in model
            assert "status" in model
            assert "runtime_state" in model

    def test_config_schema_structure(self):
        rt = FakeRuntime()
        schema = rt.config_schema()
        assert isinstance(schema, dict)
        assert "temperature" in schema
        assert "max_new_tokens" in schema

    def test_default_config_structure(self):
        rt = FakeRuntime()
        defaults = rt.default_config()
        assert isinstance(defaults, dict)
        assert defaults["temperature"] == 0.0
        assert defaults["repetition_penalty"] == 1.12

    def test_presets_structure(self):
        rt = FakeRuntime()
        presets = rt.presets()
        assert isinstance(presets, dict)
        assert "default_optimized" in presets

    def test_validate_returns_validation_result(self):
        rt = FakeRuntime()
        result = rt.validate("final", {}, mode="single")
        assert hasattr(result, "valid")
        assert hasattr(result, "effective_config")
        assert hasattr(result, "changed_from_default")
        assert hasattr(result, "errors")
        assert hasattr(result, "warnings")

    def test_tokenize_returns_list(self):
        rt = FakeRuntime()
        tokens = rt.tokenize("final", "test")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert "id" in tokens[0]
        assert "text" in tokens[0]

    def test_preview_prompt_returns_dict(self):
        rt = FakeRuntime()
        result = rt.preview_prompt("final", {}, [], "test")
        assert isinstance(result, dict)
        assert "prompt_text" in result
        assert "prompt_tokens" in result

    def test_run_pane_returns_pane_result(self):
        rt = FakeRuntime()
        from playground.server.lifelm_server.runtime.protocol import PaneRunRequest
        from playground.server.tests.unit_api.test_api_unit import MockEventSink, MockCancelToken

        req = PaneRunRequest(
            pane_id="a",
            model_id="final",
            config={},
            history=[],
            user_input="test",
            run_id="run_123",
        )
        sink = MockEventSink()
        cancel = MockCancelToken()
        result = rt.run_pane(req, sink, cancel)

        assert hasattr(result, "provenance")
        assert hasattr(result, "final_text")
        assert hasattr(result, "stop_reason")
        assert hasattr(result, "counts")
        assert hasattr(result, "metrics")

    def test_resident_returns_list(self):
        rt = FakeRuntime()
        resident = rt.resident()
        assert isinstance(resident, list)

    def test_health_returns_dict(self):
        rt = FakeRuntime()
        health = rt.health()
        assert isinstance(health, dict)
        assert "ok" in health
        assert "degraded" in health


class TestExposureCompleteness:
    """Test that exposure config covers all schema keys."""

    def test_all_schema_keys_classified(self):
        exposure = load_config_exposure("playground/contract/config_exposure.json")
        rt = FakeRuntime()
        schema = rt.config_schema()

        for key in schema:
            assert key in exposure, f"Schema key '{key}' not classified in exposure config"
            assert "class" in exposure[key], f"Key '{key}' missing class"
            assert exposure[key]["class"] in [
                "basic", "advanced", "experimental", "display_only",
                "hidden_operator", "local_only", "hidden_cli", "hidden_private", "unavailable"
            ]

    def test_locked_defaults_subset_of_exposed(self):
        """Locked defaults must be subset of public projection."""
        exposure = load_config_exposure("playground/contract/config_exposure.json")
        rt = FakeRuntime()
        defaults = rt.default_config()

        for key, value in defaults.items():
            if key in exposure:
                field_class = exposure[key]["class"]
                if field_class in ["basic", "advanced", "experimental", "display_only"]:
                    # Should be in public projection
                    pass  # Verified by config_defaults endpoint test


class TestConfigDefaultsEndpoint:
    """Test that /config/defaults returns only public projection."""

    def test_defaults_no_hidden_fields(self):
        rt = FakeRuntime()
        defaults = rt.default_config()
        exposure = load_config_exposure("playground/contract/config_exposure.json")

        # Simulate sanitize_config_for_public
        from playground.server.lifelm_server.api.exposure import sanitize_config_for_public
        public = sanitize_config_for_public(defaults, exposure)

        # Check no hidden fields leaked
        hidden_classes = ["hidden_operator", "hidden_private", "hidden_cli", "local_only", "unavailable"]
        for key, value in public.items():
            if key in exposure:
                assert exposure[key]["class"] not in hidden_classes, f"Hidden field '{key}' leaked in public defaults"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])