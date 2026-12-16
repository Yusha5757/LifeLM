#!/usr/bin/env python3
"""
Unit tests for LifeLM API components (FIXTURE-based).
"""

import json
import pytest
from pathlib import Path

from playground.server.lifelm_server.api.exposure import load_config_exposure, load_public_limits, sanitize_config_for_public, apply_public_limits
from playground.server.lifelm_server.api.security import IPHasher, RateLimiter, IdempotencyStore, constant_time_compare, generate_run_id, generate_run_secret
from playground.server.lifelm_server.api.fake_runtime import FakeRuntime
from playground.server.lifelm_server.runtime.protocol import ValidationResult, PaneRunRequest, PaneResult


class TestExposure:
    def test_load_config_exposure(self):
        exposure = load_config_exposure("playground/contract/config_exposure.json")
        assert "temperature" in exposure
        assert exposure["temperature"]["class"] == "basic"
        assert len(exposure) > 100

    def test_load_public_limits(self):
        limits = load_public_limits("playground/contract/public_limits.json")
        assert limits["max_new_tokens"] == 160
        assert limits["queue_max"] == 8

    def test_sanitize_config_for_public(self):
        exposure = load_config_exposure("playground/contract/config_exposure.json")
        config = {
            "temperature": 0.7,
            "top_p": 0.9,
            "checkpoint": "fcl03_final",  # hidden_operator
            "precision": "fp32",  # hidden_operator
            "intra_op_threads": 4,  # hidden_operator
        }
        sanitized = sanitize_config_for_public(config, exposure)
        assert "temperature" in sanitized
        assert "top_p" in sanitized
        assert "checkpoint" not in sanitized
        assert "precision" not in sanitized
        assert "intra_op_threads" not in sanitized

    def test_apply_public_limits_ok(self):
        limits = load_public_limits("playground/contract/public_limits.json")
        config = {"max_new_tokens": 96, "candidate_count": 1}
        filtered, errors = apply_public_limits(config, limits)
        assert len(errors) == 0

    def test_apply_public_limits_exceeded(self):
        limits = load_public_limits("playground/contract/public_limits.json")
        config = {"max_new_tokens": 200}  # Exceeds 160
        filtered, errors = apply_public_limits(config, limits)
        assert len(errors) == 1
        assert errors[0]["code"] == "limit_exceeded"
        assert errors[0]["path"] == "max_new_tokens"


class TestSecurity:
    def test_ip_hasher(self):
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as f:
            salt_file = f.name
        try:
            hasher = IPHasher(salt_file)
            hash1 = hasher.hash_ip("192.168.1.1")
            hash2 = hasher.hash_ip("192.168.1.1")
            hash3 = hasher.hash_ip("10.0.0.1")
            assert hash1 == hash2
            assert hash1 != hash3
            assert len(hash1) == 16
        finally:
            import os
            os.unlink(salt_file)

    def test_rate_limiter(self):
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as f:
            salt_file = f.name
        try:
            hasher = IPHasher(salt_file)
            limiter = RateLimiter(hasher, active_limit=1, queued_limit=1, runs_per_10min=20, open_streams_limit=2)

            assert limiter.check_active("192.168.1.1") is True
            assert limiter.acquire_active("192.168.1.1") is True
            assert limiter.check_active("192.168.1.1") is False
            limiter.release_active("192.168.1.1")
            assert limiter.check_active("192.168.1.1") is True

            assert limiter.check_queued("192.168.1.1") is True
            assert limiter.acquire_queued("192.168.1.1") is True
            assert limiter.check_queued("192.168.1.1") is False
            limiter.release_queued("192.168.1.1")
            assert limiter.check_queued("192.168.1.1") is True
        finally:
            import os
            os.unlink(salt_file)

    def test_idempotency_store(self):
        store = IdempotencyStore()
        response = {"run_id": "run_123", "run_secret": "rs_456"}

        # Store
        store.set("req_1", "secret_1", response)
        retrieved = store.get("req_1", "secret_1")
        assert retrieved == response

        # Wrong secret returns None
        retrieved = store.get("req_1", "wrong_secret")
        assert retrieved is None

        # Non-existent returns None
        retrieved = store.get("req_2", "secret_1")
        assert retrieved is None

    def test_constant_time_compare(self):
        assert constant_time_compare("abc", "abc") is True
        assert constant_time_compare("abc", "abd") is False
        assert constant_time_compare("abc", "abcd") is False
        assert constant_time_compare("", "") is True

    def test_generate_ids(self):
        run_id = generate_run_id()
        run_secret = generate_run_secret()
        assert run_id.startswith("run_")
        assert run_secret.startswith("rs_")
        assert len(run_id) > 10
        assert len(run_secret) > 10

        # Unique
        run_id2 = generate_run_id()
        run_secret2 = generate_run_secret()
        assert run_id != run_id2
        assert run_secret != run_secret2


class TestFakeRuntime:
    def test_catalog(self):
        rt = FakeRuntime()
        catalog = rt.catalog()
        assert len(catalog) == 2
        assert catalog[0]["model_id"] == "final"
        assert catalog[1]["model_id"] == "base"

    def test_config_schema(self):
        rt = FakeRuntime()
        schema = rt.config_schema()
        assert "temperature" in schema
        assert "max_new_tokens" in schema

    def test_default_config(self):
        rt = FakeRuntime()
        defaults = rt.default_config()
        assert defaults["temperature"] == 0.0
        assert defaults["repetition_penalty"] == 1.12
        assert defaults["repetition_guard"] is True

    def test_presets(self):
        rt = FakeRuntime()
        presets = rt.presets()
        assert "default_optimized" in presets
        assert "native_baseline" in presets

    def test_validate_ok(self):
        rt = FakeRuntime()
        result = rt.validate("final", {"temperature": 0.7}, mode="single")
        assert result.valid is True
        assert result.effective_config["temperature"] == 0.7

    def test_validate_unknown_model(self):
        rt = FakeRuntime()
        result = rt.validate("unknown", {}, mode="single")
        assert result.valid is False
        assert result.errors[0]["code"] == "unknown_model"

    def test_validate_fail_model(self):
        rt = FakeRuntime()
        rt.set_fail_model("final")
        result = rt.validate("final", {}, mode="single")
        assert result.valid is False
        assert result.errors[0]["code"] == "model_unavailable"

    def test_tokenize(self):
        rt = FakeRuntime()
        tokens = rt.tokenize("final", "Hello")
        assert len(tokens) == 5
        assert tokens[0]["text"] == "H"

    def test_preview_prompt(self):
        rt = FakeRuntime()
        result = rt.preview_prompt("final", {}, [], "test")
        assert "prompt_text" in result
        assert "prompt_tokens" in result

    def test_run_pane_calculator(self):
        rt = FakeRuntime()
        sink = MockEventSink()
        cancel = MockCancelToken()
        req = PaneRunRequest(
            pane_id="a",
            model_id="final",
            config={"calculator_enabled": True},
            history=[],
            user_input="/calc 2+3*4",
            run_id="run_123",
        )
        result = rt.run_pane(req, sink, cancel)
        assert result.provenance == "calculator"
        assert result.stop_reason == "tool_route"
        assert "14" in result.final_text

    def test_run_pane_native(self):
        rt = FakeRuntime()
        sink = MockEventSink()
        cancel = MockCancelToken()
        req = PaneRunRequest(
            pane_id="a",
            model_id="final",
            config={},
            history=[],
            user_input="What is a gradient?",
            run_id="run_123",
        )
        result = rt.run_pane(req, sink, cancel)
        assert result.provenance == "native"
        assert result.stop_reason == "eos"
        assert len(result.final_text) > 0

    def test_run_pane_cancel(self):
        rt = FakeRuntime()
        sink = MockEventSink()
        cancel = MockCancelToken()
        cancel.set()
        req = PaneRunRequest(
            pane_id="a",
            model_id="final",
            config={},
            history=[],
            user_input="test",
            run_id="run_123",
        )
        result = rt.run_pane(req, sink, cancel)
        assert result.stop_reason == "cancelled"
        assert result.partial is True

    def test_resident(self):
        rt = FakeRuntime()
        resident = rt.resident()
        assert isinstance(resident, list)

    def test_health(self):
        rt = FakeRuntime()
        health = rt.health()
        assert health["ok"] is True
        assert health["degraded"] is False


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


class MockCancelToken:
    def __init__(self):
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])