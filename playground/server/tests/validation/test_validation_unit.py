#!/usr/bin/env python3
"""
Validation tests for LifeLM API - Unit tests for validation logic.

Tests the validation pipeline functions directly without full API integration.
"""

import pytest
from playground.server.lifelm_server.api.exposure import (
    load_config_exposure, load_public_limits,
    filter_config_for_exposure, apply_public_limits, sanitize_config_for_public
)
from playground.server.lifelm_server.api.fake_runtime import FakeRuntime
from playground.server.lifelm_server.runtime.protocol import ValidationResult


class TestExposureFiltering:
    """Test config exposure filtering."""

    def setup_method(self):
        self.exposure = load_config_exposure("playground/contract/config_exposure.json")
        self.limits = load_public_limits("playground/contract/public_limits.json")

    def test_sanitize_config_for_public_filters_hidden(self):
        """Hidden operator fields should be filtered from public config."""
        config = {
            "temperature": 0.7,
            "checkpoint": "fcl03_final",
            "precision": "fp32",
            "intra_op_threads": 4,
        }
        sanitized = sanitize_config_for_public(config, self.exposure)
        assert "temperature" in sanitized
        assert "checkpoint" not in sanitized
        assert "precision" not in sanitized
        assert "intra_op_threads" not in sanitized

    def test_sanize_config_for_public_allows_basic_advanced(self):
        """Basic and advanced fields should be allowed in public config."""
        config = {
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.12,
            "max_new_tokens": 96,
        }
        sanitized = sanitize_config_for_public(config, self.exposure)
        assert sanitized == config

    def test_sanitize_config_for_public_allows_experimental(self):
        """Experimental fields should be allowed in public config."""
        config = {"no_repeat_ngram_size": 3}
        sanitized = sanitize_config_for_public(config, self.exposure)
        assert sanitized == config


class TestPublicLimits:
    """Test public limits enforcement."""

    def setup_method(self):
        self.limits = load_public_limits("playground/contract/public_limits.json")

    def test_max_new_tokens_limit(self):
        """Test max_new_tokens limit enforcement."""
        config = {"max_new_tokens": 200}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "max_new_tokens"
        assert errors[0]["code"] == "limit_exceeded"

    def test_candidate_count_limit(self):
        """Test candidate_count limit enforcement."""
        config = {"candidate_count": 5}
        filtered, errors = apply_public_limits(config, self.limits)
        # candidate_count triggers both its own limit and work_tokens limit
        assert len(errors) >= 1
        assert any(e["path"] == "candidate_count" for e in errors)

    def test_diagnostic_top_k_limit(self):
        """Test collect_top_k limit enforcement."""
        config = {"collect_top_k": 15}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "collect_top_k"

    def test_diagnostic_steps_limit(self):
        """Test diagnostic_steps limit enforcement."""
        config = {"diagnostic_steps": 20}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "diagnostic_steps"

    def test_lookup_top_k_limit(self):
        """Test lookup_top_k limit enforcement."""
        config = {"lookup_top_k": 10}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "lookup_top_k"

    def test_calculator_decimal_precision_limit(self):
        """Test calculator_decimal_precision limit enforcement."""
        config = {"calculator_decimal_precision": 100}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "calculator_decimal_precision"

    def test_decimal_places_limit(self):
        """Test decimal_places limit enforcement."""
        config = {"decimal_places": 50}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "decimal_places"

    def test_max_quoted_passages_limit(self):
        """Test max_quoted_passages limit enforcement."""
        config = {"max_quoted_passages": 10}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "max_quoted_passages"

    def test_max_evidence_tokens_limit(self):
        """Test max_evidence_tokens limit enforcement."""
        config = {"max_evidence_tokens": 500}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "max_evidence_tokens"

    def test_logit_bias_entries_limit(self):
        """Test logit_bias entries limit enforcement."""
        config = {"logit_bias": {str(i): 1.0 for i in range(20)}}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "logit_bias"

    def test_token_list_len_limit(self):
        """Test banned/allowed/forced_token_ids length limit."""
        for key in ["banned_tokens", "allowed_tokens", "forced_token_ids"]:
            config = {key: list(range(70))}
            filtered, errors = apply_public_limits(config, self.limits)
            assert len(errors) == 1
            assert errors[0]["path"] == key

    def test_stop_strings_limit(self):
        """Test custom_stop_strings count and length limits."""
        # Count limit
        config = {"custom_stop_strings": ["a", "b", "c", "d", "e"]}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "custom_stop_strings"

        # Length limit
        config = {"custom_stop_strings": ["x" * 40]}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "custom_stop_strings"

    def test_few_shot_limit(self):
        """Test few_shot_examples pair limit."""
        config = {"few_shot_examples": [{"q": str(i), "a": str(i)} for i in range(5)]}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "few_shot_examples"

    def test_answer_options_limit(self):
        """Test answer_options count limit."""
        config = {"answer_options": ["a", "b", "c", "d", "e"]}
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 1
        assert errors[0]["path"] == "answer_options"

    def test_work_tokens_limit(self):
        """Test work_tokens_per_run limit enforcement."""
        config = {"max_new_tokens": 160, "candidate_count": 3}
        filtered, errors = apply_public_limits(config, self.limits)
        # This triggers both candidate_count and work_tokens limits
        assert len(errors) >= 1
        assert any(e["path"] == "config" and "work_tokens_per_run" in e["message"] for e in errors)

    def test_valid_config_passes(self):
        """Test valid config passes all limits."""
        config = {
            "max_new_tokens": 96,
            "candidate_count": 1,
            "temperature": 0.7,
        }
        filtered, errors = apply_public_limits(config, self.limits)
        assert len(errors) == 0


class TestFakeRuntimeValidation:
    """Test FakeRuntime validation logic."""

    def setup_method(self):
        self.rt = FakeRuntime()

    def test_valid_config(self):
        """Test valid configuration passes validation."""
        result = self.rt.validate("final", {"temperature": 0.7}, mode="single")
        assert result.valid is True
        assert result.effective_config["temperature"] == 0.7

    def test_unknown_model_rejected(self):
        """Test unknown model is rejected."""
        result = self.rt.validate("nonexistent", {}, mode="single")
        assert result.valid is False
        assert result.errors[0]["code"] == "unknown_model"

    def test_legacy_alias_warning(self):
        """Test legacy alias produces warning."""
        result = self.rt.validate("fcl03_final", {}, mode="single")
        assert result.valid is True
        assert any(w["code"] == "deprecated_alias" for w in result.warnings)

    def test_preset_applied(self):
        """Test preset is applied to config."""
        result = self.rt.validate("final", {"preset": "native_baseline"}, mode="single")
        assert result.valid is True
        assert result.effective_config["repetition_penalty"] == 1.0
        assert result.effective_config["repetition_guard"] is False
        assert result.effective_config["native_only_mode"] is True

    def test_out_of_range_rejected(self):
        """Test out-of-range values are rejected via public limits."""
        result = self.rt.validate("final", {"temperature": 3.5}, mode="single")
        assert result.valid is False
        assert any(e["code"] == "limit_exceeded" for e in result.errors)

    def test_max_new_tokens_cap(self):
        """Test max_new_tokens public cap."""
        result = self.rt.validate("final", {"max_new_tokens": 200}, mode="single")
        assert result.valid is False
        assert any(e["path"] == "max_new_tokens" for e in result.errors)

    def test_candidate_count_cap(self):
        """Test candidate_count public cap."""
        result = self.rt.validate("final", {"candidate_count": 5}, mode="single")
        assert result.valid is False
        assert any(e["path"] == "candidate_count" for e in result.errors)


class TestContractFixtures:
    """Test that contract fixtures are valid."""

    def test_validate_ok_fixture(self):
        """Test validate.ok fixture is valid."""
        import json
        with open("playground/contract/fixtures/validate.ok.json") as f:
            fixture = json.load(f)
        assert fixture["model_id"] == "final"
        assert fixture["mode"] == "single"

    def test_validate_invalid_fixture(self):
        """Test validate.invalid fixture has invalid config."""
        import json
        with open("playground/contract/fixtures/validate.invalid.json") as f:
            fixture = json.load(f)
        assert fixture["config"]["temperature"] == 3.5
        assert fixture["config"]["top_p"] == 1.5

    def test_run_request_single_fixture(self):
        """Test run.request.single fixture structure."""
        import json
        with open("playground/contract/fixtures/run.request.single.json") as f:
            fixture = json.load(f)
        assert fixture["mode"] == "single"
        assert len(fixture["panes"]) == 1
        assert fixture["panes"][0]["pane_id"] == "a"

    def test_run_request_compare_fixture(self):
        """Test run.request.compare fixture structure."""
        import json
        with open("playground/contract/fixtures/run.request.compare.json") as f:
            fixture = json.load(f)
        assert fixture["mode"] == "compare"
        assert len(fixture["panes"]) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])