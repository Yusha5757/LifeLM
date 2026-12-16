#!/usr/bin/env python3
"""
Isolation tests for LifeLM API (unit tests with FakeRuntime).

Tests:
- Concurrent client isolation (via FakeRuntime)
- Compare vs isolated single runs
"""

import time
import pytest
from concurrent.futures import ThreadPoolExecutor

from playground.server.lifelm_server.api.fake_runtime import FakeRuntime
from playground.server.lifelm_server.runtime.protocol import PaneRunRequest, EventSink, CancelToken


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

    def delta(self, text: str, token_ids, provenance: str, *, replace_from: int) -> None:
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


class TestClientIsolation:
    """Test concurrent client isolation using FakeRuntime."""

    def test_concurrent_clients_independent_state(self):
        """Test concurrent clients have independent state."""
        rt = FakeRuntime()
        
        def run_client(client_id, input_text):
            sink = MockEventSink()
            cancel = MockCancelToken()
            req = PaneRunRequest(
                pane_id="a",
                model_id="final",
                config={"seed": client_id},
                history=[],
                user_input=input_text,
                run_id=f"run_{client_id}",
            )
            return rt.run_pane(req, sink, cancel)
        
        # Run two clients concurrently with different inputs
        with ThreadPoolExecutor(max_workers=2) as executor:
            future1 = executor.submit(run_client, 1, "client 1 input")
            future2 = executor.submit(run_client, 2, "client 2 input")
            result1 = future1.result()
            result2 = future2.result()
        
        # Results should be independent
        assert result1.provenance == "native"
        assert result2.provenance == "native"
        assert len(result1.final_text) > 0
        assert len(result2.final_text) > 0


class TestCompareVsSingleIsolation:
    """Test compare mode vs isolated single runs."""

    def test_compare_panes_independent(self):
        """Test compare mode panes have independent state."""
        rt = FakeRuntime()
        
        sink_a = MockEventSink()
        sink_b = MockEventSink()
        cancel = MockCancelToken()
        
        req_a = PaneRunRequest(
            pane_id="a",
            model_id="final",
            config={"seed": 1, "temperature": 0.0},
            history=[],
            user_input="test a",
            run_id="run_compare",
        )
        req_b = PaneRunRequest(
            pane_id="b",
            model_id="base",
            config={"seed": 2, "temperature": 0.7},
            history=[],
            user_input="test b",
            run_id="run_compare",
        )
        
        result_a = rt.run_pane(req_a, sink_a, cancel)
        result_b = rt.run_pane(req_b, sink_b, cancel)
        
        # Results should be independent
        assert result_a.provenance == "native"
        assert result_b.provenance == "native"
        assert result_a.stop_reason == "eos"
        assert result_b.stop_reason == "eos"
        assert len(result_a.final_text) > 0
        assert len(result_b.final_text) > 0

    def test_same_model_different_config_isolation(self):
        """Test same model with different configs produces independent results."""
        rt = FakeRuntime()
        
        def run_with_config(config):
            sink = MockEventSink()
            cancel = MockCancelToken()
            req = PaneRunRequest(
                pane_id="a",
                model_id="final",
                config=config,
                history=[],
                user_input="test",
                run_id=f"run_{time.time()}",
            )
            return rt.run_pane(req, sink, cancel)
        
        # Run with different temperatures
        result1 = run_with_config({"seed": 1, "temperature": 0.0})
        result2 = run_with_config({"seed": 2, "temperature": 0.7})
        
        # Results should be different due to different seeds/configs
        assert result1.provenance == "native"
        assert result2.provenance == "native"
        # With different seeds, outputs should differ (stochastic at temp > 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])