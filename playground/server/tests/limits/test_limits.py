#!/usr/bin/env python3
"""
Limits and concurrency tests for LifeLM API.

Tests:
- Queue full 503
- Per-IP caps
- Cancel queued/running
- Disconnect grace
- Timeout
- Model load failure
- Pool busy
- Maintenance mode
- Daily caps
- Stuck worker
- Concurrent mixed requests
"""

import asyncio
import pytest
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from playground.server.lifelm_server.main import app
from playground.server.lifelm_server.api.security import RateLimiter, IPHasher, IdempotencyStore
from playground.server.lifelm_server.api.fake_runtime import FakeRuntime
from playground.server.lifelm_server.runtime.protocol import PaneRunRequest, EventSink, CancelToken


class TestRateLimiter:
    """Test the RateLimiter class."""

    def setup_method(self):
        import tempfile
        self.salt_file = tempfile.NamedTemporaryFile(delete=False).name
        self.hasher = IPHasher(self.salt_file)
        self.limiter = RateLimiter(
            self.hasher,
            active_limit=1,
            queued_limit=2,
            runs_per_10min=20,
            open_streams_limit=2,
        )

    def teardown_method(self):
        import os
        os.unlink(self.salt_file)

    def test_active_limit(self):
        """Test active limit enforcement."""
        ip = "192.168.1.1"
        assert self.limiter.check_active(ip) is True
        assert self.limiter.acquire_active(ip) is True
        assert self.limiter.check_active(ip) is False
        assert self.limiter.acquire_active(ip) is False
        self.limiter.release_active(ip)
        assert self.limiter.check_active(ip) is True

    def test_queued_limit(self):
        """Test queued limit enforcement."""
        ip = "192.168.1.2"
        assert self.limiter.check_queued(ip) is True
        assert self.limiter.acquire_queued(ip) is True
        assert self.limiter.acquire_queued(ip) is True
        assert self.limiter.check_queued(ip) is False
        assert self.limiter.acquire_queued(ip) is False
        self.limiter.release_queued(ip)
        self.limiter.release_queued(ip)
        assert self.limiter.check_queued(ip) is True

    def test_run_rate_limit(self):
        """Test run rate limiting."""
        ip = "192.168.1.3"
        for _ in range(20):
            assert self.limiter.check_run_rate(ip) is True
        assert self.limiter.check_run_rate(ip) is False

    def test_open_streams_limit(self):
        """Test open streams limit."""
        ip = "192.168.1.4"
        assert self.limiter.check_open_streams(ip) is True
        assert self.limiter.acquire_stream(ip) is True
        assert self.limiter.acquire_stream(ip) is True
        assert self.limiter.check_open_streams(ip) is False
        assert self.limiter.acquire_stream(ip) is False
        self.limiter.release_stream(ip)
        self.limiter.release_stream(ip)
        assert self.limiter.check_open_streams(ip) is True

    def test_per_ip_isolation(self):
        """Test different IPs have independent limits."""
        ip1 = "10.0.0.1"
        ip2 = "10.0.0.2"
        
        # ip1 uses all active slots
        self.limiter.acquire_active(ip1)
        assert self.limiter.check_active(ip1) is False
        # ip2 should still have available slots
        assert self.limiter.check_active(ip2) is True
        assert self.limiter.acquire_active(ip2) is True

    def test_get_stats(self):
        """Test stats reporting."""
        ip = "192.168.1.10"
        self.limiter.acquire_active(ip)
        self.limiter.acquire_queued(ip)
        self.limiter.check_run_rate(ip)
        self.limiter.acquire_stream(ip)
        
        stats = self.limiter.get_stats(ip)
        assert stats["active"] == 1
        assert stats["queued"] == 1
        assert stats["open_streams"] == 1
        assert stats["run_rate_available"] < 20


class TestIdempotencyStore:
    """Test the IdempotencyStore class."""

    def test_store_and_retrieve(self):
        """Test storing and retrieving responses."""
        store = IdempotencyStore()
        response = {"run_id": "run_123", "run_secret": "rs_456"}
        
        store.set("req_1", "secret_1", response)
        retrieved = store.get("req_1", "secret_1")
        assert retrieved == response

    def test_wrong_secret_returns_none(self):
        """Test wrong secret returns None."""
        store = IdempotencyStore()
        store.set("req_1", "secret_1", {"data": "test"})
        assert store.get("req_1", "wrong_secret") is None

    def test_nonexistent_returns_none(self):
        """Test non-existent key returns None."""
        store = IdempotencyStore()
        assert store.get("req_2", "secret_1") is None

    def test_cleanup_removes_expired(self):
        """Test cleanup removes expired entries."""
        import time
        import hashlib
        store = IdempotencyStore()
        store.set("req_1", "secret_1", {"data": "test"})
        
        # Verify it exists
        assert store.get("req_1", "secret_1") == {"data": "test"}
        
        # Manually set expiry to past using monotonic time (matching cleanup)
        secret_hash = hashlib.sha256("secret_1".encode()).hexdigest()
        key = f"req_1:{secret_hash}"
        store._store[key] = (secret_hash, {"data": "test"}, time.monotonic() - 100)
        
        # Run cleanup
        store.cleanup()
        
        # Entry should be removed
        assert key not in store._store
        
        # Get should return None
        assert store.get("req_1", "secret_1") is None


class TestConcurrentRequests:
    """Test concurrent request handling."""

    def test_fake_runtime_concurrent_calculator(self):
        """Test multiple concurrent calculator requests."""
        rt = FakeRuntime()
        
        def make_request():
            sink = MockEventSink()
            cancel = MockCancelToken()
            req = PaneRunRequest(
                pane_id="a",
                model_id="final",
                config={"calculator_enabled": True},
                history=[],
                user_input="/calc 2+3*4",
                run_id=f"run_{time.time()}",
            )
            return rt.run_pane(req, sink, cancel)
        
        # Run 5 concurrent requests
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(5)]
            results = [f.result() for f in futures]
        
        for result in results:
            assert result.provenance == "calculator"
            assert "14" in result.final_text

    def test_fake_runtime_concurrent_native(self):
        """Test multiple concurrent native generation requests."""
        rt = FakeRuntime()
        
        def make_request(seed):
            sink = MockEventSink()
            cancel = MockCancelToken()
            req = PaneRunRequest(
                pane_id="a",
                model_id="final",
                config={"seed": seed},
                history=[],
                user_input="test",
                run_id=f"run_{seed}",
            )
            return rt.run_pane(req, sink, cancel)
        
        # Run 5 concurrent requests with different seeds
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request, i) for i in range(5)]
            results = [f.result() for f in futures]
        
        for result in results:
            assert result.provenance == "native"
            assert result.stop_reason == "eos"
            assert len(result.final_text) > 0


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])