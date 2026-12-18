import hashlib
import hmac
import time
import threading
from collections import defaultdict
from typing import Any, Optional

from ..runtime.protocol import RuntimeError_


class SecurityError(RuntimeError_):
    code = "internal"


class IPHasher:
    """Daily-rotated HMAC of IP addresses. Never stores raw IPs."""

    def __init__(self, salt_file: str):
        self.salt_file = salt_file
        self._salt: bytes = b""
        self._load_or_create_salt()

    def _load_or_create_salt(self) -> None:
        import os
        try:
            with open(self.salt_file, "rb") as f:
                self._salt = f.read()
            if len(self._salt) != 32:
                raise ValueError("Invalid salt length")
        except (OSError, ValueError):
            self._salt = os.urandom(32)
            with open(self.salt_file, "wb") as f:
                f.write(self._salt)

    def hash_ip(self, ip: str) -> str:
        """Return HMAC-SHA256 of IP with current salt."""
        return hmac.new(self._salt, ip.encode(), hashlib.sha256).hexdigest()[:16]

    def rotate_salt(self) -> None:
        """Rotate salt (call daily via cron)."""
        import os
        self._salt = os.urandom(32)
        with open(self.salt_file, "wb") as f:
            f.write(self._salt)


class TokenBucket:
    """Thread-safe token bucket for rate limiting."""

    def __init__(self, capacity: int, refill_rate: float):
        self.capacity = capacity
        self.refill_rate = refill_rate  # tokens per second
        self._tokens = float(capacity)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, tokens: int = 1) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
            self._last_refill = now
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def available(self) -> float:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            return min(self.capacity, self._tokens + elapsed * self.refill_rate)


class RateLimiter:
    """Per-IP rate limiter with token buckets."""

    def __init__(self, ip_hasher: IPHasher, active_limit: int, queued_limit: int, runs_per_10min: int, open_streams_limit: int):
        self.ip_hasher = ip_hasher
        self.active_limit = active_limit
        self.queued_limit = queued_limit
        self.runs_per_10min = runs_per_10min
        self.open_streams_limit = open_streams_limit

        self._active_buckets: dict[str, int] = defaultdict(int)
        self._queued_buckets: dict[str, int] = defaultdict(int)
        self._run_buckets: dict[str, TokenBucket] = {}
        self._stream_buckets: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def _get_ip_hash(self, ip: str) -> str:
        return self.ip_hasher.hash_ip(ip)

    def check_active(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            return self._active_buckets[ip_hash] < self.active_limit

    def check_queued(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            return self._queued_buckets[ip_hash] < self.queued_limit

    def check_run_rate(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if ip_hash not in self._run_buckets:
                # 10 minutes = 600 seconds, so refill_rate = runs_per_10min / 600
                self._run_buckets[ip_hash] = TokenBucket(self.runs_per_10min, self.runs_per_10min / 600.0)
            return self._run_buckets[ip_hash].consume(1)

    def check_open_streams(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            return self._stream_buckets[ip_hash] < self.open_streams_limit

    def acquire_active(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if self._active_buckets[ip_hash] >= self.active_limit:
                return False
            self._active_buckets[ip_hash] += 1
            return True

    def release_active(self, ip: str) -> None:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if self._active_buckets[ip_hash] > 0:
                self._active_buckets[ip_hash] -= 1

    def acquire_queued(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if self._queued_buckets[ip_hash] >= self.queued_limit:
                return False
            self._queued_buckets[ip_hash] += 1
            return True

    def release_queued(self, ip: str) -> None:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if self._queued_buckets[ip_hash] > 0:
                self._queued_buckets[ip_hash] -= 1

    def acquire_stream(self, ip: str) -> bool:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if self._stream_buckets[ip_hash] >= self.open_streams_limit:
                return False
            self._stream_buckets[ip_hash] += 1
            return True

    def release_stream(self, ip: str) -> None:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            if self._stream_buckets[ip_hash] > 0:
                self._stream_buckets[ip_hash] -= 1

    def get_stats(self, ip: str) -> dict[str, Any]:
        ip_hash = self._get_ip_hash(ip)
        with self._lock:
            return {
                "active": self._active_buckets.get(ip_hash, 0),
                "queued": self._queued_buckets.get(ip_hash, 0),
                "run_rate_available": self._run_buckets.get(ip_hash, TokenBucket(1, 1)).available() if ip_hash in self._run_buckets else self.runs_per_10min,
                "open_streams": self._stream_buckets.get(ip_hash, 0),
            }


class IdempotencyStore:
    """Store for idempotency keys with 60-second TTL."""

    def __init__(self):
        self._store: dict[str, tuple[str, dict[str, Any], float]] = {}  # key -> (secret_hash, response, expiry)
        self._lock = threading.Lock()

    def _make_key(self, client_request_id: str, client_retry_secret: str) -> str:
        secret_hash = hashlib.sha256(client_retry_secret.encode()).hexdigest()
        return f"{client_request_id}:{secret_hash}"

    def get(self, client_request_id: str, client_retry_secret: str) -> Optional[dict[str, Any]]:
        key = self._make_key(client_request_id, client_retry_secret)
        with self._lock:
            entry = self._store.get(key)
            if entry and entry[2] > time.monotonic():
                return entry[1]
            elif entry:
                del self._store[key]
            return None

    def set(self, client_request_id: str, client_retry_secret: str, response: dict[str, Any]) -> None:
        key = self._make_key(client_request_id, client_retry_secret)
        with self._lock:
            self._store[key] = (hashlib.sha256(client_retry_secret.encode()).hexdigest(), response, time.monotonic() + 60)

    def cleanup(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._store = {k: v for k, v in self._store.items() if v[2] > now}


def constant_time_compare(a: str, b: str) -> bool:
    """Constant-time string comparison."""
    if len(a) != len(b):
        return False
    result = 0
    for x, y in zip(a, b):
        result |= ord(x) ^ ord(y)
    return result == 0


def generate_run_id() -> str:
    """Generate run_id: run_ + 22 URL-safe chars (128-bit)."""
    return "run_" + secrets.token_urlsafe(16)


def generate_run_secret() -> str:
    """Generate run_secret: rs_ + 32 URL-safe chars (192-bit)."""
    return "rs_" + secrets.token_urlsafe(24)


import secrets