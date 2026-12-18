import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from .protocol import RuntimeError_, CancelToken, PoolBusy, ModelLoadFailed
from .loader import LoadedAssets, load_model_from_safetensors
from .artifacts import ArtifactStore
from .registry import Registry, RegistryModel, RegistryTokenizer


class ModelState(Enum):
    COLD = "cold"
    LOADING = "loading"
    RESIDENT = "resident"
    EVICTING = "evicting"
    FAILED = "failed"


@dataclass
class ModelSlot:
    model_id: str
    state: ModelState = ModelState.COLD
    assets: Optional[LoadedAssets] = None
    load_error: Optional[str] = None
    leases: int = 0
    last_used: float = 0.0
    load_thread: Optional[threading.Thread] = None
    load_cancel: Optional[CancelToken] = None


class ModelPool:
    def __init__(
        self,
        registry: Registry,
        artifact_store: ArtifactStore,
        max_resident: int = 2,
        load_timeout: float = 300.0,
        failed_cooldown: float = 60.0,
    ):
        self.registry = registry
        self.artifact_store = artifact_store
        self.max_resident = max_resident
        self.load_timeout = load_timeout
        self.failed_cooldown = failed_cooldown

        self._slots: dict[str, ModelSlot] = {}
        self._lock = threading.RLock()
        self._load_condition = threading.Condition(self._lock)
        self._failed_times: dict[str, float] = {}

        # Initialize slots for all models
        for model in registry.models.values():
            self._slots[model.model_id] = ModelSlot(model_id=model.model_id)

    def _count_resident_and_loading(self) -> int:
        count = 0
        for slot in self._slots.values():
            if slot.state in (ModelState.RESIDENT, ModelState.LOADING):
                count += 1
        return count

    def _evict_lru(self, exclude_model_id: Optional[str] = None) -> bool:
        """Evict the least recently used unleased model. Returns True if evicted."""
        candidates = [
            (slot.last_used, model_id)
            for model_id, slot in self._slots.items()
            if slot.state == ModelState.RESIDENT
            and slot.leases == 0
            and model_id != exclude_model_id
        ]
        if not candidates:
            return False

        candidates.sort()
        _, lru_model_id = candidates[0]
        slot = self._slots[lru_model_id]
        slot.state = ModelState.EVICTING
        slot.assets = None
        slot.state = ModelState.COLD
        return True

    def acquire(self, model_id: str, cancel: CancelToken) -> LoadedAssets:
        """Acquire a lease on the model, loading if necessary. Blocks until available or cancelled."""
        canonical_id = self.registry.canonicalize(model_id)
        slot = self._slots[canonical_id]

        with self._load_condition:
            if cancel.is_set():
                raise PoolBusy("Cancelled before acquisition")
            # Wait for slot to be available (not loading by another thread)
            while slot.state == ModelState.LOADING:
                if cancel.is_set():
                    raise PoolBusy("Cancelled while waiting for model load")
                remaining = self._load_condition.wait(timeout=1.0)
                if not remaining:
                    continue

            # Check if already resident
            if slot.state == ModelState.RESIDENT:
                slot.leases += 1
                slot.last_used = time.time()
                return slot.assets

            # Check failed cooldown
            if slot.state == ModelState.FAILED:
                failed_time = self._failed_times.get(canonical_id, 0)
                if time.time() - failed_time < self.failed_cooldown:
                    raise ModelLoadFailed(f"Model {canonical_id} failed recently, cooling down")

            # Check resident capacity (including this loading slot)
            if self._count_resident_and_loading() >= self.max_resident:
                # Try to evict
                if not self._evict_lru(exclude_model_id=canonical_id):
                    # Wait for a slot to free up
                    deadline = time.time() + self.load_timeout
                    while self._count_resident_and_loading() >= self.max_resident:
                        if cancel.is_set():
                            raise PoolBusy("Cancelled while waiting for pool capacity")
                        remaining_time = deadline - time.time()
                        if remaining_time <= 0:
                            raise PoolBusy("Pool capacity timeout")
                        if self._evict_lru(exclude_model_id=canonical_id):
                            break
                        self._load_condition.wait(timeout=min(1.0, remaining_time))
                    # Retry after capacity freed
                    return self.acquire(model_id, cancel)

            # Start loading
            slot.state = ModelState.LOADING
            slot.load_error = None

        # Load outside the lock to avoid blocking other operations
        try:
            assets = self._load_model(canonical_id)
        except Exception as e:
            with self._load_condition:
                slot.state = ModelState.FAILED
                slot.load_error = str(e)
                self._failed_times[canonical_id] = time.time()
                self._load_condition.notify_all()
            raise ModelLoadFailed(f"Failed to load {canonical_id}: {e}")

        with self._load_condition:
            if cancel.is_set():
                slot.assets = None
                slot.state = ModelState.COLD
                self._load_condition.notify_all()
                raise PoolBusy("Cancelled after model load")

            slot.assets = assets
            slot.state = ModelState.RESIDENT
            slot.leases = 1
            slot.last_used = time.time()
            self._load_condition.notify_all()
            return assets

    def _load_model(self, model_id: str) -> LoadedAssets:
        model = self.registry.get_model(model_id)
        tokenizer = self.registry.get_tokenizer(model.tokenizer_id)

        artifact_info = self.artifact_store.resolve(model.artifact["filename"])
        tokenizer_info = self.artifact_store.resolve(tokenizer.filename)

        if not model.artifact.get("sha256") or not tokenizer.sha256:
            raise ModelLoadFailed("Missing authenticated artifact identity")
        # Verify hashes if available in registry
        if model.artifact.get("sha256"):
            artifact_info = self.artifact_store.verify(
                model.artifact["filename"],
                model.artifact["sha256"],
                model.artifact.get("size_bytes"),
            )
        if tokenizer.sha256:
            tokenizer_info = self.artifact_store.verify(
                tokenizer.filename,
                tokenizer.sha256,
            )

        return load_model_from_safetensors(
            artifact_info=artifact_info,
            tokenizer_info=tokenizer_info,
            registry_model=model,
            registry_tokenizer=tokenizer,
        )

    def release(self, model_id: str) -> None:
        """Release a lease on the model."""
        canonical_id = self.registry.canonicalize(model_id)
        with self._lock:
            slot = self._slots[canonical_id]
            if slot.leases > 0:
                slot.leases -= 1
                slot.last_used = time.time()
                self._load_condition.notify_all()

    def get_resident_info(self) -> list[dict[str, Any]]:
        """Get info about resident models for /v1/resident endpoint."""
        with self._lock:
            result = []
            for model_id, slot in self._slots.items():
                if slot.state != ModelState.COLD:
                    rss_mb = None
                    if slot.assets and slot.assets.model:
                        try:
                            rss_mb = sum(p.numel() * p.element_size() for p in slot.assets.model.parameters()) / (1024 * 1024)
                        except Exception:
                            pass
                    result.append({
                        "model_id": model_id,
                        "state": slot.state.value,
                        "leases": slot.leases,
                        "rss_mb": round(rss_mb, 2) if rss_mb else None,
                    })
            return result

    def close(self) -> None:
        """Clean shutdown - release all models."""
        with self._lock:
            for slot in self._slots.values():
                slot.assets = None
                slot.state = ModelState.COLD
                slot.leases = 0