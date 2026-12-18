"""Runtime data access, deterministic capability/source sampling and exposure caps."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .pack import Pack


ML = "ml_explanation"
ML_REDISTRIBUTION_POLICY = "gemini-ml-only-v1"


def post_ml_weights(mixture):
    weights = dict(mixture)
    recipients = ("conversational", "everyday_knowledge")
    total = sum(weights[name] for name in recipients)
    for name in recipients:
        weights[name] += mixture[ML] * weights[name] / total
    weights[ML] = 0.0
    return weights


class ExhaustedError(RuntimeError):
    pass


@dataclass
class ExposureState:
    per_example: np.ndarray
    source_tokens: dict[str, int]
    capability_tokens: dict[str, int]
    spent_tokens: int
    successful_tokens: int = 0
    skipped_tokens: int = 0
    rolled_back_tokens: int = 0
    source_examples: dict[str, int] = field(default_factory=dict)
    per_example_success: np.ndarray | None = None


class SftSampler:
    """Token-mixture sampler with per-example, per-source and global reuse caps.

    Deterministic given its seed and state. Rank 0 owns the exposure ledger
    and broadcasts the reserved indices for the other ranks to partition.
    """

    def __init__(self, pack: Pack, config, seed: int, max_length=None):
        self.pack = pack
        self.capabilities = list(pack.capabilities)
        self.sources = list(pack.sources)
        self.mixture = dict(config.answer_mixture)
        self.source_mixture = {cap: dict(weights) for cap, weights in
                               config["data.source_mixture"].items()}
        self.per_source_caps = dict(config["data.per_source_reuse_caps"])
        self.global_cap = float(config["data.global_sft_reuse_cap_epochs"])
        ml_cap = float(config["data.ml_capability_reuse_cap_epochs"])
        if config["data.sampling_policy"] != ML_REDISTRIBUTION_POLICY or ml_cap != 3.0:
            raise ValueError("FCL-03 requires Gemini's ML-only redistribution and 3.0 ML capability cap")
        self.per_example_cap = int(config["data.per_example_reuse_cap"])
        self.seed = int(seed)
        self.capability_array = np.asarray(pack.capability)
        self.source_array = np.asarray(pack.source)
        self.answer_tokens = np.asarray(pack.answer_tokens, dtype=np.int64)
        self.eligible = np.ones(len(self.answer_tokens), dtype=bool)
        if max_length is not None:
            self.eligible &= np.asarray(pack.lengths) <= max_length
        self.eligible &= np.isin(self.source_array, [
            i for i, name in enumerate(self.sources) if name in self.per_source_caps])
        self.unique_total = int(self.answer_tokens[self.eligible].sum())
        self.unique_source = {}
        for code, name in enumerate(self.sources):
            mask = self.eligible & (self.source_array == code)
            self.unique_source[name] = int(self.answer_tokens[mask].sum())
        self.unique_capability = {}
        for code, name in enumerate(self.capabilities):
            mask = self.eligible & (self.capability_array == code)
            self.unique_capability[name] = int(self.answer_tokens[mask].sum())
        self.per_example = np.zeros(len(self.answer_tokens), dtype=np.int16)
        self.source_tokens = {name: 0 for name in self.sources}
        self.capability_tokens = {name: 0 for name in self.capabilities}
        self.spent_tokens = 0
        self.successful_tokens = 0
        self.skipped_tokens = 0
        self.rolled_back_tokens = 0
        self.source_examples = {name: 0 for name in self.sources}
        self.rng = random.Random(self.seed)
        self.last_unavailable = set()
        self.ml_transition = None
        self.revised_mixture = post_ml_weights(self.mixture)
        self.capability_limits = {
            name: int(tokens * (min(ml_cap, self.global_cap) if name == ML else self.global_cap))
            for name, tokens in self.unique_capability.items()}
        self.source_limits = {name: int(tokens * self.per_source_caps.get(name, 0))
                              for name, tokens in self.unique_source.items()}
        self.global_limit = int(self.unique_total * self.global_cap)
        self.mean_content = self.unique_total / max(1, np.count_nonzero(self.eligible))
        # index pools per (capability, source); deterministic permutations per epoch
        self.pools: dict[tuple[int, int], np.ndarray] = {}
        for cap_code in range(len(self.capabilities)):
            for src_code in range(len(self.sources)):
                mask = self.eligible & (self.capability_array == cap_code) & (self.source_array == src_code)
                if mask.any():
                    self.pools[(cap_code, src_code)] = np.nonzero(mask)[0]
        self.pools_by_cap = {cap: [src for c, src in self.pools if c == cap]
                             for cap in range(len(self.capabilities))}
        self._refresh_available_lengths()
        self.epoch = {(cap, src): 0 for cap in range(len(self.capabilities))
                      for src in range(len(self.sources))}
        self.pointer = {(cap, src): 0 for cap in range(len(self.capabilities))
                        for src in range(len(self.sources))}
        self._current_perm: dict[tuple[int, int], np.ndarray] = {}
        self._build_all_perms()

    def _perm_for(self, key: tuple[int, int], epoch: int) -> np.ndarray:
        pool = self.pools[key]
        order = pool.copy()
        rng = random.Random(f"{self.seed}:{key[0]}:{key[1]}:{epoch}")
        order = order.tolist()
        rng.shuffle(order)
        return np.asarray(order, dtype=np.int64)

    def _build_all_perms(self):
        for key in self.pools:
            self._current_perm[key] = self._perm_for(key, self.epoch[key])

    # -- availability -------------------------------------------------------
    def _refresh_available_lengths(self):
        self.available_lengths = {
            key: np.bincount(self.answer_tokens[pool[self.per_example[pool] < self.per_example_cap]])
            for key, pool in self.pools.items()}
        self.min_tokens = {key: next(iter(np.flatnonzero(hist)), None)
                           for key, hist in self.available_lengths.items()}

    def source_available(self, source_name: str) -> bool:
        return self.source_tokens[source_name] < self.source_limits[source_name]

    def global_available(self) -> bool:
        return self.spent_tokens < self.global_limit

    def _room(self, cap_code, src_code):
        cap, source = self.capabilities[cap_code], self.sources[src_code]
        return min(self.global_limit - self.spent_tokens,
                   self.capability_limits[cap] - self.capability_tokens[cap],
                   self.source_limits[source] - self.source_tokens[source])

    def available_pools(self):
        return {key for key, minimum in self.min_tokens.items()
                if minimum is not None and minimum <= self._room(*key)}

    def _pick_example(self, cap_code: int, src_code: int) -> int | None:
        key = (cap_code, src_code)
        remaining = self._room(*key)
        perm = self._current_perm[key]
        pointer = self.pointer[key]
        while pointer < len(perm):
            index = int(perm[pointer])
            pointer += 1
            if self.per_example[index] < self.per_example_cap and self.answer_tokens[index] <= remaining:
                self.pointer[key] = pointer
                return index
        # Epoch exhausted under the current cap: advance epoch and retry once.
        self.epoch[key] += 1
        self.pointer[key] = 0
        self._current_perm[key] = self._perm_for(key, self.epoch[key])
        pointer = 0
        perm = self._current_perm[key]
        while pointer < len(perm):
            index = int(perm[pointer])
            pointer += 1
            if self.per_example[index] < self.per_example_cap and self.answer_tokens[index] <= remaining:
                self.pointer[key] = pointer
                return index
        return None

    def _choose_source(self, cap_code: int, available: list[int], rng: random.Random) -> int | None:
        weights = self.source_mixture[self.capabilities[cap_code]]
        pool = []
        for src_code in available:
            name = self.sources[src_code]
            weight = float(weights.get(name, 0.0))
            if weight <= 0:
                continue
            if not self.source_available(name):
                continue
            # Declared source weights, with a mild correction for drift in the
            # realised within-capability share.
            pool.append((weight, src_code))
        if not pool:
            return None
        total = sum(weight for weight, _ in pool)
        pick = rng.random() * total
        cursor = 0.0
        for weight, src_code in pool:
            cursor += weight
            if pick <= cursor:
                return src_code
        return pool[-1][1]

    def select_update(self, n_sequences: int, update_index: int,
                      require_complete: bool = False, *, elapsed_minutes=None) -> list[int]:
        self.last_unavailable.clear()
        chosen = []
        transition = self.ml_transition
        cursors = self.epoch.copy(), self.pointer.copy(), self._current_perm.copy()
        rng = random.Random(f"{self.seed}:update:{update_index}")
        probability_sums = dict.fromkeys(self.capabilities, 0.0)
        content_before = self.spent_tokens
        target_total = content_before + self.mean_content * n_sequences
        first_breadth = set(self.capabilities) if update_index == 0 and n_sequences >= len(self.capabilities) else set()
        for _ in range(n_sequences):
            viable = self.available_pools()
            active = {self.capabilities[cap] for cap, _ in viable}
            self.last_unavailable = set(self.capabilities) - active
            if self.last_unavailable - {ML} or not self.global_available():
                break
            if ML not in active and self.ml_transition is None:
                self.ml_transition = {"attempt": update_index + 1, "draw_in_attempt": len(chosen) + 1,
                                      "elapsed_minutes": elapsed_minutes,
                                      "consumed_answer_content": self.spent_tokens,
                                      "capability_tokens": dict(self.capability_tokens),
                                      "source_tokens": dict(self.source_tokens),
                                      "target_weights": dict(self.revised_mixture)}
            weights = self.revised_mixture if self.ml_transition else self.mixture
            anchor = self.ml_transition["capability_tokens"] if self.ml_transition else {}
            spent_anchor = self.ml_transition["consumed_answer_content"] if self.ml_transition else 0
            # When the phase changes partway into a batch, target the remaining draws.
            target = max(target_total - spent_anchor, self.mean_content * (n_sequences - len(chosen)))
            remaining = first_breadth & active
            limit_to_missing = len(remaining) == n_sequences - len(chosen)
            candidates = [(max(1e-6, target * weights[name] - (self.capability_tokens[name] - anchor.get(name, 0))), cap)
                          for cap, name in enumerate(self.capabilities)
                          if name in active and weights[name] > 0 and (not limit_to_missing or name in remaining)]
            total = sum(weight for weight, _ in candidates)
            for weight, cap in candidates:
                probability_sums[self.capabilities[cap]] += weight / total
            cap = rng.choices([cap for _, cap in candidates], weights=[w for w, _ in candidates], k=1)[0]
            sources = [src for src in self.pools_by_cap[cap] if (cap, src) in viable]
            source = self._choose_source(cap, sources, rng)
            if source is None:
                source = sources[0]
            index = self._pick_example(cap, source)
            if index is None:
                raise RuntimeError("Available sampler pool has no eligible example")
            chosen.append(index)
            first_breadth.discard(self.capabilities[cap])
            self._record(index, 1)
        if not chosen or (require_complete and len(chosen) != n_sequences):
            for index in reversed(chosen):
                self._record(index, -1)
            self.epoch, self.pointer, self._current_perm = cursors
            self.ml_transition = transition
            missing = ", ".join(sorted(self.last_unavailable - {ML}))
            reason = f"required capability exhausted: {missing}" if missing else "global SFT reuse cap reached"
            raise ExhaustedError(f"no complete SFT batch fits ({reason})")
        content_by_capability = dict.fromkeys(self.capabilities, 0)
        for index in chosen:
            content_by_capability[self.capabilities[int(self.capability_array[index])]] += int(self.answer_tokens[index])
        self.last_batch = {
            "answer_content": content_by_capability,
            "answer_content_share": {k: v / (self.spent_tokens - content_before) for k, v in content_by_capability.items()},
            "mean_draw_probability": {k: v / len(chosen) for k, v in probability_sums.items()},
        }
        return chosen

    def _record(self, index: int, direction: int):
        source = self.sources[int(self.source_array[index])]
        capability = self.capabilities[int(self.capability_array[index])]
        tokens = int(self.answer_tokens[index]) * direction
        before = self.per_example[index]
        self.per_example[index] += direction
        if max(before, self.per_example[index]) == self.per_example_cap:
            key = (int(self.capability_array[index]), int(self.source_array[index]))
            hist = self.available_lengths[key]
            hist[tokens] -= direction
            self.min_tokens[key] = next(iter(np.flatnonzero(hist)), None)
        self.source_examples[source] += direction
        self.source_tokens[source] += tokens
        self.capability_tokens[capability] += tokens
        self.spent_tokens += tokens

    def commit(self, indices: list[int]) -> None:
        """Counters are already updated during selection; this is an assertion hook."""
        for index in indices:
            if self.per_example[index] < 1:
                raise RuntimeError("sampler commit on an unselected example")

    def mark_successful(self, discrete_tokens: int) -> None:
        self.successful_tokens += int(discrete_tokens)

    def mark_skipped(self, discrete_tokens: int) -> None:
        self.skipped_tokens += int(discrete_tokens)

    def state(self) -> dict:
        return {
            "per_example": self.per_example.tolist(),
            "source_tokens": dict(self.source_tokens),
            "capability_tokens": dict(self.capability_tokens),
            "source_examples": dict(self.source_examples),
            "spent_tokens": self.spent_tokens,
            "successful_tokens": self.successful_tokens,
            "skipped_tokens": self.skipped_tokens,
            "rolled_back_tokens": self.rolled_back_tokens,
            "rng": self.rng.getstate(),
            "seed": self.seed,
            "ml_transition": self.ml_transition,
            "epoch": {f"{k[0]}:{k[1]}": v for k, v in self.epoch.items()},
            "pointer": {f"{k[0]}:{k[1]}": v for k, v in self.pointer.items()},
        }

    def load_state(self, state: dict) -> None:
        self.per_example = np.asarray(state["per_example"], dtype=np.int16)
        self.source_tokens = dict(state["source_tokens"])
        self.capability_tokens = dict(state["capability_tokens"])
        self.source_examples = dict(state["source_examples"])
        self.spent_tokens = int(state["spent_tokens"])
        self.successful_tokens = int(state.get("successful_tokens", 0))
        self.skipped_tokens = int(state.get("skipped_tokens", 0))
        self.rolled_back_tokens = int(state.get("rolled_back_tokens", 0))
        self.rng.setstate(tuple(state["rng"]))
        self.seed = int(state.get("seed", self.seed))
        for key in self.epoch:
            name = f"{key[0]}:{key[1]}"
            self.epoch[key] = int(state["epoch"].get(name, 0))
            self.pointer[key] = int(state["pointer"].get(name, 0))
        for key in self.pools:
            self._current_perm[key] = self._perm_for(key, self.epoch[key])
        self.ml_transition = state.get("ml_transition")
        self._refresh_available_lengths()

    def preserve_exposure_on_rollback(self, previously_applied=0) -> None:
        """Move applied-but-discarded tokens without rewinding consumed exposure."""
        self.rolled_back_tokens += self.successful_tokens - previously_applied
        self.successful_tokens = previously_applied

    def realization(self) -> dict:
        total = max(1, self.spent_tokens)
        return {
            "spent_tokens": self.spent_tokens,
            "successful_tokens": self.successful_tokens,
            "skipped_tokens": self.skipped_tokens,
            "rolled_back_tokens": self.rolled_back_tokens,
            "unique_total": self.unique_total,
            "effective_epochs": self.spent_tokens / max(1, self.unique_total),
            "capability_share": {k: v / total for k, v in self.capability_tokens.items()},
            "source_share": {k: v / total for k, v in self.source_tokens.items()},
            "capability_epochs": {k: self.capability_tokens[k] / max(1, self.unique_capability[k])
                                  for k in self.capabilities},
            "source_epochs": {k: self.source_tokens[k] / max(1, self.unique_source[k])
                              for k in self.sources},
        }


class WindowSampler:
    """Random contiguous LM windows from a flat token stream with reuse caps."""

    def __init__(self, paths: dict[str, Path], window_targets: int, seed: int,
                 cap_epochs: float = 3.0, segments: int = 1):
        self.paths = {k: Path(v) for k, v in paths.items()}
        self.arrays = {k: np.memmap(v, dtype=np.uint16, mode="r") for k, v in self.paths.items()}
        self.window_targets = int(window_targets)
        self.seed = int(seed)
        self.cap_epochs = float(cap_epochs)
        self.consumed = {k: 0 for k in self.arrays}
        self.unique = {k: int(v.size) for k, v in self.arrays.items()}
        self.rng = random.Random(self.seed)
        self.segments = segments

    def choose(self, count: int) -> list[tuple[str, int]]:
        domains = sorted(self.arrays)
        out = []
        rounds, remainder = divmod(count, len(domains))
        if remainder:
            raise ValueError("Replay must assign equal windows to every domain")
        for domain in domains:
            if (self.consumed[domain] + rounds * self.window_targets >
                    self.cap_epochs * self.unique[domain]):
                raise ExhaustedError(f"replay reuse cap reached: {domain}")
            if self.unique[domain] % self.segments or self.unique[domain] // self.segments <= self.window_targets:
                raise ValueError(f"replay corpus shorter than a window: {domain}")
        for _ in range(rounds):
            for domain in domains:
                width = self.unique[domain] // self.segments
                start = self.rng.randrange(self.segments) * width
                start += self.rng.randrange(width - self.window_targets)
                out.append((domain, start))
        return out

    def commit(self, selection: list[tuple[str, int]]) -> None:
        for domain, _ in selection:
            self.consumed[domain] += self.window_targets

    def get(self, domain: str, start: int, n_targets: int | None = None) -> np.ndarray:
        n = (n_targets or self.window_targets) + 1
        return np.asarray(self.arrays[domain][start:start + n], dtype=np.int64)

    def state(self) -> dict:
        return {"consumed": dict(self.consumed), "rng": self.rng.getstate()}

    def load_state(self, state: dict) -> None:
        self.consumed = dict(state["consumed"])
        self.rng.setstate(tuple(state["rng"]))

    def realization(self) -> dict:
        return {k: {"consumed": self.consumed[k], "unique": self.unique[k],
                    "epochs": self.consumed[k] / max(1, self.unique[k])} for k in self.arrays}


class ProseCorpus:
    def __init__(self, path: Path, seed: int, cap_epochs: float = 2.0):
        self.array = np.memmap(path, dtype=np.uint16, mode="r")
        self.unique = int(self.array.size)
        self.consumed = 0
        self.cap_epochs = float(cap_epochs)
        self.rng = random.Random(seed)

    def choose(self, count: int, window: int) -> list[int]:
        if self.consumed + count * window > self.cap_epochs * self.unique:
            raise ExhaustedError("prose reuse cap reached")
        if self.unique <= window:
            raise ValueError("prose corpus is shorter than a window")
        return [self.rng.randrange(self.unique - window) for _ in range(count)]

    def commit(self, count: int, window: int) -> None:
        self.consumed += count * window

    def get(self, start: int, window: int) -> np.ndarray:
        return np.asarray(self.array[start:start + window + 1], dtype=np.int64)

    def state(self) -> dict:
        return {"consumed": self.consumed, "rng": self.rng.getstate()}

    def load_state(self, state: dict) -> None:
        self.consumed = int(state["consumed"])
        self.rng.setstate(tuple(state["rng"]))


def load_retention(directory: Path, domains: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for domain in domains:
        path = Path(directory) / f"{domain}.retention.bin"
        arr = np.memmap(path, dtype=np.uint16, mode="r")
        if arr.size % 1025 != 0:
            raise ValueError(f"retention file {path} is not a whole number of 1025-token windows")
        out[domain] = np.asarray(arr, dtype=np.int64).reshape(-1, 1025)
    return out
