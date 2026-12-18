"""Immutable release data and deterministic global batches for FCL-04."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from fcl03.checkpointing import file_sha256
from fcl03.objectives import build_sft_plan
from fcl03.pack import Pack

CAPS = ("ml", "technical", "grounded", "dialogue", "semantic", "instruction")
SHARES = dict(zip(CAPS, (.25, .05, .35, .15, .10, .10)))
DOMAINS = ("english", "math", "ml")


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def verify_contents(root, files, *, exempt=()):
    root = Path(root).resolve()
    if not isinstance(files, dict) or not files:
        raise ValueError("Empty artifact manifest")
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError(f"Unsafe or missing artifact member: {name}")
        if file_sha256(path) != expected:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files) | set(exempt):
        raise ValueError(f"Unexpected artifact members: {sorted(actual - set(files) - set(exempt))}")


class DensePack:
    def __init__(self, root):
        self.tokens = np.memmap(root / "cpt.tokens.bin", mode="r", dtype="<u2")
        self.offsets = np.load(root / "cpt.offsets.npy", mmap_mode="r", allow_pickle=False)
        self.meta = read_json(root / "cpt.sections.json")
        if (len(self.offsets) != len(self.meta) + 1 or self.offsets[0] != 0
                or self.offsets[-1] != len(self.tokens) or np.any(np.diff(self.offsets) < 2)):
            raise ValueError("Invalid or empty CPT section table")

    def sequence(self, i):
        return self.tokens[self.offsets[i]:self.offsets[i+1]].astype(np.int64)

    def count(self, i):
        return int(self.offsets[i+1] - self.offsets[i] - 1)


class Data:
    def __init__(self, root, *, verify=True):
        self.root = Path(root)
        self.manifest = read_json(self.root / "corpus.json")
        if self.manifest["format"] != "fcl04-corpus-v1":
            raise ValueError("Unsupported corpus format")
        if verify:
            verify_contents(self.root, self.manifest["files"], exempt=("corpus.json",))
        self.sft = Pack(self.root, "sft")
        self.sft.verify_integrity()
        if self.sft.capabilities != list(CAPS):
            raise ValueError("Unexpected SFT capability layout")
        self.sft_meta = list(self.sft.meta_lines())
        self.cpt = DensePack(self.root)
        self.replay = {d: np.memmap(self.root / f"replay/{d}.bin", mode="r", dtype="<u2")
                       for d in DOMAINS}
        self.replay_info = read_json(self.root / "replay/intervals.json")
        self.panels = {panel: {d: np.memmap(self.root / f"eval/{panel}.{d}.bin", mode="r",
                                           dtype="<u2").reshape(-1, self.manifest["retention_width"])
                               for d in DOMAINS} for panel in ("primary", "confirmation")}
        if (len(self.sft_meta) != len(self.sft)
                or np.count_nonzero(self.sft.tokens == 0) != len(self.sft)
                or np.any(self.sft.source >= len(self.sft.sources))
                or np.any(self.sft.capability >= len(CAPS))):
            raise ValueError("SFT provenance, token boundaries or codes differ from the pack")
        ownership = set()
        for i, row in enumerate(self.sft_meta):
            key = (row["src"], row["doc"], row["turn"])
            if (key in ownership or row["gid"] != i + 1
                    or row["src"] != self.sft.sources[self.sft.source[i]]
                    or row["cap"] != CAPS[self.sft.capability[i]]):
                raise ValueError("Repeated or inconsistent SFT record ownership")
            ownership.add(key)

    def launch_gate(self):
        blockers = self.manifest["blockers"]
        if self.manifest["role"] != "production" or blockers:
            raise RuntimeError("Production launch blocked. " + "; ".join(blockers))


@dataclass(frozen=True)
class Update:
    stream: str
    examples: tuple
    replay: tuple


def _shuffle(items, seed, salt):
    items = list(items)
    rng = random.Random(f"{seed}:{salt}")
    rng.shuffle(items)
    return items


def _mix(data, indices, width, steps, seed, context, tolerance):
    """Match cumulative answer shares. Stop at the first exhausted required capability."""
    pools = defaultdict(list)
    for i in indices:
        if data.sft.lengths[i] <= context:
            pools[CAPS[data.sft.capability[i]]].append(i)
    pools = {c: _shuffle(pools[c], seed, c) for c in CAPS}
    used = Counter()
    rows = []
    good = 0
    for _ in range(steps):
        batch = []
        for _ in range(width):
            cap = min(CAPS, key=lambda c: used[c] / SHARES[c])
            if not pools[cap]:
                return rows[:good]
            i = pools[cap].pop()
            used[cap] += int(data.sft.answer_tokens[i])
            batch.append(i)
        rows.append(tuple(batch))
        total = sum(used.values())
        if all(used[c] and abs(used[c] / total - SHARES[c]) <= tolerance for c in CAPS):
            good = len(rows)
    return rows[:good]


def _capacity_index(data, cfg):
    """Hash parent groups into disjoint pilot/main pools before inspecting outcomes."""
    pilot, main = [], []
    for i, row in enumerate(data.sft_meta):
        group = row.get("parent")
        if not group:
            raise ValueError("SFT record lacks parent ownership")
        choice = int(digest([cfg["seed"], group])[:8], 16) % 100
        (pilot if choice < cfg["pilot_percent"] else main).append(i)
    return pilot, main


def _replay_queues(data, context, seed):
    queues = {}
    for d in DOMAINS:
        stream = data.replay[d]
        intervals = data.replay_info[d]["intervals"]
        cursor = 0
        pool = []
        source_end = 0
        for interval in intervals:
            if (interval["packed_offset"] != cursor or interval["length"] <= 0
                    or interval["source_offset"] < source_end):
                raise ValueError("Invalid replay segment ownership")
            pool.extend(range(cursor, cursor + interval["length"] - context, context + 1))
            cursor += interval["length"]
            source_end = interval["source_offset"] + interval["length"]
        if cursor != len(stream):
            raise ValueError("Replay segment table does not match packed positions")
        queues[d] = _shuffle(pool, seed, d)
    return queues


def _receipt(data, batches, replay_context):
    streams, by_cap, by_source, replay, eos_source, eos_cap = (Counter() for _ in range(6))
    for update in batches:
        for d, _ in update.replay:
            replay[d] += replay_context
        for i in update.examples:
            if update.stream == "cpt":
                streams["cpt_targets"] += data.cpt.count(i)
                streams["cpt_input"] += data.cpt.count(i) + 1
                by_source[data.cpt.meta[i]["source"]] += data.cpt.count(i)
            else:
                answer = int(data.sft.answer_tokens[i])
                length = int(data.sft.lengths[i])
                streams.update(answer=answer, eos=1, prompt=length-answer-1, sft_input=length)
                cap = CAPS[data.sft.capability[i]]
                source = data.sft.sources[data.sft.source[i]]
                by_cap[cap] += answer
                by_source[source] += answer
                eos_source[source] += 1
                eos_cap[cap] += 1
    return {"steps": len(batches), "streams": dict(streams), "by_capability": dict(by_cap),
            "by_source": dict(by_source), "replay": dict(replay),
            "eos_by_source": dict(eos_source), "eos_by_capability": dict(eos_cap)}


def make_schedule(data, cfg):
    world = cfg["world"]
    width = world * cfg["microbatch"] * cfg["accumulation"]
    cpt_width = world * cfg["cpt_microbatch"] * cfg["cpt_accumulation"]
    if any(v <= 0 for v in (width, cpt_width)) or cfg["replay_count"] <= 0 or cfg["replay_count"] % 3:
        raise ValueError("Unsupported batch or replay geometry")
    if cfg["replay_count"] % world or (cfg["cpt_replay_count"]
                                        and cfg["cpt_replay_count"] % (3 * world)):
        raise ValueError("Replay geometry must divide across both ranks and domains")
    pilot, main = _capacity_index(data, cfg)
    pair = _mix(data, pilot, width, cfg["pilot_steps_max"], cfg["seed"], cfg["sft_context"],
                cfg["mixture_tolerance"])
    main = _mix(data, main, width, cfg["main_steps_max"], cfg["seed"] + 1, cfg["sft_context"],
                cfg["mixture_tolerance"])
    dense = _shuffle((i for i in range(len(data.cpt.meta))
                      if data.cpt.count(i) + 1 <= cfg["cpt_context"]), cfg["seed"], "cpt")
    dense = [tuple(dense[i:i+cpt_width]) for i in range(0, len(dense) - cpt_width + 1, cpt_width)]
    dense = dense[:cfg["cpt_steps_max"]]
    replay = _replay_queues(data, cfg["replay_context"], cfg["seed"])
    count = min(map(len, replay.values()))
    per_sft = cfg["replay_count"] // 3
    per_cpt = cfg["cpt_replay_count"] // 3
    # Reserve the two arms together and then the dense phase before a main stage.
    pair = pair[:count // per_sft]
    count -= per_sft * len(pair)
    if per_cpt:
        dense = dense[:count // per_cpt]
        count -= per_cpt * len(dense)
    main = main[:count // per_sft]
    sources = defaultdict(Counter)
    phases = {}
    for phase, mode, batches, per_domain in (
        ("direct", "sft", pair, per_sft), ("cpt", "cpt", dense, per_cpt),
        ("matched", "sft", pair, per_sft), ("main", "sft", main, per_sft),
    ):
        phase_batches = []
        for rows in batches:
            windows = (phases["direct"][len(phase_batches)].replay if phase == "matched"
                       else tuple((d, replay[d].pop()) for _ in range(per_domain) for d in DOMAINS))
            phase_batches.append(Update(mode, rows, windows))
        phases[phase] = phase_batches
        if mode == "sft":
            for batch in phase_batches:
                for i in batch.examples:
                    name = data.sft.sources[data.sft.source[i]]
                    sources[name][i] += 1
    for name, uses in sources.items():
        limit = data.manifest["sft_source_limits"][name]
        if (max(uses.values()) > limit["per_example"]
                or sum(n * int(data.sft.answer_tokens[i]) for i, n in uses.items()) > limit["answer"]):
            raise ValueError(f"Permissible SFT exposure exceeded: {name}")
    cpt_sources = _receipt(data, phases["cpt"], cfg["replay_context"])["by_source"]
    for source, count in cpt_sources.items():
        if count > data.manifest["cpt_source_limits"][source]:
            raise ValueError(f"Permissible CPT exposure exceeded: {source}")
    def truncate_balanced(phase):
        rows = phases[phase]
        while rows:
            r = _receipt(data, rows, cfg["replay_context"])
            total = r["streams"]["answer"]
            if all(abs(r["by_capability"].get(c, 0) / total - SHARES[c])
                   <= cfg["mixture_tolerance"] for c in CAPS):
                break
            rows.pop()
    for p in ("direct", "matched", "main"):
        truncate_balanced(p)
    receipts = {p: _receipt(data, rows, cfg["replay_context"]) for p, rows in phases.items()}
    return phases, receipts


def dense_plan(sequences):
    """One segment per row. Padded positions and segment boundaries bear no loss."""
    longest = max(map(len, sequences))
    input_ids = torch.zeros((len(sequences), longest), dtype=torch.long)
    mask = torch.zeros((len(sequences), longest - 1), dtype=torch.bool)
    for i, row in enumerate(sequences):
        input_ids[i, :len(row)] = torch.as_tensor(row, dtype=torch.long)
        mask[i, :len(row)-1] = True
    return input_ids, mask


def local_steps(data, update, cfg, rank):
    world = cfg["world"]
    cpt = update.stream == "cpt"
    micro = cfg["cpt_microbatch" if cpt else "microbatch"]
    indices = update.examples[rank::world]
    steps = []
    for start in range(0, len(indices), micro):
        group = indices[start:start+micro]
        if cpt:
            batch = dense_plan([data.cpt.sequence(i) for i in group])
            steps.append(("prose", batch, ()))
        else:
            rows = [data.sft.sequence_and_boundary(i) for i in group]
            batch = build_sft_plan([seq.tolist() for seq, _ in rows], [b for _, b in rows],
                                   [int(data.sft.capability[i]) for i in group])
            steps.append(("sft", batch, ()))
    replay = update.replay[rank::world]
    if replay:
        width = cfg["replay_context"] + 1
        ids = torch.tensor(np.stack([data.replay[d][start:start+width] for d, start in replay]),
                           dtype=torch.long)
        steps.append(("replay", ids, tuple(d for d, _ in replay)))
    return steps
