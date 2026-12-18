"""Compact, memory-mappable prepared-data format.

A pack is a directory of parallel arrays:

    tokens.bin         uint16, concatenated sequences (prompt + answer + EOS)
    offsets.npy        int64, N+1 sequence offsets into tokens.bin
    answer_start.npy   int32, absolute token index of the first answer token
    capability.npy     uint8, capability code
    source.npy         uint16, source code
    answer_tokens.npy  int32, answer-content target count (excludes EOS)
    lengths.npy        int32, full sequence length including EOS
    meta.jsonl.gz      per-example provenance and audit fields
    manifest.json      source/capability name tables and statistics

Document boundaries never span packs; split assignment happens before turn
expansion so that turns of one conversation stay in one split.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


class PackWriter:
    def __init__(self, directory: str | Path, name: str, sources: list[str], capabilities: list[str]):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.sources = list(sources)
        self.capabilities = list(capabilities)
        self.token_path = self.directory / f"{name}.tokens.bin"
        self._tokens = open(self.token_path, "wb")
        self.offsets: list[int] = [0]
        self.answer_start: list[int] = []
        self.capability: list[int] = []
        self.source: list[int] = []
        self.answer_tokens: list[int] = []
        self.lengths: list[int] = []
        self.meta_path = self.directory / f"{name}.meta.jsonl.gz"
        self._meta = gzip.open(self.meta_path, "wt", encoding="utf-8")
        self._source_index = {name: i for i, name in enumerate(self.sources)}
        self._capability_index = {name: i for i, name in enumerate(self.capabilities)}
        self._closed = False
        self.stats = {"examples": 0, "answer_tokens": 0, "sequence_tokens": 0,
                      "prompt_tokens": 0, "eos_targets": 0}

    @property
    def count(self) -> int:
        return len(self.lengths)

    def add(self, ids: list[int], answer_start: int, capability: str, source: str,
            meta: dict) -> None:
        if self._closed:
            raise RuntimeError("pack is closed")
        if not ids or ids[-1] != 0:
            raise ValueError("every sequence must end with EOS id 0")
        if not (0 < answer_start < len(ids) - 1):
            raise ValueError("answer_start must point inside the supervised answer")
        if capability not in self._capability_index:
            raise ValueError(f"unknown capability: {capability}")
        if source not in self._source_index:
            raise ValueError(f"unknown source: {source}")
        tokens = np.asarray(ids, dtype=np.uint16)
        if int(tokens.max()) >= 16384:
            raise ValueError("token id out of vocabulary")
        self._tokens.write(tokens.tobytes())
        base = self.offsets[-1]
        self.offsets.append(base + len(ids))
        self.answer_start.append(base + answer_start)
        self.capability.append(self._capability_index[capability])
        self.source.append(self._source_index[source])
        at = len(ids) - 1 - answer_start
        self.answer_tokens.append(at)
        self.lengths.append(len(ids))
        record = {
            "gid": self.count,
            "cap": capability,
            "src": source,
            "doc": meta.get("doc_id"),
            "turn": int(meta.get("turn_index", 0)),
            "alen": at,
            "plen": answer_start,
            "slen": len(ids),
            "open4": meta.get("opening_hash"),
            "pair": meta.get("pair_sha16"),
            "group": meta.get("group"),
            "title": meta.get("title"),
            "concept": meta.get("concept"),
            **{key: meta[key] for key in ("parent", "origin", "attribution", "section_titles")
               if key in meta},
        }
        self._meta.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.stats["examples"] += 1
        self.stats["answer_tokens"] += at
        self.stats["prompt_tokens"] += answer_start
        self.stats["sequence_tokens"] += len(ids)
        self.stats["eos_targets"] += 1

    def close(self) -> dict:
        if self._closed:
            raise RuntimeError("pack already closed")
        self._closed = True
        self._tokens.flush()
        self._tokens.close()
        self._meta.close()
        np.save(self.directory / f"{self.name}.offsets.npy", np.asarray(self.offsets, dtype=np.int64))
        np.save(self.directory / f"{self.name}.answer_start.npy", np.asarray(self.answer_start, dtype=np.int32))
        np.save(self.directory / f"{self.name}.capability.npy", np.asarray(self.capability, dtype=np.uint8))
        np.save(self.directory / f"{self.name}.source.npy", np.asarray(self.source, dtype=np.uint16))
        np.save(self.directory / f"{self.name}.answer_tokens.npy", np.asarray(self.answer_tokens, dtype=np.int32))
        np.save(self.directory / f"{self.name}.lengths.npy", np.asarray(self.lengths, dtype=np.int32))
        manifest = {
            "name": self.name,
            "examples": self.stats["examples"],
            "answer_content_targets": self.stats["answer_tokens"],
            "eos_targets": self.stats["eos_targets"],
            "prompt_tokens": self.stats["prompt_tokens"],
            "sequence_tokens": self.stats["sequence_tokens"],
            "sources": self.sources,
            "capabilities": self.capabilities,
            "files": sorted(p.name for p in self.directory.glob(f"{self.name}.*")),
        }
        (self.directory / f"{self.name}.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n")
        return manifest


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class Pack:
    """Read-only mmap view of a prepared pack."""

    def __init__(self, directory: str | Path, name: str):
        self.directory = Path(directory)
        self.name = name
        manifest = json.loads((self.directory / f"{name}.manifest.json").read_text())
        self.manifest = manifest
        self.sources = list(manifest["sources"])
        self.capabilities = list(manifest["capabilities"])
        self.tokens = np.memmap(self.directory / f"{name}.tokens.bin", dtype=np.uint16, mode="r")
        self.offsets = np.load(self.directory / f"{name}.offsets.npy", mmap_mode="r")
        self.answer_start = np.load(self.directory / f"{name}.answer_start.npy", mmap_mode="r")
        self.capability = np.load(self.directory / f"{name}.capability.npy", mmap_mode="r")
        self.source = np.load(self.directory / f"{name}.source.npy", mmap_mode="r")
        self.answer_tokens = np.load(self.directory / f"{name}.answer_tokens.npy", mmap_mode="r")
        self.lengths = np.load(self.directory / f"{name}.lengths.npy", mmap_mode="r")
        n = len(self.lengths)
        for array, label in ((self.offsets, "offsets"), (self.answer_start, "answer_start"),
                             (self.capability, "capability"), (self.source, "source"),
                             (self.answer_tokens, "answer_tokens"), (self.lengths, "lengths")):
            if len(array) != n and not (label == "offsets" and len(array) == n + 1):
                raise ValueError(f"inconsistent {label} length in {self.directory}")
        if int(self.offsets[-1]) != int(self.tokens.size):
            raise ValueError("offset table does not match token file size")
        self.n = n

    def __len__(self) -> int:
        return self.n

    def sequence(self, index: int) -> np.ndarray:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return np.asarray(self.tokens[start:end], dtype=np.int64)

    def sequence_and_boundary(self, index: int) -> tuple[np.ndarray, int]:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        ids = np.asarray(self.tokens[start:end], dtype=np.int64)
        return ids, int(self.answer_start[index]) - start

    def prompt_ids(self, index: int) -> np.ndarray:
        start = int(self.offsets[index])
        return np.asarray(self.tokens[start:int(self.answer_start[index])], dtype=np.int64)

    def answer_ids(self, index: int) -> np.ndarray:
        start = int(self.answer_start[index])
        end = int(self.offsets[index + 1]) - 1
        return np.asarray(self.tokens[start:end], dtype=np.int64)

    def meta_lines(self):
        with gzip.open(self.directory / f"{self.name}.meta.jsonl.gz", "rt", encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)

    def verify_integrity(self) -> dict:
        assert len(self.offsets) == self.n + 1
        assert np.all(self.offsets[1:] > self.offsets[:-1])
        assert np.all(self.lengths == np.diff(self.offsets))
        assert np.all(self.answer_start - np.asarray(self.offsets[:-1]) > 0)
        assert np.all(self.answer_start - np.asarray(self.offsets[:-1]) < self.lengths - 1)
        assert np.all(self.answer_tokens == self.lengths - 1 - (self.answer_start - np.asarray(self.offsets[:-1])))
        ends = np.asarray(self.offsets[1:]) - 1
        assert np.all(np.asarray(self.tokens[ends]) == 0) if self.n else True
        return {"examples": self.n, "answer_tokens": int(self.answer_tokens.sum()),
                "sequence_tokens": int(self.lengths.sum())}
