"""Atomic, checksummed, single-writer result storage and durable event ledger."""
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from .assets import sha, stable_id


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        desc = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(desc)
        finally:
            os.close(desc)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, json_bytes(value))


def read_json(path):
    return json.loads(Path(path).read_bytes())


def job_id(job):
    return stable_id({k: v for k, v in job.items() if k != "id"})


@contextmanager
def exclusive(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".campaign.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class DiskLimit(RuntimeError):
    pass


class Store:
    def __init__(self, root, reserve=1_000_000_000, max_shard_bytes=5_000_000_000):
        self.root = Path(root)
        self.shards = self.root / "shards"
        self.shards.mkdir(parents=True, exist_ok=True)
        self.reserve = reserve
        self.max_shard_bytes = max_shard_bytes
        self.index = {}
        self.bytes = 0
        self.refresh()

    def events(self, event, **fields):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "job_ledger.jsonl").open("ab", buffering=0) as file:
            file.write(json_bytes({"event": event, "time_unix": time.time(), **fields}))
            os.fsync(file.fileno())

    def recover_ledger(self):
        path = self.root / "job_ledger.jsonl"
        if not path.exists():
            return
        with path.open("rb+") as stream:
            while line := stream.readline():
                offset = stream.tell()
                if not line.endswith(b"\n"):
                    atomic(self.root / "failures" / f"ledger-tail-{time.time_ns()}.bin", line)
                    stream.truncate(offset - len(line))
                    break
                json.loads(line)

    def read(self, path):
        wrapper = json.loads(gzip.decompress(path.read_bytes()))
        body = wrapper["body"]
        if (wrapper["checksum"] != hashlib.sha256(json_bytes(body)).hexdigest()
            or body["job"]["id"] != path.name.split(".")[0]
            or body["job"]["id"] != job_id(body["job"])):
            raise ValueError("Result shard checksum or ID does not match")
        if not isinstance(body["records"], list) or body["status"] not in {"completed", "skipped", "failed", "censored"}:
            raise ValueError("Invalid result shard schema")
        return body

    def refresh(self):
        self.index = {}
        self.bytes = 0
        self.recover_ledger()
        for path in sorted(self.shards.glob("*")):
            if path.is_file() and (path.name.startswith(".") or path.name.endswith(".json.gz")):
                try:
                    body = self.read(path)
                    identity = body["job"]["id"]
                    if identity in self.index:
                        raise ValueError("Duplicate result identity")
                    self.index[identity] = {"category": body["job"]["category"], "status": body["status"],
                                            "records": len(body["records"]), "sha256": sha(path), "file": path.name}
                    self.bytes += path.stat().st_size
                except (OSError, ValueError, KeyError, TypeError, EOFError) as error:
                    target = self.root / "failures" / f"{time.time_ns()}-{path.name.lstrip('.')}.incomplete"
                    target.parent.mkdir(exist_ok=True)
                    path.replace(target)
                    self.events("quarantined", file=path.name, reason=str(error))

    def commit(self, job, records, meta, status="completed"):
        identity = job["id"]
        if identity in self.index:
            raise ValueError(f"Duplicate write {identity}")
        records = list(records)
        body = {"job": job, "records": records, "meta": meta, "status": status}
        wrapped = {"checksum": hashlib.sha256(json_bytes(body)).hexdigest(), "body": body}
        payload = gzip.compress(json_bytes(wrapped), compresslevel=3, mtime=0)
        # The finalized ZIP duplicates compressed shards. Keep room for that second copy.
        archive_headroom = self.reserve + self.bytes + 2 * len(payload)
        if shutil.disk_usage(self.root).free < archive_headroom or self.bytes + len(payload) > self.max_shard_bytes:
            raise DiskLimit("Result shard exceeds budget or reserved free disk")
        file = self.shards / f"{identity}.json.gz"
        atomic(file, payload)
        self.index[identity] = {"category": job["category"], "status": status, "records": len(records),
                                "sha256": sha(file), "file": file.name}
        self.bytes += len(payload)
        self.events("committed", job_id=identity, status=status, category=job["category"], records=len(records))

    def snapshot(self):
        write_json(self.root / "PARTIAL_RESULTS.json",
                   {"shards": self.index, "shard_bytes": self.bytes, "updated_unix": time.time()})

    def results(self, category=None):
        for entry in self.index.values():
            if category is None or entry["category"] == category:
                yield self.read(self.shards / entry["file"])
