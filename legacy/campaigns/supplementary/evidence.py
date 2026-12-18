"""Read authenticated inputs in place, including Kaggle's two mount layouts."""
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

PRIOR_ZIP = "595f4fbc716d256df8e6c5bc9228a3be50e323ca6681ac305fad6286a6906a02"
PRIOR_MANIFEST = "48b59d4fe3719a8201d6d5950ebd1ef3c9f76b958da88497684d3f93223c04a4"
PRODUCTION = "historical operator-supplied Kaggle output"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe(name):
    p = PurePosixPath(name)
    if str(p) != name or not p.parts or p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"Unsafe member: {name}")
    return p


class Input:
    def __init__(self, path, prefix=""):
        self.path = Path(path)
        self.prefix = prefix
        self.zip = ZipFile(self.path) if self.path.is_file() else None
        if self.zip and len(set(self.zip.namelist())) != len(self.zip.namelist()):
            raise ValueError("Duplicate ZIP member names")

    @contextmanager
    def open(self, name):
        name = str(safe(name))
        if self.zip:
            with self.zip.open(self.prefix + name) as stream:
                yield stream
        else:
            p = self.disk_path(name)
            with p.open("rb") as stream:
                yield stream

    def disk_path(self, name):
        p = self.path / safe(name)
        if not p.is_file():
            p = self.path / "LifeLM_FINAL_AUDIT" / name
        if not p.resolve().is_relative_to(self.path.resolve()):
            raise ValueError(f"Member outside input root: {name}")
        return p

    def read(self, name):
        with self.open(name) as stream:
            return stream.read()

    def json(self, name):
        return json.loads(self.read(name))

    def sha(self, name):
        with self.open(name) as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()


class Prior(Input):
    def __init__(self, path):
        path = Path(path)
        super().__init__(path, "RESULTS/" if path.is_file() else "")
        if self.zip and (path.stat().st_size != 282_282_807 or sha_file(path) != PRIOR_ZIP):
            raise ValueError("Production ZIP identity mismatch. Attach saved production output, not rehearsal.")
        raw = self.read("RESULTS_MANIFEST.json")
        if digest(raw) != PRIOR_MANIFEST:
            raise ValueError("Production manifest identity mismatch")
        records = json.loads(raw)["files"]
        self.manifest = {str(safe(r["path"])): r for r in records}
        if len(records) != len(self.manifest):
            raise ValueError("Duplicate production manifest paths")
        self.session = self.json("environment/session.json")
        if self.session["mode"] != "production" or sum(p.startswith("shards/") for p in self.manifest) != 7910:
            raise ValueError("Expected 7,910 production shards")

    def read(self, name):
        raw = super().read(name)
        if name != "RESULTS_MANIFEST.json":
            expected = self.manifest[name]
            if len(raw) != expected["bytes"] or digest(raw) != expected["sha256"]:
                raise ValueError(f"Production artifact digest mismatch: {name}")
        return raw

    def shards(self, category):
        for row in self.json(f"indices/{category}.json")["shards"]:
            raw = self.read(f"shards/{row['file']}")
            if digest(raw) != row["sha256"]:
                raise ValueError(f"Production index mismatch: {row['file']}")
            yield json.loads(gzip.decompress(raw))["body"]

    def receipt(self):
        return {"source": str(self.path), "manifest_sha256": PRIOR_MANIFEST, "expected_zip_sha256": PRIOR_ZIP,
                "mount_layout": "zip" if self.zip else "directory", "source_version": PRODUCTION,
                "committed_jobs": 7910, "session": self.session}


def verify_local_zip(path, prior):
    """Stream the production ZIP independently of the extracted tree."""
    results = Prior(path)
    names = {f"RESULTS/{n}" for n in results.manifest}
    names.update({"RESULTS/RESULTS_MANIFEST.json", "RESULTS/CHECKSUMS.sha256"})
    if set(results.zip.namelist()) != names:
        raise ValueError("Unexpected production archive members")
    checks = dict(line.split("  ", 1)[::-1] for line in results.zip.read(
        "RESULTS/CHECKSUMS.sha256").decode().splitlines())
    if checks != ({n: r["sha256"] for n, r in results.manifest.items()} | {"RESULTS_MANIFEST.json": PRIOR_MANIFEST}):
        raise ValueError("Production checksum file disagrees with the manifest")
    for name in results.manifest:
        results.read(name)
        prior.read(name)
    results.zip.close()
    return len(checks)


def text_category(value):
    cleaned = value.strip()
    if not cleaned:
        return "empty"
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[.!]?", cleaned):
        return "number_only"
    if re.fullmatch(r"(?:unknown|insufficient evidence)[.!]?", cleaned, re.I):
        return "abstention"
    if re.search(r"\d", cleaned):
        return "prose_with_number"
    return "other_prose"


def audit(prior):
    from collections import Counter, defaultdict
    from itertools import chain

    def rows(category):
        return chain.from_iterable(shard["records"] for shard in prior.shards(category))

    heads = [r for r in rows("interpretability") if r["intervention"] in {"head", "head_mean"}]
    contexts = list(rows("context"))
    assisted = defaultdict(Counter)
    diagnostic = {}
    for row in rows("assisted"):
        arm = row["arm"]
        c = assisted[arm]
        c["count"] += 1
        c["strict_correct"] += bool(row["score"]["objective_correct"])
        c["standalone_calculator_correct"] += row.get("deterministic_calculator_exact") is True
        c[text_category(row["text"])] += 1
        for e in row["tool_provenance"]:
            c[e["provenance"] + "_" + e["status"]] += 1
        if arm not in diagnostic or row.get("deterministic_calculator_exact") is True:
            diagnostic[arm] = {k: row[k] for k in ("item_id", "text", "reference", "stop")}
    counts = {}
    for category in ("search_screen", "expansion_screen", "confirmation", "confirmation_extension"):
        subset = {r["config_id"] for r in rows(category)}
        counts[category] = len(subset)
    histories = sorted({s["job"]["model"] for s in prior.shards("historical_ladder")})
    summary = prior.json("FINAL_SUMMARY.json")
    figures = prior.json("FIGURE_MANIFEST.json")
    index = prior.json("PARTIAL_RESULTS.json")["shards"]
    return {"production": prior.receipt(), "head_records": len(heads),
            "head_modes": dict(Counter(r["intervention"] for r in heads)),
            "head_distinct_prompts": len({tuple(r["input_ids"]) for r in heads}),
            "context_records": len(contexts), "distinct_context_targets": sorted({str(r["target"]) for r in contexts}),
            "context_exact": sum(bool(r["score"]["objective_correct"]) for r in contexts),
            "context_answer_embedded_in_prose": sum(str(r["target"]).strip() in r["text"] for r in contexts),
            "assisted": dict(assisted), "example": diagnostic,
            "standalone_tools": dict(Counter(str(r.get("correct")) for r in rows("tools"))),
            "config_counts": counts, "historical_models": histories,
            "benchmark_status": {k:v["execution"] for k,v in summary["benchmarks"].items()},
            "published_preset_changes": summary["configuration_change_proposed"],
            "reported_resource_totals": summary["resources"],
            "result_records": sum(v["records"] for v in index.values()),
            "job_status": dict(Counter(v["status"] for v in index.values())),
            "figure_entries":len(figures),"figures_generated":sum(r["status"]=="generated" for r in figures)}
