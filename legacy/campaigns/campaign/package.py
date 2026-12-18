"""Explicit upload and result allowlists with verified atomic ZIP packaging."""
import json
from pathlib import Path
import shutil
import stat
import tempfile
import time
import zipfile

from .assets import APPROVED, PROJECT, ROOT, asset_path, authenticate, sha
from .store import atomic, read_json, write_json

BACKEND = ["engine", "sampling", "stopping", "prompting", "candidates", "config", "load_model",
           "calculator", "math_tools", "routing", "lookup", "documents", "retrieval", "quantization",
           "app", "context", "cpu_runtime"]
REPRODUCTION = [
    "EVALUATION_DATA_MANIFEST.json", "EXPERIMENT_PREREGISTRATION.json", "SESSION_SCHEDULE.json",
    "METRIC_DEFINITIONS.md", "STATISTICAL_ANALYSIS_PLAN.md", "CONFIGURATION_SEARCH_PLAN.md",
    "EXPERIMENT_CATALOG.md", "HISTORICAL_RESOURCE_EVIDENCE.json", "DEPENDENCY_MANIFEST.json",
]
FORBIDDEN_COMPONENTS = {".git", ".aws", ".codex", ".agents", "knowledge", "__pycache__", "data",
                        "raw_cache", "prepared_data", "training", "history_local"}
MAX_INPUT = 7_100_000_000


def archive(path, sources, deadline, *, compress=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    names = set()
    try:
        with zipfile.ZipFile(draft, "w", compression=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED,
                             compresslevel=3, allowZip64=True) as out:
            for name, source in sources:
                if name in names:
                    raise ValueError("Duplicate archive member name")
                names.add(name)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Archive deadline")
                if not source.is_file() or source.is_symlink():
                    raise ValueError(f"Unexpected archive source {source}")
                p = Path(name)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("Archive path escapes package")
                info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED if compress and not name.endswith(".json.gz") else zipfile.ZIP_STORED
                info._compresslevel = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                with source.open("rb") as handle, out.open(info, "w", force_zip64=True) as member:
                    while chunk := handle.read(4 * 1024 * 1024):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Archive deadline")
                        member.write(chunk)
        with zipfile.ZipFile(draft) as receipt:
            if set(receipt.namelist()) != names:
                raise ValueError("Archive has unexpected contents")
            for info in receipt.infolist():
                with receipt.open(info) as stream:
                    while stream.read(4 * 1024 * 1024):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Archive integrity check deadline")
        with draft.open("rb") as file:
            import os
            os.fsync(file.fileno())
        draft.replace(path)
        return path
    finally:
        draft.unlink(missing_ok=True)


def finalize(root, output, deadline):
    root = Path(root)
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()
             and not any(part.startswith(".") for part in p.relative_to(root).parts)
             and p.name not in {"CHECKSUMS.sha256", "RESULTS_MANIFEST.json"}]
    rows = []
    for p in files:
        if time.monotonic() >= deadline:
            raise TimeoutError("Result manifest deadline")
        rows.append({"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)})
    write_json(root / "RESULTS_MANIFEST.json", {"version": 1, "files": rows})
    checksums = "".join(f'{row["sha256"]}  {row["path"]}\n' for row in rows)
    checksums += f'{sha(root / "RESULTS_MANIFEST.json")}  RESULTS_MANIFEST.json\n'
    atomic(root / "CHECKSUMS.sha256", checksums.encode())
    files.extend([root / "CHECKSUMS.sha256", root / "RESULTS_MANIFEST.json"])
    size = sum(p.stat().st_size for p in files)
    if shutil.disk_usage(root).free < size + 128_000_000:
        raise RuntimeError("Insufficient free space for an independently verified result archive")
    return archive(output, [(f"RESULTS/{p.relative_to(root).as_posix()}", p) for p in files], deadline)


def core_snapshot(store, destination, deadline):
    """Write one bounded recovery package containing the immediately reusable core."""
    root = store.root
    parts = sorted((root / "manifests").glob("*.json")) + sorted((root / "environment").glob("*.json"))
    additions = [root / "PARTIAL_RESULTS.json", root / "job_ledger.jsonl"]
    parts += [path for path in additions if path.is_file()]
    total = sum(path.stat().st_size for path in parts)
    for entry in store.index.values():
        if entry["category"] not in {"correctness", "pilot", "baseline", "historical_models", "tools", "retrieval"}:
            continue
        path = store.shards / entry["file"]
        if total + path.stat().st_size > 64 * 1024**2:
            break
        total += path.stat().st_size
        parts.append(path)
    return archive(destination, [(f"RESULTS/{p.relative_to(root).as_posix()}", p) for p in parts], deadline)

def reproduction(root):
    destination = Path(root) / "reproduction"
    for file in REPRODUCTION + ["run_experiments.py"]:
        path = ROOT / file
        if path.is_file():
            atomic(destination / file, path.read_bytes())
    for path in (ROOT / "campaign").glob("*.py"):
        atomic(destination / "campaign" / path.name, path.read_bytes())


def make_upload(out, benchmarks=None):
    authentic = authenticate(PROJECT)
    sources = [("run_experiments.py", ROOT / "run_experiments.py"),
               ("kaggle_launcher.ipynb", ROOT / "kaggle_launcher.ipynb"),
               ("lifelm_v02_week_3/__init__.py", PROJECT / "lifelm_v02_week_3/__init__.py"),
               ("lifelm_v02_week_3/transformer.py", PROJECT / "lifelm_v02_week_3/transformer.py")]
    sources.extend((f"campaign/{p.name}", p) for p in sorted((ROOT / "campaign").glob("*.py"))
                   if p.name not in {"audit.py", "ingest_benchmarks.py"})
    sources.extend((f"lifelm_v02_week_3/inference/{name}.py", PROJECT / f"lifelm_v02_week_3/inference/{name}.py")
                   for name in BACKEND)
    sources.extend((file, ROOT / file) for file in REPRODUCTION +
                   ["frozen_panels.json", "golden_cpu.json", "ASSET_HASHES.json", "HISTORICAL_EVALUATION_PLAN.json"])
    sources.extend((f'assets/{k}.{"json" if k == "tokenizer" else "pt"}', asset_path(PROJECT, k)) for k in APPROVED)
    if benchmarks is not None:
        from .benchmarks import TASKS
        for name in TASKS:
            info = Path(benchmarks) / f"{name}.json"
            data = Path(benchmarks) / f"{name}.jsonl"
            if info.is_file() and data.is_file():
                receipt = read_json(info)
                if receipt["sha256"] != sha(data) or not receipt["license"] or receipt.get("local_only"):
                    raise ValueError(f"Benchmark {name} failed its supply receipt")
                sources.extend(((f"benchmarks/{data.name}", data), (f"benchmarks/{info.name}", info)))
                license_file = Path(benchmarks) / f"{name}.LICENSE.txt"
                if license_file.is_file():
                    sources.append((f"benchmarks/{license_file.name}", license_file))
    from itertools import chain
    from .historical import export_sources
    rows = []
    manifest = {"version": 2, "assets": authentic, "files": rows,
                "scope": "Private inference and public benchmark allowlist. Historical assets are exact tensor-only exports."}

    def members(stage):
        declared = 0
        for name, source in chain(sources, export_sources(stage)):
            if any(part.casefold() in FORBIDDEN_COMPONENTS for part in Path(name).parts):
                raise ValueError(f"Disallowed upload path {name}")
            license_name = None
            if name.startswith("benchmarks/"):
                license_name = read_json(Path(benchmarks) / (Path(name).name.split(".")[0] + ".json"))["license"]
            purpose = ("frozen asset" if name.startswith("assets/") else
                       "authenticated public evaluation" if license_name else
                       "frozen scientific input" if name.endswith(".json") else "code or documentation")
            size = source.stat().st_size
            declared += size
            if declared > MAX_INPUT:
                raise ValueError("Upload plan exceeds staging budget")
            rows.append({"path": name, "bytes": size, "sha256": sha(source), "purpose": purpose,
                         "dependency": "campaign runtime",
                         "required": not name.startswith(("benchmarks/", "assets/history/")) and name not in REPRODUCTION,
                         "privacy": "owner-controlled private Kaggle input" if not license_name else "public licensed evaluation",
                         "license": license_name, "kaggle_path": f"<attached dataset or extracted bundle>/{name}"})
            yield name, source
        path = Path(stage) / "KAGGLE_UPLOAD_MANIFEST.json"
        write_json(path, manifest)
        yield path.name, path

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lifelm-stage-", dir=out.parent) as stage:
        result = archive(out, members(stage), time.monotonic() + 1200)
        write_json(ROOT / "KAGGLE_UPLOAD_MANIFEST.json", manifest)
    return result


def verify_upload(root):
    root = Path(root)
    manifest = read_json(root / "KAGGLE_UPLOAD_MANIFEST.json")
    for row in manifest["files"]:
        p = root / row["path"]
        if not p.resolve().is_relative_to(root.resolve()) or not p.is_file() or p.stat().st_size != row["bytes"] or sha(p) != row["sha256"]:
            raise ValueError(f'Upload file does not match the hashed inventory: {row["path"]}')
    return authenticate(root)
