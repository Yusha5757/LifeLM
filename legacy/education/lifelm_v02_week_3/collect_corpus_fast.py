
import gzip
import hashlib
import json
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

from .collect_corpus import (
    ROOT,
    TARGETS,
    REPOSITORIES,
    CorpusStore,
    get_revisions,
    clean_text,
    valid_paper_license,
    ML_TERMS,
    MATH_SOURCES,
)


STOP = threading.Event()

EXTRA_ML_TERMS = (
    "foundation model",
    "large language model",
    "stochastic gradient",
    "convolutional network",
    "neural architecture",
    "language modeling",
    "model pretraining",
    "transfer learning",
    "fine-tuning",
    "fine tuning",
    "diffusion models",
    "vision transformer",
    "self-attention",
    "policy gradient",
    "gradient boosting",
)

ALL_ML_TERMS = ML_TERMS + EXTRA_ML_TERMS


def request_stop(signum, frame):
    print("\nStop requested. Preserving saved records.", flush=True)
    STOP.set()


def remote_key(name, revision, relative_path):
    return (
        f"datasets/{REPOSITORIES[name]}"
        f"@{revision}/{relative_path}"
    )


def download_shard(name, revision, relative_path):
    repo = REPOSITORIES[name]
    local_dir = ROOT / "raw_sources" / name

    for attempt in range(3):
        if STOP.is_set():
            return None

        try:
            path = hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                revision=revision,
                filename=relative_path,
                local_dir=local_dir,
            )

            return Path(path)

        except Exception as error:
            print(
                f"[{name}] Download attempt {attempt + 1} failed:",
                error,
                flush=True,
            )

            if attempt == 2:
                raise

            time.sleep(3 * (attempt + 1))

    return None


def local_parquet_rows(path):
    parquet = pq.ParquetFile(str(path))

    try:
        for batch in parquet.iter_batches(
            batch_size=64,
            use_threads=False,
        ):
            for row in batch.to_pylist():
                yield row
    finally:
        parquet.close()


def remote_parquet_rows(fs, path):
    with fs.open(path, "rb", block_size=4_194_304) as remote:
        parquet = pq.ParquetFile(remote)

        for batch in parquet.iter_batches(
            batch_size=64,
            use_threads=False,
        ):
            for row in batch.to_pylist():
                yield row


def collect_math(store, revision):
    print("[MATH] Starting local-shard collection", flush=True)

    files = [
        f"data/train-{i:05d}-of-00003.parquet"
        for i in range(3)
    ]

    for relative_path in files:
        if STOP.is_set() or store.full("math"):
            return

        key = remote_key("numina", revision, relative_path)

        if store.completed(key):
            continue

        print("[MATH] Downloading:", relative_path, flush=True)

        local = download_shard(
            "numina",
            revision,
            relative_path,
        )

        if local is None:
            return

        print("[MATH] Processing locally:", local, flush=True)

        for row in local_parquet_rows(local):
            if STOP.is_set() or store.full("math"):
                return

            if row.get("synthetic") is not False:
                continue

            if row.get("source") not in MATH_SOURCES:
                continue

            if row.get("problem_is_valid") != "Yes":
                continue

            if row.get("solution_is_valid") != "Yes":
                continue

            problem = clean_text(row.get("problem"))
            solution = clean_text(row.get("solution"))

            if len(problem) < 50 or len(solution) < 180:
                continue

            combined = problem + "\n\nSolution:\n" + solution

            if "![" in combined or "cdn.mathpix.com" in combined:
                continue

            document_id = hashlib.sha256(
                combined.encode("utf-8")
            ).hexdigest()

            store.add(
                "math",
                "Problem:\n" + combined,
                "NuminaMath-1.5",
                document_id,
                "Apache-2.0",
                "https://huggingface.co/datasets/AI-MO/NuminaMath-1.5",
            )

        store.mark_completed(key)

        print("[MATH] Finished:", relative_path, flush=True)

        local.unlink(missing_ok=True)

    print("[MATH] NuminaMath pass complete", flush=True)


def collect_papers(store, revision):
    print("[PAPERS] Starting local-shard collection", flush=True)

    api = HfApi()

    files = api.list_repo_files(
        repo_id=REPOSITORIES["papers"],
        repo_type="dataset",
        revision=revision,
    )

    files = sorted(
        path
        for path in files
        if path.startswith("v0/documents/")
        and path.endswith(".json.gz")
    )

    if not files:
        raise RuntimeError("No peS2o JSON.GZ files found")

    print("[PAPERS] Found", len(files), "shards", flush=True)

    for index, relative_path in enumerate(files, start=1):
        if STOP.is_set():
            return

        if store.full("math") and store.full("ml"):
            return

        key = remote_key("papers", revision, relative_path)

        if store.completed(key):
            continue

        print(
            f"[PAPERS] Downloading shard {index}/{len(files)}:",
            relative_path,
            flush=True,
        )

        local = download_shard(
            "papers",
            revision,
            relative_path,
        )

        if local is None:
            return

        print("[PAPERS] Processing locally:", local, flush=True)

        with gzip.open(local, "rt", encoding="utf-8") as archive:
            for line in archive:
                if STOP.is_set():
                    return

                if store.full("math") and store.full("ml"):
                    return

                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue

                metadata = row.get("metadata") or {}

                if not isinstance(metadata, dict):
                    continue

                license_name = (
                    metadata.get("license")
                    or metadata.get("oa_license")
                    or ""
                )

                if not valid_paper_license(license_name):
                    continue

                fields = metadata.get("extfieldsofstudy") or []

                if isinstance(fields, str):
                    fields = [fields]

                text = clean_text(row.get("text"))

                if len(text) < 1500:
                    continue

                beginning = text[:6000].lower()

                ml_relevant = any(
                    term in beginning
                    for term in ALL_ML_TERMS
                )

                if (
                    "Computer Science" in fields
                    and ml_relevant
                    and not store.full("ml")
                ):
                    category = "ml"

                elif (
                    "Mathematics" in fields
                    and not store.full("math")
                ):
                    category = "math"

                else:
                    continue

                document_id = (
                    row.get("id")
                    or hashlib.sha256(
                        text.encode("utf-8")
                    ).hexdigest()
                )

                store.add(
                    category,
                    text,
                    "peS2o",
                    str(document_id),
                    license_name,
                    metadata.get("oa_url") or "",
                )

        store.mark_completed(key)

        print(
            "[PAPERS] Finished:",
            relative_path,
            flush=True,
        )

        local.unlink(missing_ok=True)

    print("[PAPERS] peS2o pass complete", flush=True)


def collect_english(store, revision):
    print("[ENGLISH] Continuing remote Parquet reading", flush=True)

    fs = HfFileSystem()

    files = [
        f"sample/10BT/{i:03d}_00000.parquet"
        for i in range(14)
    ]

    for relative_path in files:
        if STOP.is_set() or store.full("english"):
            return

        key = remote_key("english", revision, relative_path)

        if store.completed(key):
            continue

        print("[ENGLISH] Reading:", relative_path, flush=True)

        for row in remote_parquet_rows(fs, key):
            if STOP.is_set() or store.full("english"):
                return

            text = clean_text(row.get("text"))

            if len(text) < 800:
                continue

            if (row.get("language_score") or 0) < 0.85:
                continue

            if (row.get("score") or 0) < 3:
                continue

            if "<script" in text.lower():
                continue

            document_id = (
                row.get("id")
                or hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest()
            )

            store.add(
                "english",
                text,
                "FineWeb-Edu",
                str(document_id),
                "ODC-By (dataset-level)",
                row.get("url") or "",
            )

        store.mark_completed(key)

    print("[ENGLISH] FineWeb-Edu pass complete", flush=True)


def main():
    signal.signal(signal.SIGINT, request_stop)

    revisions = get_revisions()

    store = CorpusStore()

    tasks = {
        "numina": collect_math,
        "papers": collect_papers,
        "english": collect_english,
    }

    errors = []

    try:
        print("\nSTARTING FAST CORPUS COLLECTION", flush=True)

        for category in TARGETS:
            print(
                category,
                f"{store.counts[category] / 1e9:.3f} GB already saved",
                flush=True,
            )

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(
                    function,
                    store,
                    revisions[name],
                ): name
                for name, function in tasks.items()
            }

            for future in as_completed(futures):
                name = futures[future]

                try:
                    future.result()
                    print(f"[{name}] Finished", flush=True)

                except Exception as error:
                    errors.append((name, str(error)))

                    print(
                        f"[{name}] ERROR:",
                        error,
                        flush=True,
                    )

        completed = store.report()

    finally:
        store.close()

    if STOP.is_set():
        print("\nStopped. Saved data is preserved.")
        raise SystemExit(130)

    if errors:
        print("\nErrors encountered:", errors)
        raise SystemExit(1)

    if not completed:
        print("\nSome collection targets remain unfilled.")
        print("Rerun to continue from saved progress.")
        raise SystemExit(2)

    print("\nALL THREE TARGETS REACHED!")


if __name__ == "__main__":
    main()
