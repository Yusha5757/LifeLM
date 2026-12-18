
import gzip
import hashlib
import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem


ROOT = Path("lifelm_v02_week_3/data/corpus_v02")

TARGETS = {
    "math": 1_800_000_000,
    "ml": 1_600_000_000,
    "english": 600_000_000,
}

REPOSITORIES = {
    "numina": "AI-MO/NuminaMath-1.5",
    "papers": "common-pile/peS2o",
    "english": "HuggingFaceFW/fineweb-edu",
}

ML_TERMS = (
    "machine learning",
    "deep learning",
    "neural network",
    "neural networks",
    "language model",
    "language models",
    "transformer",
    "reinforcement learning",
    "representation learning",
    "gradient descent",
    "gradient-based optimization",
    "computer vision",
    "natural language processing",
    "self-supervised learning",
    "supervised learning",
    "unsupervised learning",
    "diffusion model",
    "generative model",
    "attention mechanism",
    "backpropagation",
)

MATH_SOURCES = {
    "olympiads",
    "olympiads_ref",
    "aops_forum",
}

SEPARATOR = b"\n<|endoftext|>\n"


def clean_text(value):
    if not isinstance(value, str):
        return ""

    value = value.replace("\x00", "")
    value = value.replace("\r\n", "\n")
    value = value.replace("\r", "\n")
    value = re.sub(r"\n{5,}", "\n\n\n", value)

    return value.strip()


def valid_paper_license(value):
    if not value:
        return False

    normalized = re.sub(r"[^A-Z0-9]", "", str(value).upper())

    if "ND" in normalized or "NC" in normalized:
        return False

    return normalized.startswith(
        ("CCBY", "CC0", "PDDL", "PUBLICDOMAIN")
    )


def choose_split(document_key):
    digest = hashlib.sha256(document_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100

    if bucket < 98:
        return "train"

    if bucket == 98:
        return "validation"

    return "test"


def get_revisions():
    ROOT.mkdir(parents=True, exist_ok=True)

    revisions_path = ROOT / "source_revisions.json"

    if revisions_path.exists():
        return json.loads(revisions_path.read_text())

    api = HfApi()
    revisions = {}

    for key, repository in REPOSITORIES.items():
        print("Checking repository:", repository, flush=True)
        info = api.dataset_info(repository)
        revisions[key] = info.sha

    revisions_path.write_text(
        json.dumps(revisions, indent=2),
        encoding="utf-8",
    )

    return revisions


class CorpusStore:
    def __init__(self):
        ROOT.mkdir(parents=True, exist_ok=True)

        (ROOT / ".gitignore").write_text(
            "*\n!.gitignore\n",
            encoding="utf-8",
        )

        self.lock = threading.RLock()

        self.db = sqlite3.connect(
            ROOT / "corpus.sqlite",
            check_same_thread=False,
        )

        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                text_hash TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                split TEXT NOT NULL,
                text_bytes INTEGER NOT NULL,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                license TEXT NOT NULL,
                source_url TEXT NOT NULL,
                end_offset INTEGER NOT NULL
            )
            """
        )

        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS completed_files (
                path TEXT PRIMARY KEY
            )
            """
        )

        self.db.commit()

        self.counts = dict.fromkeys(TARGETS, 0)

        for category, total in self.db.execute(
            "SELECT category, SUM(text_bytes) "
            "FROM documents GROUP BY category"
        ):
            self.counts[category] = total

        self.handles = {}

        for category in TARGETS:
            folder = ROOT / category
            folder.mkdir(parents=True, exist_ok=True)

            for split in ("train", "validation", "test"):
                path = folder / f"{split}.txt"

                row = self.db.execute(
                    """
                    SELECT MAX(end_offset)
                    FROM documents
                    WHERE category = ? AND split = ?
                    """,
                    (category, split),
                ).fetchone()

                expected = row[0] or 0

                if path.exists():
                    actual = path.stat().st_size

                    if actual < expected:
                        raise RuntimeError(
                            f"Corpus file is shorter than database: {path}"
                        )

                    if actual > expected:
                        with path.open("r+b") as handle:
                            handle.truncate(expected)

                elif expected:
                    raise RuntimeError(
                        f"Missing existing corpus file: {path}"
                    )

                self.handles[(category, split)] = path.open("ab")

    def full(self, category):
        with self.lock:
            return self.counts[category] >= TARGETS[category]

    def completed(self, path):
        with self.lock:
            return self.db.execute(
                "SELECT 1 FROM completed_files WHERE path = ?",
                (path,),
            ).fetchone() is not None

    def mark_completed(self, path):
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO completed_files(path) VALUES (?)",
                (path,),
            )
            self.db.commit()

    def add(self, category, text, source, source_id, license_name, url):
        text = clean_text(text)

        if len(text) < 350 or len(text) > 200_000:
            return False

        encoded = text.encode("utf-8")
        text_hash = hashlib.sha256(encoded).hexdigest()

        document_key = f"{source}:{source_id}"
        split = choose_split(document_key)

        with self.lock:
            if self.counts[category] >= TARGETS[category]:
                return False

            exists = self.db.execute(
                "SELECT 1 FROM documents WHERE text_hash = ?",
                (text_hash,),
            ).fetchone()

            if exists:
                return False

            output = self.handles[(category, split)]
            old_offset = output.tell()

            try:
                self.db.execute(
                    """
                    INSERT INTO documents (
                        text_hash,
                        category,
                        split,
                        text_bytes,
                        source,
                        source_id,
                        license,
                        source_url,
                        end_offset
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        text_hash,
                        category,
                        split,
                        len(encoded),
                        source,
                        str(source_id),
                        str(license_name),
                        str(url),
                        old_offset + len(encoded) + len(SEPARATOR),
                    ),
                )

                output.write(encoded)
                output.write(SEPARATOR)
                output.flush()

                self.db.commit()

            except Exception:
                self.db.rollback()
                output.truncate(old_offset)
                output.seek(old_offset)
                raise

            self.counts[category] += len(encoded)

            if self.counts[category] % 100_000_000 < len(encoded):
                gb = self.counts[category] / 1_000_000_000
                print(
                    f"[{category}] {gb:.3f} GB accepted",
                    flush=True,
                )

            return True

    def report(self):
        print("\nFINAL COLLECTION REPORT", flush=True)

        for category in TARGETS:
            actual = self.counts[category]
            target = TARGETS[category]

            print(
                category,
                f"{actual / 1e9:.3f} GB",
                f"/ {target / 1e9:.3f} GB",
                flush=True,
            )

        print("\nAccepted documents by source and split:")

        for row in self.db.execute(
            """
            SELECT category, source, split, COUNT(*), SUM(text_bytes)
            FROM documents
            GROUP BY category, source, split
            ORDER BY category, source, split
            """
        ):
            print(row)

        with (ROOT / "provenance.jsonl").open(
            "w",
            encoding="utf-8",
        ) as output:
            cursor = self.db.execute(
                """
                SELECT category, split, source, source_id,
                       license, source_url, text_bytes, text_hash
                FROM documents
                """
            )

            for row in cursor:
                record = {
                    "category": row[0],
                    "split": row[1],
                    "source": row[2],
                    "source_id": row[3],
                    "license": row[4],
                    "url": row[5],
                    "text_bytes": row[6],
                    "sha256": row[7],
                }

                output.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        return all(
            self.counts[category] >= TARGETS[category]
            for category in TARGETS
        )

    def close(self):
        for output in self.handles.values():
            output.flush()
            output.close()

        self.db.close()


def parquet_rows(fs, path):
    with fs.open(path, "rb", block_size=2_097_152) as remote:
        parquet = pq.ParquetFile(remote)

        for batch in parquet.iter_batches(
            batch_size=64,
            use_threads=False,
        ):
            for row in batch.to_pylist():
                yield row


def collect_numina(store, revision):
    print("[MATH] Starting NuminaMath 1.5", flush=True)

    fs = HfFileSystem()
    prefix = (
        "datasets/AI-MO/NuminaMath-1.5"
        f"@{revision}/data"
    )

    files = sorted(fs.glob(prefix + "/*.parquet"))

    if not files:
        raise RuntimeError("No NuminaMath Parquet files found")

    for path in files:
        if store.full("math"):
            return

        if store.completed(path):
            continue

        print("[MATH] Reading:", path, flush=True)

        for row in parquet_rows(fs, path):
            if store.full("math"):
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

            if "![" in combined:
                continue

            if "cdn.mathpix.com" in combined:
                continue

            source_id = hashlib.sha256(
                combined.encode("utf-8")
            ).hexdigest()

            store.add(
                "math",
                "Problem:\n" + combined,
                "NuminaMath-1.5",
                source_id,
                "Apache-2.0",
                "https://huggingface.co/datasets/AI-MO/NuminaMath-1.5",
            )

        store.mark_completed(path)

    print("[MATH] NuminaMath pass complete", flush=True)


def collect_papers(store, revision):
    print("[PAPERS] Starting peS2o", flush=True)

    fs = HfFileSystem()
    prefix = (
        "datasets/common-pile/peS2o"
        f"@{revision}/v0/documents"
    )

    files = sorted(fs.glob(prefix + "/*.gz"))

    if not files:
        raise RuntimeError("No peS2o compressed files found")

    for path in files:
        if store.full("math") and store.full("ml"):
            return

        if store.completed(path):
            continue

        print("[PAPERS] Reading:", path, flush=True)

        with fs.open(path, "rb", block_size=2_097_152) as remote:
            with gzip.GzipFile(fileobj=remote, mode="rb") as archive:
                for line in archive:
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
                        term in beginning for term in ML_TERMS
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

                    store.add(
                        category,
                        text,
                        "peS2o",
                        row.get("id") or hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest(),
                        license_name,
                        metadata.get("oa_url") or "",
                    )

        store.mark_completed(path)

    print("[PAPERS] peS2o pass complete", flush=True)


def collect_english(store, revision):
    print("[ENGLISH] Starting FineWeb-Edu", flush=True)

    fs = HfFileSystem()
    prefix = (
        "datasets/HuggingFaceFW/fineweb-edu"
        f"@{revision}/sample/10BT"
    )

    files = sorted(fs.glob(prefix + "/*.parquet"))

    if not files:
        raise RuntimeError("No FineWeb-Edu Parquet files found")

    for path in files:
        if store.full("english"):
            return

        if store.completed(path):
            continue

        print("[ENGLISH] Reading:", path, flush=True)

        for row in parquet_rows(fs, path):
            if store.full("english"):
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

            store.add(
                "english",
                text,
                "FineWeb-Edu",
                row.get("id") or hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
                "ODC-By (dataset-level)",
                row.get("url") or "",
            )

        store.mark_completed(path)

    print("[ENGLISH] FineWeb-Edu pass complete", flush=True)


def main():
    revisions = get_revisions()
    store = CorpusStore()
    errors = []

    jobs = {
        "numina": collect_numina,
        "papers": collect_papers,
        "english": collect_english,
    }

    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(
                    function,
                    store,
                    revisions[name],
                ): name
                for name, function in jobs.items()
            }

            for future in as_completed(futures):
                name = futures[future]

                try:
                    future.result()
                    print(f"[{name}] Worker finished", flush=True)

                except Exception as error:
                    errors.append((name, str(error)))
                    print(
                        f"[{name}] ERROR: {error}",
                        flush=True,
                    )

        complete = store.report()

    finally:
        store.close()

    if errors:
        print("\nWorker errors:", errors)

    if not complete:
        print("\nSome targets are not filled yet.")
        print("The accepted data has been saved.")
        print("You can rerun this command to continue.")
        raise SystemExit(2)

    print("\nAll three corpus targets reached!")


if __name__ == "__main__":
    main()
