from pathlib import Path
import sqlite3

root = Path("lifelm_v02_week_3/data/corpus_v02")
separator = b"\n<|endoftext|>\n"

db = sqlite3.connect(root / "corpus.sqlite")

groups = [
    ("math", "NuminaMath-1.5"),
    ("math", "peS2o"),
    ("ml", "peS2o"),
    ("english", "FineWeb-Edu"),
]

for category, source in groups:
    rows = db.execute(
        """
        SELECT text_bytes, end_offset
        FROM documents
        WHERE category = ? AND source = ? AND split = 'train'
        ORDER BY text_hash
        LIMIT 2
        """,
        (category, source)
    ).fetchall()

    path = root / category / "train.txt"

    with path.open("rb") as file:
        for text_bytes, end_offset in rows:
            start = end_offset - text_bytes - len(separator)
            file.seek(start)
            text = file.read(text_bytes).decode("utf-8")

            print(f"\nCATEGORY: {category} | SOURCE: {source}")
            print("DOCUMENT SIZE:", text_bytes)
            print("TEXT:", text[:700])

db.close()