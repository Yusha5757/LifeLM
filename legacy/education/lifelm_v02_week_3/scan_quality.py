
from pathlib import Path
from collections import Counter
import sqlite3

from lifelm_v02_week_3.quality_rules import quality_flag

root = Path("lifelm_v02_week_3/data/corpus_v02")
db = sqlite3.connect(root / "corpus.sqlite")

separator_size = len(b"\n<|endoftext|>\n")

counts = Counter()
sizes = Counter()
total = 0

current_file = None
current_group = None

try:
    rows = db.execute(
        """
        SELECT category, split, text_bytes, end_offset
        FROM documents
        ORDER BY category, split, end_offset
        """
    )

    for category, split, text_bytes, end_offset in rows:
        group = (category, split)

        if group != current_group:
            if current_file is not None:
                current_file.close()

            path = root / category / f"{split}.txt"
            current_file = path.open("rb")
            current_group = group

        start = end_offset - text_bytes - separator_size
        current_file.seek(start)

        text = current_file.read(text_bytes).decode("utf-8")
        flag = quality_flag(category, text)

        counts[(category, flag)] += 1
        sizes[(category, flag)] += text_bytes

        total += 1

        if total % 50000 == 0:
            print("Documents scanned:", total, flush=True)

finally:
    if current_file is not None:
        current_file.close()

    db.close()

print("\nTOTAL DOCUMENTS:", total)

for category in ("math", "ml", "english"):
    print("\nCATEGORY:", category)

    for flag in ("keep_candidate", "broken_latex", "review_ml"):
        count = counts[(category, flag)]
        size_gb = sizes[(category, flag)] / 1_000_000_000

        print(flag, count, f"{size_gb:.3f} GB")
