
from pathlib import Path
from collections import Counter
import sqlite3
import json

from lifelm_v02_week_3.quality_rules import quality_flag

root = Path("lifelm_v02_week_3/data/corpus_v02")
building = root.parent / "corpus_v02_clean_building"
destination = root.parent / "corpus_v02_clean"

separator = b"\n<|endoftext|>\n"

if building.exists() or destination.exists():
    raise SystemExit("Clean output already exists. Check it before rerunning.")

building.mkdir(parents=True)

db = sqlite3.connect(root / "corpus.sqlite")

counts = Counter()
accepted_bytes = Counter()

with (building / "decisions.jsonl").open("w", encoding="utf-8") as log:
    for category in ("math", "ml", "english"):
        (building / category).mkdir()

        for split in ("train", "validation", "test"):
            input_path = root / category / f"{split}.txt"
            output_path = building / category / f"{split}.txt"

            rows = db.execute(
                """
                SELECT text_hash, text_bytes, end_offset
                FROM documents
                WHERE category = ? AND split = ?
                ORDER BY end_offset
                """,
                (category, split)
            )

            with input_path.open("rb") as source:
                with output_path.open("wb") as output:
                    for text_hash, text_bytes, end_offset in rows:
                        start = end_offset - text_bytes - len(separator)

                        source.seek(start)
                        raw = source.read(text_bytes)

                        if len(raw) != text_bytes:
                            raise RuntimeError("Document read was incomplete")

                        text = raw.decode("utf-8")
                        flag = quality_flag(category, text)

                        counts[(category, flag)] += 1

                        log.write(json.dumps({
                            "text_hash": text_hash,
                            "category": category,
                            "split": split,
                            "decision": flag
                        }) + "\n")

                        if flag == "keep_candidate":
                            output.write(raw)
                            output.write(separator)
                            accepted_bytes[category] += text_bytes

            print("Finished:", category, split, flush=True)

db.close()

print("\nFILTERING REPORT")

for category in ("math", "ml", "english"):
    print(category, f"{accepted_bytes[category] / 1e9:.3f} GB kept")

print("Documents kept:", sum(
    count for (category, flag), count in counts.items()
    if flag == "keep_candidate"
))

print("Documents flagged:", sum(
    count for (category, flag), count in counts.items()
    if flag != "keep_candidate"
))

building.rename(destination)

print("\nClean-candidate corpus saved:", destination)
