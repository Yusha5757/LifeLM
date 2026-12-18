from pathlib import Path
import json
import numpy as np

root = Path("lifelm_v02_week_3/data/tokenized_v02")
manifest = json.loads((root / "manifest.json").read_text())

total = 0

for item in manifest:
    category = item["category"]
    split = item["split"]
    expected = item["tokens"]

    path = root / category / f"{split}.bin"
    actual_bytes = path.stat().st_size

    if actual_bytes != expected * 2:
        raise RuntimeError(f"Wrong file size: {path}")

    tokens = np.memmap(path, dtype="<u2", mode="r")

    if len(tokens) != expected or int(tokens[-1]) != 0:
        raise RuntimeError(f"Invalid token file: {path}")

    total += len(tokens)
    print(category, split, "OK", len(tokens))

print("FILES VERIFIED:", len(manifest))
print("TOTAL TOKEN IDS:", total)