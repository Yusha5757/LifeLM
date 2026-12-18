
from pathlib import Path
import json
import os
import numpy as np
from tokenizers import Tokenizer

corpus = Path("lifelm_v02_week_3/data/corpus_v02_clean")
tokenizer_path = Path("lifelm_v02_week_3/data/bpe_16k/tokenizer.json")
output_dir = Path("lifelm_v02_week_3/data/tokenized_v02")

tokenizer = Tokenizer.from_file(str(tokenizer_path))
end_token = "<|endoftext|>"
end_id = tokenizer.token_to_id(end_token)

assert tokenizer.get_vocab_size() == 16384
assert end_id is not None

output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / ".gitignore").write_text("*\n!.gitignore\n")

def encode_split(category, split):
    input_path = corpus / category / f"{split}.txt"
    folder = output_dir / category
    folder.mkdir(parents=True, exist_ok=True)

    final_path = folder / f"{split}.bin"
    temporary_path = folder / f"{split}.bin.partial"
    stats_path = folder / f"{split}_stats.json"

    if final_path.exists() and stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if final_path.stat().st_size != stats["tokens"] * 2:
            raise RuntimeError(f"Token file size mismatch: {final_path}")
        print("Already completed:", category, split, flush=True)
        return stats

    if final_path.exists():
        raise RuntimeError(f"Unverified token file exists: {final_path}")

    document = []
    document_count = 0
    token_count = 0

    with input_path.open("r", encoding="utf-8") as source:
        with temporary_path.open("wb") as destination:
            for line in source:
                if line.strip() == end_token:
                    text = "".join(document)

                    if not text.strip():
                        raise ValueError("Empty document encountered")

                    ids = tokenizer.encode(
                        text,
                        add_special_tokens=False
                    ).ids

                    ids.append(end_id)

                    tokens = np.asarray(ids, dtype="<u2")
                    tokens.tofile(destination)

                    document_count += 1
                    token_count += len(ids)
                    document = []

                    if document_count % 10000 == 0:
                        print(
                            category,
                            split,
                            "documents:", document_count,
                            "tokens:", token_count,
                            flush=True
                        )
                else:
                    document.append(line)

            if document:
                raise ValueError(f"Incomplete document in {input_path}")

            destination.flush()
            os.fsync(destination.fileno())

    os.replace(temporary_path, final_path)

    stats = {
        "category": category,
        "split": split,
        "documents": document_count,
        "tokens": token_count,
        "dtype": "uint16_little_endian",
        "end_token_id": end_id
    }

    stats_path.write_text(json.dumps(stats, indent=2))

    print("FINISHED:", category, split, stats, flush=True)
    return stats


all_stats = []

for category in ("math", "ml", "english"):
    for split in ("train", "validation", "test"):
        all_stats.append(encode_split(category, split))

(output_dir / "manifest.json").write_text(
    json.dumps(all_stats, indent=2)
)

print("\nALL NINE SPLITS ENCODED")
print("TOTAL TOKENS:", sum(item["tokens"] for item in all_stats))
print("SAVED TO:", output_dir)
