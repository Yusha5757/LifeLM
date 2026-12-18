
from pathlib import Path
import json

from tokenizers import ByteLevelBPETokenizer

corpus = Path("lifelm_v02_week_3/data/corpus_v02_clean")
output = Path("lifelm_v02_week_3/data/bpe_16k")

vocab_size = 16384
sample_every = 1
end_token = "<|endoftext|>"

def training_documents():
    for category in ("math", "ml", "english"):
        path = corpus / category / "train.txt"
        document = []
        index = 0
        selected = 0

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip() == end_token:
                    if index % sample_every == 0:
                        yield "".join(document)
                        selected += 1

                    document = []
                    index += 1
                else:
                    document.append(line)

        if document:
            raise ValueError(f"Incomplete final document in {path}")

        print(category, "documents:", index, "sampled:", selected, flush=True)

if (output / "tokenizer.json").exists():
    raise SystemExit("Tokenizer already exists. Refusing to overwrite.")

tokenizer = ByteLevelBPETokenizer(add_prefix_space=False)

tokenizer.train_from_iterator(
    training_documents(),
    vocab_size=vocab_size,
    min_frequency=2,
    special_tokens=[end_token],
    show_progress=True
)

output.mkdir(parents=True, exist_ok=True)

tokenizer.save_model(str(output))
tokenizer.save(str(output / "tokenizer.json"))

settings = {
    "vocab_size_target": vocab_size,
    "sample_every": sample_every,
    "special_tokens": [end_token],
    "training_categories": ["math", "ml", "english"],
    "training_split_only": True
}

(output / "training_settings.json").write_text(
    json.dumps(settings, indent=2),
    encoding="utf-8"
)

example = "machine learning improves predictions"
encoded = tokenizer.encode(example)

print("\nACTUAL VOCAB SIZE:", tokenizer.get_vocab_size())
print("END TOKEN ID:", tokenizer.token_to_id(end_token))
print("TOKEN PIECES:", encoded.tokens)
print("TOKEN IDS:", encoded.ids)
print("DECODED:", tokenizer.decode(encoded.ids))
print("SAVED TO:", output)
