from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "life_os_corpus_clean.txt"
)


text = CLEAN_CORPUS_PATH.read_text(encoding="utf-8")

vocab = sorted(set(text))

vocab_size = len(vocab)

print("Vocabulary size:", vocab_size)
print("Vocabulary:", vocab)

char_to_id = {char: index for index, char in enumerate(vocab)}
id_to_char = {index: char for index, char in enumerate(vocab)}

print("ID for 'a':", char_to_id["a"])
print("Character for that ID:", id_to_char[char_to_id["a"]])

def encode(text):
    return [char_to_id[char] for char in text]


def decode(ids):
    return "".join(id_to_char[index] for index in ids)

sample = "machine learning"

encoded = encode(sample)
decoded = decode(encoded)

print("Original:", sample)
print("Encoded:", encoded)
print("Decoded:", decoded)
print("Round-trip works:", sample == decoded)