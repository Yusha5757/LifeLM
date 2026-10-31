from pathlib import Path
from tokenizers import Tokenizer

save_path = Path("artifacts_v02/week2/bpe_tokenizer.json")

loaded = Tokenizer.from_file(str(save_path))

sample = "machine learning"
encoded = loaded.encode(sample)

print("Vocabulary size:", loaded.get_vocab_size())
print("Tokens:", encoded.tokens)
print("IDs:", encoded.ids)
print("Decoded:", loaded.decode(encoded.ids))

ids = encoded.ids

inputs = ids[:-1]
targets = ids[1:]

print('input:', inputs)
print('target:', targets)
print('Aliigned pairs:', list(zip(inputs, targets)))