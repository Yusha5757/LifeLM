import json

from lifelm_v02.data import read_clean_corpus, split_corpus
from lifelm_v02.char_tokenizer import build_char_vocab


corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)
train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

config = {
    "context_length": 8,
    "embedding_dim": 32,
    "hidden_dim": 128,
    "vocab_size": vocab_size,
    "unk_id": unk_id,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "seed": 42,
    "eval_every": 100,
    "patience": 10,
    "generation_temperature": 0.5,
}

vocab_data = {
    "stoi": stoi,
    "unk_id": unk_id,
    "vocab_size": vocab_size,
}

with open(
    "artifacts_v02/week1/config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        config,
        file,
        indent=2,
        ensure_ascii=False
    )


with open(
    "artifacts_v02/week1/char_vocab.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        vocab_data,
        file,
        indent=2,
        ensure_ascii=False
    )
