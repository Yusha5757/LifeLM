from pathlib import Path
from lifelm_v02.data import read_clean_corpus, split_corpus
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

def main():
    corpus_path = Path("data/processed/life_os_corpus_clean.txt")

    text = read_clean_corpus(corpus_path)
    train_text, val_text, _ = split_corpus(text)

    print("Training characters:", len(train_text))
    print("Validation characters:", len(val_text))

    tokenizer = Tokenizer(models.BPE())

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=1024,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator([train_text], trainer=trainer)

    print("Learned vocabulary size:", tokenizer.get_vocab_size())

    sample = "machine learning"
    encoded = tokenizer.encode(sample)

    print("Tokens:", encoded.tokens)
    print("Token IDs:", encoded.ids)
    print("Decoded text:", tokenizer.decode(encoded.ids))

    save_path = Path("artifacts_v02/week2/bpe_tokenizer.json")

    save_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer.save(str(save_path))
    print('Tokenizer saved to:', save_path)
if __name__ == "__main__":
    main()