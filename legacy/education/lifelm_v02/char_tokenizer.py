from lifelm_v02.data import read_clean_corpus, split_corpus, sample_batch

def build_char_vocab(train_text):
    chars = sorted(set(train_text))

    stoi = {char: i for i, char in enumerate(chars)}

    unk_id = len(chars)
    vocab_size = len(chars) + 1

    itos = {i: char for i, char in enumerate(chars)}

    return stoi, itos, unk_id, vocab_size


def encode(text, stoi, unk_id):
    ids = []

    for char in text:
        ids.append(stoi.get(char, unk_id))

    return ids

def decode(ids, itos, unk_id):
    chars = []

    for token_id in ids:
        if token_id == unk_id:
            chars.append("�")
        else:
            chars.append(itos[token_id])

    return "".join(chars)

if __name__ == "__main__":
    text = read_clean_corpus("data/processed/life_os_corpus_clean.txt")
    train_text, val_text, old_test_text = split_corpus(text)

    stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

    print("Known training characters:", len(stoi))
    print("UNK ID:", unk_id)
    print("Vocabulary size:", vocab_size)
    toy_stoi = {
    "a": 0,
    "b": 1,
    "c": 2,
    }

    toy_unk_id = 3

    toy_ids = encode("cabx", toy_stoi, toy_unk_id)

    print("Toy encoded IDs:", toy_ids)

    sample_text = "machine"

    sample_ids = encode(sample_text, stoi, unk_id)
    decoded_text = decode(sample_ids, itos, unk_id)

    print("Original:", sample_text)
    print("Encoded:", sample_ids)
    print("Decoded:", decoded_text)
    print("Round trip matches:", decoded_text == sample_text)

    train_ids = encode(train_text, stoi, unk_id)
    val_ids = encode(val_text, stoi, unk_id)

    print("Training IDs:", len(train_ids))
    print("Validation IDs:", len(val_ids))

    val_unk_count = sum(
        1 for token_id in val_ids
        if token_id == unk_id
    )

    print("Unknown validation characters:", val_unk_count)

    batch_x, batch_y = sample_batch(
    train_ids,
    context_length=8,
    batch_size=4
    )

    print("Real batch x:")
    print(batch_x)

    print("Real batch y:")
    print(batch_y)

    print("Real batch x shape:", batch_x.shape)
    print("Real batch y shape:", batch_y.shape)

    first_context_ids = batch_x[0].tolist()
    first_target_id = batch_y[0].item()

    first_context_text = decode(first_context_ids, itos, unk_id)
    first_target_text = decode([first_target_id], itos, unk_id)

    print("First real context:", repr(first_context_text))
    print("First real target:", repr(first_target_text))

    