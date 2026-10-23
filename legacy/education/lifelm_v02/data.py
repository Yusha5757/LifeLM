import torch

def read_clean_corpus(path):
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()

    return text

def split_corpus(text):
    n = len(text)

    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_text = text[:train_end]
    val_text = text[train_end:val_end]
    old_test_text = text[val_end:]

    return train_text, val_text, old_test_text


def window_context_targets(ids, context_length):
    contexts = []
    targets = []

    for i in range(len(ids) - context_length):
        context = ids[i:i + context_length]
        target = ids[i + context_length]

        contexts.append(context)
        targets.append(target)

    x = torch.tensor(contexts, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)

    return x, y

def sample_batch(ids, context_length, batch_size):
    starts = torch.randint(
        0,
        len(ids) - context_length,
        (batch_size,)
    )

    contexts = []
    targets = []

    for start in starts.tolist():
        context = ids[start:start + context_length]
        target = ids[start + context_length]

        contexts.append(context)
        targets.append(target)

    x = torch.tensor(contexts, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)

    return x, y




if __name__ == "__main__":
    text = read_clean_corpus("data/processed/life_os_corpus_clean.txt")

    train_text, val_text, old_test_text = split_corpus(text)

    print("Full corpus:", len(text))
    print("Train:", len(train_text))
    print("Validation:", len(val_text))
    print("Old test:", len(old_test_text))

    machine_ids = [79, 67, 69, 74, 75, 80, 71]

    x, y = window_context_targets(machine_ids, 3)

    print("x:")
    print(x)

    print("y:")
    print(y)

    print("x shape:", x.shape)
    print("y shape:", y.shape)
    print("x dtype:", x.dtype)
    print("y dtype:", y.dtype)
    batch_x, batch_y = sample_batch(
    machine_ids,
    context_length=3,
    batch_size=2
    )

    print("Sampled batch x:")
    print(batch_x)

    print("Sampled batch y:")
    print(batch_y)

    print("Batch x shape:", batch_x.shape)
    print("Batch y shape:", batch_y.shape)



