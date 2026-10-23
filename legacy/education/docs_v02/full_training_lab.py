from lifelm_v02.data import read_clean_corpus, split_corpus
from lifelm_v02.char_tokenizer import build_char_vocab, encode, sample_batch
from lifelm_v02.model import CharMLP
import torch
import torch.nn as nn

corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)

train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

train_ids = encode(train_text, stoi, unk_id)

val_ids = encode(val_text, stoi, unk_id)

torch.manual_seed(42)

model = CharMLP(
    vocab_size=vocab_size,
    context_length=8,
    embedding_dim=32,
    hidden_dim=128
)

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3
)

val_x, val_y = sample_batch(
    val_ids,
    context_length=8,
    batch_size=265
)

model.train()

for step in range(201):

    x, y = sample_batch(
        train_ids,
        context_length=8,
        batch_size=64
    )

    optimizer.zero_grad(set_to_none=True)

    logits = model(x)

    loss = loss_fn(logits, y)

    loss.backward()

    optimizer.step()

    if step % 20 == 0:
        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = loss_fn(val_logits, val_y)
        model.train()

        print(
            'step:', step,
            'train_loss:', loss.item(),
            'val_loss:', val_loss.item()
        )



# print(model)

# print(
#     "Number of parameters:",
#     sum(p.numel() for p in model.parameters())
# )