import torch
import torch.nn as nn

from lifelm_v02.data import read_clean_corpus, split_corpus, sample_batch
from lifelm_v02.char_tokenizer import build_char_vocab, encode, sample_batch
from lifelm_v02.model import CharMLP

corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)
train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)
train_ids = encode(train_text, stoi, unk_id)

torch.manual_seed(42)

x, y = sample_batch(
    train_ids,
    context_length=8,
    batch_size=16
)
print('shape of x:', x.shape)
print('shape of y:', y.shape)
print('First Target ID:', y[0].item())

model = CharMLP(
    vocab_size=vocab_size,
    context_lenght=8
)

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr = 0.1
)

for step in range(201):
    optimizer.zero_grad(set_to_none=True)

    logits = model(x)
    loss = loss_fn(logits, y)

    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print(
            'step:',
            step,
            'loss:',
            loss.item()
        )

with torch.no_grad():
    final_logits = model(x)
    predictions = final_logits.argmax(dim=1)

correct = predictions == y
accuracy = correct.float().mean().item()

print("Predicted IDs:", predictions.tolist())
print("Target IDs:   ", y.tolist())
print("Correct:      ", correct.tolist())
print("Accuracy:     ", accuracy)