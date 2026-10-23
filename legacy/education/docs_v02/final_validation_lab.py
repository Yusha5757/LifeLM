import math
import torch
import torch.nn as nn

from lifelm_v02.data import (
    read_clean_corpus,
    split_corpus,
    window_context_targets
)

from lifelm_v02.char_tokenizer import (
    build_char_vocab,
    encode
)

from lifelm_v02.model import CharMLP


CONTEXT_LENGTH = 8
BEST_MODEL_PATH = "artifacts_v02/week1/best_char_model.pt"

corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)

train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

val_ids = encode(
    val_text,
    stoi,
    unk_id
)

val_x, val_y = window_context_targets(
    val_ids,
    context_length=CONTEXT_LENGTH
)

print("Validation contexts shape:", val_x.shape)
print("Validation targets shape:", val_y.shape)

model = CharMLP(
    vocab_size=vocab_size,
    context_length=CONTEXT_LENGTH,
    embedding_dim=32,
    hidden_dim=128
)

state_dict = torch.load(
    BEST_MODEL_PATH,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

loss_fn = nn.CrossEntropyLoss()

EVAL_BATCH_SIZE = 1024

total_loss = 0.0
total_examples = 0

with torch.no_grad():

    for start in range(
        0,
        len(val_x),
        EVAL_BATCH_SIZE
    ):
        end = start + EVAL_BATCH_SIZE

        x_batch = val_x[start:end]
        y_batch = val_y[start:end]

        logits = model(x_batch)

        loss = loss_fn(
            logits,
            y_batch
        )

        batch_size = len(x_batch)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

final_val_loss = total_loss / total_examples

perplexity = math.exp(final_val_loss)

print("Validation examples:", total_examples)
print("Final validation loss:", final_val_loss)
print("Character-level perplexity:", perplexity)