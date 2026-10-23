import torch
import torch.nn as nn

from lifelm_v02.data import (
    read_clean_corpus,
    split_corpus,
    sample_batch
)

from lifelm_v02.char_tokenizer import (
    build_char_vocab,
    encode
)

from lifelm_v02.model import CharMLP

BEST_MODEL_PATH = "artifacts_v02/week1/best_char_model.pt"

CONTEXT_LENGTH = 8
EMBEDDING_DIM = 32
HIDDEN_DIM = 128
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
SEED = 42
NUM_STEPS = 20001
EVAL_EVERY = 100 
PATIENCE = 10

corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)

train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

train_ids = encode(
    train_text,
    stoi,
    unk_id
)

val_ids = encode(
    val_text,
    stoi,
    unk_id
)

torch.manual_seed(42)

model = CharMLP(
    vocab_size=vocab_size,
    context_length=CONTEXT_LENGTH,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM
)
loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

def train_step(model, optimizer, loss_fn, train_ids):
    x, y = sample_batch(
        train_ids,
        context_length=CONTEXT_LENGTH,
        batch_size=BATCH_SIZE
    )

    optimizer.zero_grad(set_to_none=True)

    logits = model(x)

    loss = loss_fn(logits, y)

    loss.backward()

    optimizer.step()

    return loss.item()

val_x, val_y = sample_batch(
    val_ids,
    context_length=CONTEXT_LENGTH,
    batch_size=256
)

def validation_loss(model, loss_fn, val_x, val_y):
    model.eval()

    with torch.no_grad():
        val_logits = model(val_x)
        val_loss = loss_fn(val_logits, val_y)

        return val_loss.item()

best_val_score = float('inf')
check_without_improvement = 0


for step in range(NUM_STEPS):
    train_loss = train_step(
        model,
        optimizer,
        loss_fn,
        train_ids
    )

    if step % EVAL_EVERY == 0:
        val_loss = validation_loss(
            model,
            loss_fn,
            val_x,
            val_y
        )

        if val_loss < best_val_score:
            best_val_score = val_loss
            check_without_improvement = 0

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH,

            )
            print('saved new best model:', best_val_score)

        else:
            check_without_improvement += 1

        if check_without_improvement >= PATIENCE:
                print(
                    'Early stopping no validation imporvent for',
                    PATIENCE,
                    'checks'
                )
                break
        print(
            'step:',
            step,
            'train_loss:',
            train_loss,
            'val_loss:',
            val_loss
        )




