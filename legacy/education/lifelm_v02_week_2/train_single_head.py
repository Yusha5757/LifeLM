import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from pathlib import Path
from lifelm_v02.data import read_clean_corpus, split_corpus
from lifelm_v02.single_head_lm import SingularheadBPELM

BATCH_SIZE = 32
CONTEXT_LENGTH = 64
EMBEDDING_DIM = 128
MAX_STEPS = 10000
EVAL_EVERY = 100
LEARNING_RATE = 0.0003

text = read_clean_corpus(Path("data/processed/life_os_corpus_clean.txt"))

train_text, val_text, _ = split_corpus(text)

tokenizer = Tokenizer.from_file(
    "artifacts_v02/week2/bpe_tokenizer.json"
)

model = SingularheadBPELM(
    vocab_size=tokenizer.get_vocab_size(),
    embedding_dim=EMBEDDING_DIM,
    context_length=CONTEXT_LENGTH,
)

train_ids = torch.tensor(
    tokenizer.encode(train_text).ids,
    dtype=torch.long
)

val_ids = torch.tensor(
    tokenizer.encode(val_text).ids,
    dtype=torch.long
)

print("Training tokens:", len(train_ids))
print("Validation tokens:", len(val_ids))

assert len(train_ids) > CONTEXT_LENGTH
assert len(val_ids) > CONTEXT_LENGTH

def get_batch(token_ids):
    starts = torch.randint(
        0,
        len(token_ids) - CONTEXT_LENGTH,
        (BATCH_SIZE,)
    )

    x_rows = []
    y_rows = []

    for start in starts.tolist():
        x = token_ids[start:start + CONTEXT_LENGTH]
        y = token_ids[start + 1:start + CONTEXT_LENGTH + 1]

        x_rows.append(x)
        y_rows.append(y)

    x_batch = torch.stack(x_rows)
    y_batch = torch.stack(y_rows)

    return x_batch, y_batch

validation_batches = [
    get_batch(val_ids)
    for _ in range(16)
]


@torch.no_grad()
def evaluate_validation():
    model.eval()

    losses = []

    for x_val, y_val in validation_batches:
        logits = model(x_val)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y_val.reshape(-1)
        )

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)



checkpoint_path = Path(
    "artifacts_v02/week2/best_single_head.pt"
)
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

best_val_loss = float("inf")

print(f"Initial validation loss: {evaluate_validation():.4f}")

for step in range(1, MAX_STEPS + 1):
    model.train()

    x_batch, y_batch = get_batch(train_ids)

    logits = model(x_batch)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        y_batch.reshape(-1)
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step == 1 or step % EVAL_EVERY == 0 or step == MAX_STEPS:
        val_loss = evaluate_validation()

        print(
            f"Step {step} | "
            f"Train batch loss: {loss.item():.4f} | "
            f"Validation loss: {val_loss:.4f}",
            flush=True
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": step,
                "val_loss": best_val_loss,
                "config": {
                    "vocab_size": tokenizer.get_vocab_size(),
                    "embedding_dim": EMBEDDING_DIM,
                    "context_length": CONTEXT_LENGTH
                },
                "tokenizer_path": "artifacts_v02/week2/bpe_tokenizer.json"
            }, checkpoint_path)

            print(f"Saved new best checkpoint at step {step}", flush=True)

print("Training run complete.")
print("Best sampled validation loss:", best_val_loss)
print("Checkpoint:", checkpoint_path)