
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from lifelm_v02.data import read_clean_corpus, split_corpus
from lifelm_v02.single_head_lm import SingularheadBPELM


checkpoint = torch.load(
    "artifacts_v02/week2/best_single_head.pt",
    map_location="cpu",
    weights_only=True
)

config = checkpoint["config"]
tokenizer = Tokenizer.from_file(checkpoint["tokenizer_path"])

assert tokenizer.get_vocab_size() == config["vocab_size"]

model = SingularheadBPELM(**config)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

print("Checkpoint reload: PASSED")
print("Saved step:", checkpoint["step"])

a = torch.tensor([[198, 2, 1023, 367]])
b = torch.tensor([[198, 2, 75, 417]])

with torch.no_grad():
    logits_a = model(a)
    logits_b = model(b)

assert logits_a.shape == (1, 4, config["vocab_size"])

assert torch.allclose(
    logits_a[:, :2, :],
    logits_b[:, :2, :],
    atol=1e-5,
    rtol=1e-5
)

print("Forward shape: PASSED")
print("Causal no-future-leakage: PASSED")

text = read_clean_corpus(
    Path("data/processed/life_os_corpus_clean.txt")
)
_, val_text, _ = split_corpus(text)

ids = torch.tensor(tokenizer.encode(val_text).ids, dtype=torch.long)

T = config["context_length"]
full_windows = (len(ids) - 1) // T

total_loss = 0.0
total_targets = 0

with torch.no_grad():
    for first in range(0, full_windows, 32):
        starts = range(
            first * T,
            min(first + 32, full_windows) * T,
            T
        )

        x = torch.stack([ids[s:s + T] for s in starts])
        y = torch.stack([ids[s + 1:s + T + 1] for s in starts])

        logits = model(x)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, config["vocab_size"]),
            y.reshape(-1),
            reduction="sum"
        )

        total_loss += loss_sum.item()
        total_targets += y.numel()

    start = full_windows * T

    if start < len(ids) - 1:
        x = ids[start:-1].unsqueeze(0)
        y = ids[start + 1:].unsqueeze(0)

        logits = model(x)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, config["vocab_size"]),
            y.reshape(-1),
            reduction="sum"
        )

        total_loss += loss_sum.item()
        total_targets += y.numel()

val_loss = total_loss / total_targets

print("Full validation targets:", total_targets)
print("Full validation loss:", round(val_loss, 4))
print("BPE-token perplexity:", round(math.exp(val_loss), 4))
print("Week 2 integrity checks: PASSED")
