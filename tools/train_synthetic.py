"""Train the LifeLM decoder on an in-memory next-token fixture."""
import torch
from torch.nn import functional as F

from lifelm_v02_week_3.transformer import LifeLMGPT

def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = LifeLMGPT({"vocab_size": 8, "d_model": 32, "num_heads": 4,
                      "transformer_blocks": 2, "context_length": 16})
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    sequence = torch.arange(17).remainder(8).unsqueeze(0)
    inputs = sequence[:, :-1]
    targets = sequence[:, 1:]
    for step in range(30):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if step == 0:
            initial = loss.item()
        loss.backward()
        optimizer.step()
    if not loss.item() < initial:
        raise RuntimeError("Synthetic loss failed to decrease")
    print(f"Train loss: {initial:.4f} → {loss.item():.4f}")

if __name__ == "__main__":
    main()
