
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn.functional as F

from lifelm_v02_week_3.batches import TokenBatcher
from lifelm_v02_week_3.transformer import LifeLMGPT

torch.manual_seed(42)

config = {
    "vocab_size": 16384,
    "d_model": 64,
    "num_heads": 4,
    "transformer_blocks": 2,
    "context_length": 16
}

steps = 100
learning_rate = 0.001

batcher = TokenBatcher(context_length=8, batch_size=2, seed=42)
x, y = batcher.next_batch()

model = LifeLMGPT(config)
model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

history = []

for step in range(steps + 1):
    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, config["vocab_size"]),
        y.reshape(-1)
    )

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss at step {step}")

    if step == 0 or step % 10 == 0:
        history.append({
            "step": step,
            "loss": loss.item()
        })

        print(f"Step {step}: loss = {loss.item():.6f}", flush=True)

    if step == steps:
        break

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

initial_loss = history[0]["loss"]
final_loss = history[-1]["loss"]

result = {
    "test": "fixed_batch_overfitting",
    "config": config,
    "steps": steps,
    "learning_rate": learning_rate,
    "input_shape": list(x.shape),
    "target_shape": list(y.shape),
    "subjects": [str(name) for name in batcher.last_categories],
    "initial_loss": initial_loss,
    "final_loss": final_loss,
    "loss_reduced": final_loss < initial_loss,
    "history": history
}

folder = Path("artifacts_v02/phase5_tests")
folder.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output = folder / f"tiny_overfit_{timestamp}.json"

output.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\nINITIAL LOSS:", initial_loss)
print("FINAL LOSS:", final_loss)
print("LOSS REDUCED:", final_loss < initial_loss)
print("RESULT SAVED:", output)
