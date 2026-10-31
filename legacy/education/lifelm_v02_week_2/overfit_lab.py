
import torch
from torch.nn import functional as F

from lifelm_v02.single_head_lm import SingularheadBPELM


torch.manual_seed(42)

# Two fixed training examples from our BPE learning lab
x = torch.tensor([
    [198, 2, 1023, 367],
    [2, 1023, 367, 75]
], dtype=torch.long)

y = torch.tensor([
    [2, 1023, 367, 75],
    [1023, 367, 75, 417]
], dtype=torch.long)

model = SingularheadBPELM()
model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.01,
    weight_decay=0.0
)

for step in range(201):
    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, 1024),
        y.reshape(-1)
    )

    if step in (0, 10, 50, 100, 200):
        print(f"Step {step}: loss = {loss.item():.4f}")

    if step == 200:
        break

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
