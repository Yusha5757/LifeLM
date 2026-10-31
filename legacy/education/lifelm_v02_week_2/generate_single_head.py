
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lifelm_v02.single_head_lm import SingularheadBPELM


checkpoint_path = Path("artifacts_v02/week2/best_single_head.pt")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

config = checkpoint["config"]

tokenizer = Tokenizer.from_file(checkpoint["tokenizer_path"])

assert tokenizer.get_vocab_size() == config["vocab_size"]

model = SingularheadBPELM(**config)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded checkpoint from step:", checkpoint["step"])
print("Saved validation loss:", checkpoint["val_loss"])

prompt = "machine learning"
token_ids = tokenizer.encode(prompt).ids

assert len(token_ids) > 0

torch.manual_seed(42)

with torch.no_grad():
    for _ in range(500):
        context = token_ids[-config["context_length"]:]

        x = torch.tensor([context], dtype=torch.long)

        logits = model(x)

        next_token_logits = logits[0, -1, :]

        probabilities = torch.softmax(
            next_token_logits / 0.8,
            dim=-1
        )

        next_id = torch.multinomial(probabilities, 1).item()

        token_ids.append(next_id)

generated_text = tokenizer.decode(
    token_ids,
    skip_special_tokens=False
)

print("\nGENERATED TEXT:\n")
print(generated_text)
