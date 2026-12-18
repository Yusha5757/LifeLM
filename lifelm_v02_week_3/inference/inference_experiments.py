from pathlib import Path
import torch
from lifelm_v02_week_3.transformer import LifeLMGPT
from tokenizers import Tokenizer

checkpoint_path = (
    Path.home()
    / "Downloads/LIFE_LM TRAINING"
    / "KAGGLE_FINAL_Training_for_real_this_Time"
    / "FINAL_KAGGLE_TRAINING_11hr"
    / "best_model.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

print("Checkpoint type:", type(checkpoint).__name__)
print("Top-level keys:", list(checkpoint.keys())[:12])



print("Saved step:", checkpoint["step"])
print("Validation loss:", checkpoint["validation_loss"])
print("Model configuration:", checkpoint["model_config"])

model_weights = checkpoint["model"]

print("Weights container:", type(model_weights).__name__)
print("Number of tensors:", len(model_weights))



model = LifeLMGPT(checkpoint["model_config"])

model.load_state_dict(model_weights, strict=True)

model.eval()

print("Model loaded:", type(model).__name__)
print("Total parameters:", sum(p.numel() for p in model.parameters()))


tokenizer_path = (
    Path(__file__).resolve().parents[1]
    / "data/bpe_16k/tokenizer.json"
)

tokenizer = Tokenizer.from_file(str(tokenizer_path))

prompt = "Machine Learning is"
encoding = tokenizer.encode(prompt)

print("Original prompt:", prompt)
print("Tokens:", encoding.tokens)
print("Token IDs:", encoding.ids)
print("Decoded text:", tokenizer.decode(encoding.ids))


input_ids = torch.tensor([encoding.ids], dtype=torch.long)

print("Input tensor:", input_ids)
print("Input shape:", input_ids.shape)

with torch.inference_mode():
    output = model(input_ids)

print("Output type:", type(output).__name__)

if isinstance(output, torch.Tensor):
    print("Output shape:", output.shape)


last_logits = output[0, -1, :]

next_token_id = torch.argmax(last_logits).item()

new_ids = encoding.ids + [next_token_id]

print("Last logits shape:", last_logits.shape)
print("Predicted token ID:", next_token_id)
print("Predicted token:", repr(tokenizer.id_to_token(next_token_id)))
print("Generated text:", tokenizer.decode(new_ids))


# generated_ids = encoding.ids.copy()

# max_new_tokens = 100

# with torch.inference_mode():
#     for step in range(max_new_tokens):
#         current_input = torch.tensor([generated_ids], dtype=torch.long)

#         logits = model(current_input)

#         next_id = torch.argmax(logits[0, -1, :]).item()

#         generated_ids.append(next_id)

#         print(f"Step {step + 1}: {tokenizer.decode(generated_ids)}")

# print("Final generated text:", tokenizer.decode(generated_ids))




repetition_penalty = 1.2

penalized_logits = last_logits.clone()

seen_ids = set(encoding.ids)

for token_id in seen_ids:
    if penalized_logits[token_id] >= 0:
        penalized_logits[token_id] /= repetition_penalty
    else:
        penalized_logits[token_id] *= repetition_penalty

    print(
        "Token ID:", token_id,
        "Before:", last_logits[token_id].item(),
        "After:", penalized_logits[token_id].item()
    )



temperature = 1

probabilities = torch.softmax(penalized_logits / temperature, dim=0)

top_probs, top_ids = torch.topk(probabilities, k=3)

print(temperature)
print("Top 3 token IDs:", top_ids.tolist())
print("Their probabilities:", top_probs.tolist())


generator = torch.Generator().manual_seed(42)

sampled_id = torch.multinomial(
    probabilities,
    num_samples=1,
    generator=generator
).item()

print("Sampled token ID:", sampled_id)
print("Sampled token:", repr(tokenizer.id_to_token(sampled_id)))
print("Sampled continuation:", tokenizer.decode(encoding.ids + [sampled_id]))




top_k = 50

top_k_probs, top_k_ids = torch.topk(
    probabilities,
    k=top_k
)

top_k_probs = top_k_probs / top_k_probs.sum()

top_k_generator = torch.Generator().manual_seed(42)

top_k_choice = torch.multinomial(
    top_k_probs,
    num_samples=1,
    generator=top_k_generator
).item()

top_k_sampled_id = top_k_ids[top_k_choice].item()

print("Top-k:", top_k)
print("Top-k candidate count:", len(top_k_ids))
print("Top-k probability sum:", top_k_probs.sum().item())
print("Top-k sampled ID:", top_k_sampled_id)
print("Top-k sampled token:", repr(tokenizer.id_to_token(top_k_sampled_id)))




top_p = 0.9

cumulative_probs = torch.cumsum(top_k_probs, dim=0)

keep = (cumulative_probs - top_k_probs) < top_p

top_p_probs = top_k_probs[keep]
top_p_ids = top_k_ids[keep]

top_p_probs = top_p_probs / top_p_probs.sum()

print("Top-p:", top_p)
print("Top-p candidate count:", len(top_p_ids))
print("Top-p probability sum:", top_p_probs.sum().item())


top_p_generator = torch.Generator().manual_seed(42)

top_p_choice = torch.multinomial(
    top_p_probs,
    num_samples=1,
    generator=top_p_generator
).item()

top_p_sampled_id = top_p_ids[top_p_choice].item()

print("Top-p sampled ID:", top_p_sampled_id)
print("Top-p sampled token:", repr(tokenizer.id_to_token(top_p_sampled_id)))

print("Top-p continuation:", tokenizer.decode(encoding.ids + [top_p_sampled_id]))


added_tokens = tokenizer.get_added_tokens_decoder()

for token_id, token in added_tokens.items():
    print("Token ID:", token_id)
    print("Content:", repr(token.content))
    print("Special:", token.special)


eos_token_id = tokenizer.token_to_id("<|endoftext|>")

if eos_token_id is None:
    raise ValueError("EOS token not found")

print("EOS token ID:", eos_token_id)

