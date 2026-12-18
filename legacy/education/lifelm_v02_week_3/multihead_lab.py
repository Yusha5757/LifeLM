import torch
from torch import nn

ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

B, T, D = 2, 3, 4
H = 2
head_dim = D // H

embedding = nn.Embedding(10, D)
x = embedding(ids)

q_proj = nn.Linear(D, D, bias=False)
k_proj = nn.Linear(D, D, bias=False)
v_proj = nn.Linear(D, D, bias=False)

q = q_proj(x)
k = k_proj(x)
v = v_proj(x)

q_heads = q.reshape(B, T, H, head_dim).transpose(1, 2)
k_heads = k.reshape(B, T, H, head_dim).transpose(1, 2)
v_heads = v.reshape(B, T, H, head_dim).transpose(1, 2)

scores = q_heads @ k_heads.transpose(-2, -1)

print("Input IDs:", ids.shape)
print("Embeddings:", x.shape)

print(q.shape)
print(k.shape)
print(v.shape)
print("Q heads:", q_heads.shape)
print("K heads:", k_heads.shape)
print("V heads:", v_heads.shape)

print("Attention scores:", scores.shape)

print("Head 0 Query at position 1:", q_heads[0, 0, 1])
print("Head 0 Keys:", k_heads[0, 0])
print("Head 0 scores at position 1:", scores[0, 0, 1])


scaled_scores = scores / (head_dim ** 0.5)

print("Raw scores:", scores[0, 0, 1])
print("Scaled scores:", scaled_scores[0, 0, 1])


mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

masked_scores = scaled_scores.masked_fill(mask, float("-inf"))

print("Causal mask:", mask)
print("Before masking:", scaled_scores[0, 0, 1])
print("After masking:", masked_scores[0, 0, 1])


attention_weights = torch.softmax(masked_scores, dim=-1)

print("Attention weights:", attention_weights[0, 0, 1])
print("Weight sum:", attention_weights[0, 0, 1].sum())
print("All weights shape:", attention_weights.shape)


context = attention_weights @ v_heads

print("Context shape:", context.shape)
print("Head 0 context at position 1:", context[0, 0, 1])
print("Head 1 context at position 1:", context[0, 1, 1])


combined = context.transpose(1, 2).contiguous().reshape(B, T, D)

out_proj = nn.Linear(D, D, bias=False)
output = out_proj(combined)

print("Combined shape:", combined.shape)
print("Combined features:", combined[0, 1])
print("Output shape:", output.shape)
print("Projected features:", output[0, 1])


lm_head = nn.Linear(D, 10)

logits = lm_head(output)

targets = torch.tensor([[2, 3, 4], [5, 6, 7]])

loss = nn.functional.cross_entropy(
    logits.reshape(-1, 10),
    targets.reshape(-1)
)

params = [
    *embedding.parameters(),
    *q_proj.parameters(),
    *k_proj.parameters(),
    *v_proj.parameters(),
    *out_proj.parameters(),
    *lm_head.parameters()
]

optimizer = torch.optim.AdamW(params, lr=1e-3)

before = q_proj.weight.detach().clone()

optimizer.zero_grad(set_to_none=True)
loss.backward()

print("Logits shape:", logits.shape)
print("Loss:", loss.item())
print("Q gradient:", q_proj.weight.grad.norm().item())
print("K gradient:", k_proj.weight.grad.norm().item())
print("V gradient:", v_proj.weight.grad.norm().item())
print("Output gradient:", out_proj.weight.grad.norm().item())

optimizer.step()

print("Q weights changed:", not torch.equal(before, q_proj.weight.detach()))


def forward_logits(test_ids):
    z = embedding(test_ids)

    qh = q_proj(z).reshape(B, T, H, head_dim).transpose(1, 2)
    kh = k_proj(z).reshape(B, T, H, head_dim).transpose(1, 2)
    vh = v_proj(z).reshape(B, T, H, head_dim).transpose(1, 2)

    s = (qh @ kh.transpose(-2, -1)) / (head_dim ** 0.5)
    a = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)

    c = a @ vh
    merged = c.transpose(1, 2).contiguous().reshape(B, T, D)

    return lm_head(out_proj(merged))


changed_ids = ids.clone()
changed_ids[0, 2] = 9

with torch.no_grad():
    original = forward_logits(ids)
    changed = forward_logits(changed_ids)

    print("Earlier logits unchanged:",
          torch.allclose(original[0, :2], changed[0, :2], atol=1e-6))
