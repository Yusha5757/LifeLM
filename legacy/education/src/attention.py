import numpy as np

from src.tokenizer import encode, decode, vocab_size

import matplotlib.pyplot as plt
from pathlib import Path

sequence = "attention"

token_ids = encode(sequence)

embedding_dim = 4

rng = np.random.default_rng(42)

embedding_table = rng.normal(
    size=(vocab_size, embedding_dim)
)

embeddings = embedding_table[token_ids]

sequence_length = len(token_ids)

position_ids = np.arange(sequence_length)

position_values = position_ids / max(sequence_length - 1, 1)

position_vectors = np.zeros(
    (sequence_length, embedding_dim)
)

position_vectors[:, 0] = position_values

X = embeddings + position_vectors

W_Q = rng.normal(
    size=(embedding_dim, embedding_dim)
)

W_K = rng.normal(
    size=(embedding_dim, embedding_dim)
)

W_V = rng.normal(
    size=(embedding_dim, embedding_dim)
)

Q = X @ W_Q
K = X @ W_K
V = X @ W_V



print("Sequence:", sequence)
print("Token IDs:", token_ids)
print("Decoded:", decode(token_ids))
print("Sequence length:", len(sequence))
print("Vocabulary size:", vocab_size)

print("Embedding table shape:", embedding_table.shape)
print("Sequence embeddings shape:", embeddings.shape)
print("Sequence embeddings:")
print(embeddings)

print("Position IDs:", position_ids)
print("Position vectors:")
print(position_vectors)

print("X shape:", X.shape)
print("X:")
print(X)

print("W_Q shape:", W_Q.shape)
print("W_K shape:", W_K.shape)
print("W_V shape:", W_V.shape)

print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)

print("Q:")
print(Q)

print("K:")
print(K)

print("V:")
print(V)

raw_scores = Q @ K.T
print("Raw attention scores shape:", raw_scores.shape)
print("Raw attention scores:")
print(raw_scores)


d_k = K.shape[1]

scaled_scores = raw_scores / np.sqrt(d_k)

print("d_k:", d_k)
print("Scale factor:", np.sqrt(d_k))
print("Scaled attention scores shape:", scaled_scores.shape)
print("Scaled attention scores:")
print(scaled_scores)

causal_mask = np.triu(
    np.ones_like(scaled_scores, dtype=bool),
    k=1
)

masked_scores = scaled_scores.copy()
masked_scores[causal_mask] = -np.inf

print("Causal mask:")
print(causal_mask)

print("Masked attention scores shape:", masked_scores.shape)
print("Masked attention scores:")
print(masked_scores)

shifted_scores = masked_scores - np.max(
    masked_scores,
    axis=1,
    keepdims=True
)

exp_scores = np.exp(shifted_scores)

attention_weights = exp_scores / np.sum(
    exp_scores,
    axis=1,
    keepdims=True
)

print("Attention weights shape:", attention_weights.shape)
print("Attention weights:")
print(attention_weights)

print("Attention row sums:")
print(attention_weights.sum(axis=1))

attention_weights = exp_scores / np.sum(
    exp_scores,
    axis=1,
    keepdims=True
)
context = attention_weights @ V
print("Context shape:", context.shape)
print("Context:")
print(context)

figure_dir = Path("outputs/figures/attention")
figure_dir.mkdir(parents=True, exist_ok=True)

labels = list(sequence)

plt.figure(figsize=(8, 6))

plt.imshow(attention_weights)

plt.xticks(range(sequence_length), labels)
plt.yticks(range(sequence_length), labels)

plt.xlabel("Key positions")
plt.ylabel("Query positions")
plt.title("LifeLM Causal Self-Attention Weights")

plt.colorbar(label="Attention weight")

plt.tight_layout()
plt.savefig(
    figure_dir / "attention_heatmap.png",
    dpi=150
)

plt.close()