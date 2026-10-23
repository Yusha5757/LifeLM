import torch
import torch.nn as nn

x = torch.tensor([
    [2, 5, 1],
    [5, 1, 0],
], dtype=torch.long)

print(x)

print("shape:", x.shape)
print('Dtype', x.dtype)
print("x[1, 2]:", x[1, 2])

ids = torch.tensor([2, 5, 1], dtype=torch.long)

weights = torch.tensor(
    [0.2, -0.7, 1.4],
    dtype=torch.float32,
    requires_grad=True
)

print("IDs:", ids)
print("IDs dtype:", ids.dtype)

print("Weights:", weights)
print("Weights dtype:", weights.dtype)
print("Weights track gradients:", weights.requires_grad)


embedding_table = torch.tensor([
    [0.20, -0.10,  0.40],
    [0.75,  0.40, -0.30],
    [-0.30, 0.90,  0.10],
    [0.50, -0.20,  0.80],
], dtype=torch.float32)

input_ids = torch.tensor([2, 0, 1], dtype=torch.long)

embedded = embedding_table[input_ids]

print("Embedding table:")
print(embedding_table)

print("Input IDs:", input_ids)

print("Embedded vectors:")
print(embedded)

print("Embedded shape:", embedded.shape)

embedding = nn.Embedding(
    num_embeddings=4,
    embedding_dim=3
)

print('Embedding Weights:')
print(embedding.weight)

print("Embedding weight shape:", embedding.weight.shape)

nn_embedded = embedding(input_ids)

print("nn.Embedding output:")
print(nn_embedded)

print("nn.Embedding output shape:", nn_embedded.shape)


