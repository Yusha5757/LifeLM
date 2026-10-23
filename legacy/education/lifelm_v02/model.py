import torch
import torch.nn as nn

class CharMLP(nn.Module):
    def __init__(
            self,
            vocab_size,
            context_length,
            embedding_dim=4,
            hidden_dim=128
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

        self.hidden_layer = nn.Linear(
            in_features=context_length * embedding_dim,
            out_features=hidden_dim
        )

        self.relu = nn.ReLU()

        self.output_layer = nn.Linear(
            in_features=hidden_dim,
            out_features=vocab_size
        )

    def forward(self, x):
        embedded = self.embedding(x)

        flattened = embedded.flatten(start_dim =1)

        hidden = self.hidden_layer(flattened)

        activated = self.relu(hidden)

        logits = self.output_layer(activated)

        return logits



# if __name__ == "__main__":
#     model = CharMLP()

#     x = torch.tensor([
#         [3, 72, 84, 81, 79, 3, 86, 71]
#     ], dtype=torch.long)

#     logits = model(x)

#     print(model)
#     print("Input shape:", x.shape)
#     print("Logits shape:", logits.shape)


# embedding = nn.Embedding(
#     num_embeddings=155,
#     embedding_dim=4
# )

# x = torch.tensor([
#     [3, 72, 84, 81, 79, 3, 86, 71],
# ], dtype=torch.long)

# embedded_x = embedding(x)
# print("Input IDs:")
# print(x)
# print("Input shape:", x.shape)

# print("Embedded output:")
# print(embedded_x)
# print("Embedded shape:", embedded_x.shape)

# flattened_x = embedded_x.flatten(start_dim=1)

# print("Flattened output:")
# print(flattened_x)

# print("Flattened shape:", flattened_x.shape)

# hidden_layer = nn.Linear(
#     in_features=32,
#     out_features=128
# )

# hidden_output = hidden_layer(flattened_x)

# print("Hidden weight shape:", hidden_layer.weight.shape)
# print("Hidden bias shape:", hidden_layer.bias.shape)
# print("Hidden output shape:", hidden_output.shape)

# relu = nn.ReLU()

# activated = relu(hidden_output)

# print('Before ReLU, first 10:')
# print(hidden_output[0, :10])

# print('After ReLU first 10:')
# print(activated[0, :10])

# output_layer = nn.Linear(
#     in_features=128,
#     out_features=155
# )

# logits = output_layer(activated)

# print("Output weight shape:", output_layer.weight.shape)
# print("Output bias shape:", output_layer.bias.shape)
# print("Logits shape:", logits.shape)

# print("First 10 logits:")
# print(logits[0, :10])

# target = torch.tensor([79], dtype=torch.long)

# loss_fn = nn.CrossEntropyLoss()

# loss = loss_fn(logits, target)

# print('Target:', target)
# print('Target Shape:', target.shape)
# print('Loss:', loss)