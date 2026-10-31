import torch
from torch import nn

class SingularheadBPELM(nn.Module):
    def __init__(self, vocab_size=1024, embedding_dim=16,
                 context_length=4):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(context_length, embedding_dim)
        self.query_layer = nn.Linear(embedding_dim, embedding_dim)
        self.key_layer = nn.Linear(embedding_dim, embedding_dim)
        self.value_layer = nn.Linear(embedding_dim, embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids):
        B, T = input_ids.shape

        if T > self.context_length:
            raise ValueError('Input exceeds context lenght')

        token_vectors = self.token_embedding(input_ids)

        position_ids = torch.arange(T, device=input_ids.device)

        position_vectors = self.position_embedding(position_ids)

        combined_vectors = token_vectors + position_vectors

        queries = self.query_layer(combined_vectors)
        keys = self.key_layer(combined_vectors)
        values = self.value_layer(combined_vectors)
        raw_scores = queries @ keys.transpose(-2, -1)
        scaled_scores = raw_scores / (queries.shape[-1] ** 0.5)

        future_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=input_ids.device),
            diagonal=1
        )

        masked_scores = scaled_scores.masked_fill(
            future_mask, float('-inf')
        )

        attention_weights = torch.softmax(masked_scores, dim=-1)
        context_vectors = attention_weights @ values

        logits = self.lm_head(context_vectors)
        return logits

if __name__ == '__main__':
    model = SingularheadBPELM()

    sample_ids = torch.tensor([
        [198, 2, 1023, 367],
        [2, 1023, 367, 75]
    ], dtype=torch.long)

    logits = model(sample_ids)

    print("Input shape:", sample_ids.shape)
    print("Logits shape:", logits.shape)

    assert logits.shape == (2, 4, 1024)
    print("Model forward shape test: PASSED")
