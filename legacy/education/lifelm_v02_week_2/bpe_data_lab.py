from pathlib import Path
from tokenizers import Tokenizer
from lifelm_v02.data import read_clean_corpus, split_corpus
import torch

text = read_clean_corpus(Path("data/processed/life_os_corpus_clean.txt"))

train_text, val_text, _ = split_corpus(text)

tokenizer = Tokenizer.from_file("artifacts_v02/week2/bpe_tokenizer.json")

train_ids = tokenizer.encode(train_text).ids
val_ids = tokenizer.encode(val_text).ids

print("Training characters:", len(train_text))
print("Training BPE tokens:", len(train_ids))
print("First 12 token IDs:", train_ids[:12])

context_length = 4

x = train_ids[:context_length]
y = train_ids[1:context_length + 1]

print('input window:', x)
print('target window:', y)

start = 1

x_next = train_ids[start: start+context_length]
y_next = train_ids[start + 1: start+context_length+1]

print('second input window:', x_next)
print('second target window:', y_next)


x_batch = torch.tensor([x, x_next], dtype=torch.long)
y_batch = torch.tensor([y, y_next], dtype=torch.long)

print('input batch:', x_batch)
print('target batch:', y_batch)
print('input shape:', x_batch.shape)
print('target shape:', y_batch.shape)

embedding_dim = 16

token_embedding = torch.nn.Embedding(1024, embedding_dim)
token_vectors = token_embedding(x_batch)

print('embedding table shape:', token_embedding.weight.shape)
print('token vector shape:', token_vectors.shape)
print('first token ID:', x_batch[0, 0].item())
print('first token vector:', token_vectors[0, 0])

position_embedding = torch.nn.Embedding(context_length, embedding_dim)
position_ids = torch.arange(context_length)
position_vectors = position_embedding(position_ids)
combined_vectors = token_vectors + position_vectors

print("Position IDs:", position_ids)
print("Position table shape:", position_embedding.weight.shape)
print("Position vectors shape:", position_vectors.shape)
print("Combined vectors shape:", combined_vectors.shape)

print("Same token vectors:", torch.equal(token_vectors[0, 1], token_vectors[1, 0]))
print("Same combined vectors:", torch.equal(combined_vectors[0, 1], combined_vectors[1, 0]))
print('validation BPE tokens:', len(val_ids))

def make_window(ids, start, length):
    x = ids[start: start+length]
    y = ids[start+1: start+length+1]
    return x, y

def make_batch(ids, batch_size, length):
    starts = torch.randint(0, len(ids)-length, (batch_size,))
    x_rows = []
    y_rows = []

    for start in starts.tolist():
        x, y = make_window(ids, start, length)
        x_rows.append(x)
        y_rows.append(y)

    x_batch = torch.tensor(x_rows, dtype=torch.long)
    y_batch = torch.tensor(y_rows, dtype=torch.long)

    return x_batch, y_batch

batch_x, batch_y = make_batch(train_ids, 3, context_length)
print("Batch inputs:\n", batch_x)
print("Batch targets:\n", batch_y)
print("Input shape:", batch_x.shape)
print("Target shape:", batch_y.shape)

train_x, train_y = make_window(train_ids, 0, context_length)
val_x, val_y = make_window(val_ids, 0, context_length)
print('train input:', train_x)
print('train target:', train_y)
print('validation input:', val_x)
print('validation target', val_y)

random_start = torch.randint(
    0,
    len(train_ids) - context_length,
    (1,)
).item()

random_x, random_y = make_window(
    train_ids, random_start, context_length
)
print("Random start:", random_start)
print("Random input:", random_x)
print("Random target:", random_y)

val_batch_x, val_batch_y = make_batch(val_ids, 3, context_length)
print('validation input shape:', val_batch_x.shape)
print('validation target shape:', val_batch_y.shape)

assert  torch.equal(val_batch_x[:, 1:], val_batch_y[:, :-1])
print('validation target alignment: PASSED')

toy_ids = [10, 20, 30, 40, 50, 60]

edge_x, edge_y = make_window(toy_ids, 2, 3)

assert edge_x == [30, 40, 50]
assert edge_y == [40, 50, 60]

print("Last valid window: PASSED")

vocab_size = tokenizer.get_vocab_size()

lm_head = torch.nn.Linear(embedding_dim, vocab_size)

value_layer = torch.nn.Linear(embedding_dim, embedding_dim)
query_layer = torch.nn.Linear(embedding_dim, embedding_dim)
key_layer = torch.nn.Linear(embedding_dim, embedding_dim)

values = value_layer(combined_vectors)
queries = query_layer(combined_vectors)
keys = key_layer(combined_vectors)
raw_scores = queries @ keys.transpose(-2, -1)
scaled_scores = raw_scores / (embedding_dim ** 0.5)
future_mask = torch.triu(
    torch.ones(context_length, context_length, dtype=torch.bool),
    diagonal=1
)
masked_scores = scaled_scores.masked_fill(future_mask, float('-inf'))
attention_weights = torch.softmax(masked_scores, dim=-1)
context_vectors = attention_weights @ values

logits = lm_head(context_vectors)

print('ouput head weight shape:', lm_head.weight.shape)
print('logits shape:', logits.shape)
print('target shape:', y_batch.shape)

flat_logits = logits.reshape(-1, vocab_size)
flat_targets = y_batch.reshape(-1)

loss = torch.nn.functional.cross_entropy(flat_logits, flat_targets)


loss.backward()

# print("Flat logits shape:", flat_logits.shape)
# print("Flat targets shape:", flat_targets.shape)
# print("First correct target:", flat_targets[0].item())
# print("CrossEntropy loss:", loss.item())

# print("Output head gradient:", lm_head.weight.grad.norm().item())
# print("Token embedding gradient:", token_embedding.weight.grad.norm().item())
# print("Position embedding gradient:", position_embedding.weight.grad.norm().item())

# print("Values shape:", values.shape)
# print("Value weight shape:", value_layer.weight.shape)
# print("Value gradient norm:", value_layer.weight.grad.norm().item())

# print("Queries shape:", queries.shape)
# print("Keys shape:", keys.shape)
# print("Transposed keys shape:", keys.transpose(-2, -1).shape)
# print("Raw scores shape:", raw_scores.shape)

# print("Scaled scores shape:", scaled_scores.shape)
# print("One raw score:", raw_scores[0, 1, 0].item())
# print("Same score scaled:", scaled_scores[0, 1, 0].item())

# print("Future mask:")
# print(future_mask)

# print("Masked scores shape:", masked_scores.shape)
# print("Masked score matrix for example 0:")
# print(masked_scores[0])

# print("Attention weights shape:", attention_weights.shape)
# print("Attention weights for example 0:")
# print(attention_weights[0])

# print("Row sums:", attention_weights[0].sum(dim=-1))

# print("Context shape:", context_vectors.shape)
# print("Logits shape:", logits.shape)

# print("Query gradient norm:", query_layer.weight.grad.norm().item())
# print("Key gradient norm:", key_layer.weight.grad.norm().item())
# print("Value gradient norm:", value_layer.weight.grad.norm().item())

# query_before = query_layer.weight.detach().clone()

# optimizer = torch.optim.SGD(query_layer.parameters(), lr=0.1)

# optimizer.step()

# query_change = (query_layer.weight.detach() - query_before).norm().item()

# print("Query weight change:", query_change)

query_before = query_layer.weight.detach().clone()
key_before = key_layer.weight.detach().clone()
value_before = value_layer.weight.detach().clone()

parameters = (
    list(query_layer.parameters())
    + list(key_layer.parameters())
    + list(value_layer.parameters())
)

optimizer = torch.optim.SGD(parameters, lr=0.1)
optimizer.step()

print("Query change:", (query_layer.weight.detach() - query_before).norm().item())
print("Key change:", (key_layer.weight.detach() - key_before).norm().item())
print("Value change:", (value_layer.weight.detach() - value_before).norm().item())
