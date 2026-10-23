import torch
import torch.nn as nn

from lifelm_v02.data import read_clean_corpus, split_corpus, sample_batch
from lifelm_v02.char_tokenizer import build_char_vocab, encode
from lifelm_v02.model import CharMLP

corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)

train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

train_ids = encode(train_text, stoi, unk_id)

x, y = sample_batch(
    train_ids,
    context_length=8,
    batch_size=4
)

print("Vocabulary size:", vocab_size)
print("x shape:", x.shape)
print("y shape:", y.shape)
print("x dtype:", x.dtype)
print("y dtype:", y.dtype)

model = CharMLP()

logits = model(x)

print("Logits shape:", logits.shape)
print("Targets shape:", y.shape)

probs = torch.softmax(logits, dim=1)

print("Targets:", y)
print("Probability shape:", probs.shape)

correct_probs = probs[
    torch.arange(y.shape[0]),
    y
]

print("Correct target probabilities:", correct_probs)

individual_losses = -torch.log(correct_probs)

print('Indvidual losses:', individual_losses)
print('Individul losses shape', individual_losses.shape)

manual_loss = individual_losses.mean()

print('Manual Batch Loss:', manual_loss)

loss_fn = nn.CrossEntropyLoss()

pytorch_loss = loss_fn(logits, y)

print('Pytorch CrossEntropyLoss:', pytorch_loss)
print('Manual Loss:', manual_loss)

model.zero_grad(set_to_none=True)

embedding_before = model.embedding.weight.detach().clone()
hidden_before = model.hidden_layer.weight.detach().clone()
output_before = model.output_layer.weight.detach().clone()

pytorch_loss.backward()

print("Real Grad:")

print("Embedding grad shape:", model.embedding.weight.grad.shape)
print("Hidden grad shape:", model.hidden_layer.weight.grad.shape)
print("Output grad shape:", model.output_layer.weight.grad.shape)

print("Embedding grad norm:", model.embedding.weight.grad.norm())
print("Hidden grad norm:", model.hidden_layer.weight.grad.norm())
print("Output grad norm:", model.output_layer.weight.grad.norm())

print("\n--- DID BACKWARD CHANGE WEIGHTS? ---")

print(
    "Embedding changed:",
    not torch.equal(embedding_before, model.embedding.weight)
)

print(
    "Hidden changed:",
    not torch.equal(hidden_before, model.hidden_layer.weight)
)

print(
    "Output changed:",
    not torch.equal(output_before, model.output_layer.weight)
)

used_id = x[0, 0].item()

print("\n--- ONE REAL EMBEDDING ROW ---")
print("Used ID:", used_id)

print(
    "Embedding values:",
    model.embedding.weight[used_id]
)

print(
    "Embedding gradients:",
    model.embedding.weight.grad[used_id]
)

count = (x == used_id).sum().item()

print("Occurrences of this ID in batch:", count)

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

optimizer.step()

print("\n--- AFTER OPTIMIZER STEP ---")

print(
    "Embedding changed:",
    not torch.equal(embedding_before, model.embedding.weight)
)

print(
    "Hidden changed:",
    not torch.equal(hidden_before, model.hidden_layer.weight)
)

print(
    "Output changed:",
    not torch.equal(output_before, model.output_layer.weight)
)

print("Old embedding row:", embedding_before[used_id])
print("New embedding row:", model.embedding.weight[used_id])

new_logits = model(x)
new_loss = loss_fn(new_logits, y)

print('Forward After Update:')
print('loss before update:', pytorch_loss.item())
print('loss after update:', new_loss.item())

print('AutoGrad Graph:')
print('Loss grad_fn:', new_loss.grad_fn)

def print_autograd_graph(node, depth=0, visited=None):
    if visited is None:
        visited = set()

    if node is None or node in visited:
        return

    visited.add(node)

    print("  " * depth + type(node).__name__)

    for next_node, _ in node.next_functions:
        print_autograd_graph(
            next_node,
            depth + 1,
            visited
        )

print_autograd_graph(new_loss.grad_fn)