import torch

from lifelm_v02.data import read_clean_corpus, split_corpus
from lifelm_v02.char_tokenizer import build_char_vocab
from lifelm_v02.model import CharMLP
from lifelm_v02.char_tokenizer import (
    build_char_vocab,
    encode,
    decode
)

BEST_MODEL_PATH = "artifacts_v02/week1/best_char_model.pt"
TEMPERATURE = 0.5

corpus_path = "data/processed/life_os_corpus_clean.txt"

text = read_clean_corpus(corpus_path)
train_text, val_text, old_test_text = split_corpus(text)

stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)


fresh_model = CharMLP(
    vocab_size=vocab_size,
    context_length=8,
    embedding_dim=32,
    hidden_dim=128
)

state_dict = torch.load(
    BEST_MODEL_PATH,
    weights_only=True
)

fresh_model.load_state_dict(state_dict)
fresh_model.eval()

context = "machine "

context_ids = encode(
    context,
    stoi,
    unk_id
)

x = torch.tensor(
    [context_ids],
    dtype=torch.long
)

with torch.no_grad():
    logits = fresh_model(x)
    pred_id = logits.argmax(dim=1).item()

    pred_char = decode(
        [pred_id],
        itos,
        unk_id
    )

    print("Context:", repr(context))
    print("Context IDs:", context_ids)
    print("Logits shape:", logits.shape)
    print("Predicted ID:", pred_id)
    print("Predicted character:", repr(pred_char))

generated = context

for _ in range(500):
    current_context = generated[-8:]

    current_ids = encode(
        current_context,
        stoi,
        unk_id
    )

    x = torch.tensor(
        [current_ids],
        dtype=torch.long
    )

    with torch.no_grad():
        logits = fresh_model(x)

    scaled_logits = logits / TEMPERATURE 
    probs = torch.softmax(scaled_logits, dim=1)

    next_id = torch.multinomial(
        probs,
        num_samples=1
    ).item()

    next_char = decode(
        [next_id],
        itos,
        unk_id
    )

    generated += next_char

print('Generated Text')
print(repr(generated))