from lifelm_v02.char_tokenizer import (
    build_char_vocab,
    encode,
    decode
)
import torch

from lifelm_v02.model import CharMLP

from lifelm_v02.data import window_context_targets

def test_tokenizer_round_trip():
    train_text = "machine"

    stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

    ids = encode(
        "machine",
        stoi,
        unk_id
    )

    restored = decode(
        ids,
        itos,
        unk_id
    )

    assert restored == "machine"

def test_checkpoint_reload_and_output_shape():
    model = CharMLP(
        vocab_size=155,
        context_length=8,
        embedding_dim=32,
        hidden_dim=128
    )

    state_dict = torch.load(
        "artifacts_v02/week1/best_char_model.pt",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    x = torch.zeros(
        (4, 8),
        dtype=torch.long
    )

    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (4, 155)
    assert torch.isfinite(logits).all()

def test_backward_and_optimizer_update():
    torch.manual_seed(42)

    model = CharMLP(
        vocab_size=155,
        context_length=8,
        embedding_dim=32,
        hidden_dim=128
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01
    )

    loss_fn = torch.nn.CrossEntropyLoss()

    x = torch.zeros(
        (4, 8),
        dtype=torch.long
    )

    y = torch.tensor(
        [1, 2, 3, 4],
        dtype=torch.long
    )

    before = model.output_layer.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)

    logits = model(x)
    loss = loss_fn(logits, y)

    loss.backward()

    assert model.output_layer.weight.grad is not None

    optimizer.step()

    after = model.output_layer.weight.detach().clone()

    assert not torch.equal(before, after)

def test_context_target_alignment():
    ids = [10, 11, 12, 13, 14]

    x, y = window_context_targets(
        ids,
        context_length=3
    )

    assert x.tolist() == [
        [10, 11, 12],
        [11, 12, 13]
    ]

    assert y.tolist() == [
        13,
        14
    ]

def test_unknown_character_handling():
    train_text = "abc"

    stoi, itos, unk_id, vocab_size = build_char_vocab(train_text)

    ids = encode(
        "az",
        stoi,
        unk_id
    )

    assert ids[0] == stoi["a"]
    assert ids[1] == unk_id

    restored_unknown = decode(
        [unk_id],
        itos,
        unk_id
    )

    assert restored_unknown == "�"