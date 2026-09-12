from src.tokenizer import encode, decode


def test_round_trip():
    text = "machine learning"

    encoded = encode(text)
    decoded = decode(encoded)

    assert decoded == text
    print (" testing ")
    print(encoded)