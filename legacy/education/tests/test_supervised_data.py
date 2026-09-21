from src.supervised_data import (
    build_supervised_examples,
    build_supervised_array,
)
def test_build_supervised_examples():
    X, y = build_supervised_examples("machine", 3)

    assert X == [
        ["m", "a", "c"],
        ["a", "c", "h"],
        ["c", "h", "i"],
        ["h", "i", "n"],
    ]

    assert y == ["h", "i", "n", "e"]

def test_build_supervised_array():
    X, y = build_supervised_array("machine", 3)

    assert X.tolist() == [
        ["m", "a", "c"],
        ["a", "c", "h"],
        ["c", "h", "i"],
        ["h", "i", "n"],
    ]

    assert y.tolist() == ["h", "i", "n", "e"]