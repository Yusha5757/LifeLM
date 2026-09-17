from src.ngram import unigram_probs, bigram_probs


def test_unigram_probabilities_sum_to_one():
    assert abs(sum(unigram_probs.values()) - 1.0) < 1e-9


def test_bigram_probability_rows_sum_to_one():
    for probabilities in bigram_probs.values():
        assert abs(sum(probabilities.values()) - 1.0) < 1e-9