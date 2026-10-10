import numpy as np

from src import attention


def test_attention_shapes():
    assert attention.Q.shape == (9, 4)
    assert attention.K.shape == (9, 4)
    assert attention.V.shape == (9, 4)
    assert attention.attention_weights.shape == (9, 9)
    assert attention.context.shape == (9, 4)


def test_attention_rows_sum_to_one():
    row_sums = attention.attention_weights.sum(axis=1)

    assert np.allclose(row_sums, 1.0)


def test_no_future_attention():
    future_weights = attention.attention_weights[
        attention.causal_mask
    ]

    assert np.allclose(future_weights, 0.0)


def test_context_shape():
    assert attention.context.shape == (
        attention.sequence_length,
        attention.embedding_dim,
    )


def test_fixed_seed_is_deterministic():
    rng_1 = np.random.default_rng(42)
    rng_2 = np.random.default_rng(42)

    values_1 = rng_1.normal(size=(10, 4))
    values_2 = rng_2.normal(size=(10, 4))

    assert np.allclose(values_1, values_2)