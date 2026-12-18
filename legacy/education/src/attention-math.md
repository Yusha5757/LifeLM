# LifeLM Week 3 — Math Connections

## Embeddings

Each character token ID is used to select a vector from the embedding table.

For the `"attention"` example:

- sequence length = 9
- vocabulary size = 157
- embedding dimension = 4
- embedding table shape = `(157, 4)`
- sequence embedding shape = `(9, 4)`

The embeddings in this prototype are randomly initialized and are not trained.

## Positional Information

Token embeddings alone give the same character the same vector each time it appears.

A simple positional vector was added so different positions can have different representations.

The final input matrix is:

`X = token_embeddings + position_vectors`

Shape:

`X = (9, 4)`

## Linear Transformations

Three different matrices transform `X`:

`Q = X @ W_Q`

`K = X @ W_K`

`V = X @ W_V`

Each projection matrix has shape `(4, 4)`.

Therefore:

- `Q = (9, 4)`
- `K = (9, 4)`
- `V = (9, 4)`

Matrix multiplication transforms the existing representation into different numerical representations for query, key, and value roles.

## Dot Products and Attention Scores

Raw attention scores are computed with:

`raw_scores = Q @ K.T`

Each cell represents the dot product between one query position and one key position.

Shape:

`(9, 4) @ (4, 9) -> (9, 9)`

So:

- rows = query positions
- columns = key positions

## Scaling

The raw scores are divided by:

`sqrt(d_k)`

Here:

`d_k = 4`

so the scale factor is:

`sqrt(4) = 2`

Scaling controls the magnitude of dot-product scores before softmax.

## Causal Masking

A causal mask prevents each position from attending to future positions.

A position may attend to:

- itself
- earlier positions

Future scores are replaced with negative infinity before softmax.

This causes their final attention weights to become zero.

## Softmax

Softmax is applied independently to each row.

It converts the masked scores into non-negative attention weights.

Each row sums to approximately:

`1.0`

Therefore each row represents how one query position distributes its attention across allowed key positions.

## Weighted Sums and Context

The final contextual vectors are computed with:

`context = attention_weights @ V`

Shapes:

`(9, 9) @ (9, 4) -> (9, 4)`

Each output row is a weighted combination of the value vectors.

Therefore each position receives a new contextual representation based on the positions it attended to.

## Prototype Limitation

This Week 3 attention implementation is an educational NumPy forward-pass prototype.

The embeddings and Q/K/V projection matrices are randomly initialized.

There is no training or gradient descent, so the attention patterns do not represent learned linguistic relationships.