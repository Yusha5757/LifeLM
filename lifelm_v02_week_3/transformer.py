from torch import nn
import torch


def build_rope_tables(context_length, head_dim):

    positions = torch.arange(
        context_length,
        dtype=torch.float32
    )

    frequencies = 1.0 / (
        10000 ** (
            torch.arange(
                0,
                head_dim,
                2,
                dtype=torch.float32
            ) / head_dim
        )
    )

    angles = torch.outer(positions, frequencies)

    cos_table = torch.cos(angles)

    sin_table = torch.sin(angles)

    return cos_table, sin_table

def apply_precomputed_rope(
    x,
    rope_tables,
    position_offset=0
):

    T = x.shape[-2]

    cos_table, sin_table = rope_tables

    end_position = position_offset + T

    if position_offset < 0 or end_position > cos_table.shape[0]:
        raise ValueError("RoPE position exceeds table capacity")

    cos = cos_table[position_offset:end_position]

    sin = sin_table[position_offset:end_position]

    x_even = x[..., 0::2]

    x_odd = x[..., 1::2]

    rotated_even = x_even * cos - x_odd * sin

    rotated_odd = x_even * sin + x_odd * cos

    return torch.stack(
        (rotated_even, rotated_odd),
        dim=-1
    ).flatten(-2)

def apply_rope(x, rope_tables=None):

    if rope_tables is not None:

        return apply_precomputed_rope(x, rope_tables)

    B, H, T, Dh = x.shape

    assert Dh % 2 == 0

    positions = torch.arange(T, device=x.device)
    dimensions = torch.arange(0, Dh, 2, device=x.device)

    frequencies = 1.0 / (10000.0 ** (dimensions.float() / Dh))
    angles = positions[:, None] * frequencies[None, :]

    cos = torch.cos(angles)[None, None, :, :].to(x.dtype)
    sin = torch.sin(angles)[None, None, :, :].to(x.dtype)

    even = x[..., 0::2]
    odd = x[..., 1::2]

    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos

    rotated = torch.stack((rotated_even, rotated_odd), dim=-1)

    return rotated.flatten(-2)

class MultiHeadCausalAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
            self,
            x,
            rope_tables=None,
            past_kv=None,
            use_cache=False,
            cache_buffers=None,
            cache_length=0,
            head_mask=None,
            attention_rows=None,
        ):
        B, T, D = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if use_cache:

            if rope_tables is None:
                raise ValueError("KV caching requires RoPE tables")

            position_offset = cache_length

            if past_kv is not None:

                if q.shape[2] != 1:
                    raise ValueError(
                        "Cached decoding requires one new token"
                    )

                past_k, past_v = past_kv

                position_offset = past_k.shape[2]

            q = apply_precomputed_rope(
                q,
                rope_tables,
                position_offset=position_offset
            )

            k = apply_precomputed_rope(
                k,
                rope_tables,
                position_offset=position_offset
            )

            if cache_buffers is not None:

                k_buffer, v_buffer = cache_buffers

                end_position = position_offset + q.shape[2]

                k_buffer[
                    :, :, position_offset:end_position, :
                ] = k

                v_buffer[
                    :, :, position_offset:end_position, :
                ] = v

                k = k_buffer[:, :, :end_position, :]

                v = v_buffer[:, :, :end_position, :]

            elif past_kv is not None:

                k = torch.cat(
                    (past_k, k),
                    dim=2
                )

                v = torch.cat(
                    (past_v, v),
                    dim=2
                )

        else:

            q = apply_rope(
                q,
                rope_tables=rope_tables
            )

            k = apply_rope(
                k,
                rope_tables=rope_tables
            )
        contextual = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=(past_kv is None and cache_length == 0),
            dropout_p=0.0
        )
        if attention_rows is not None:
            # Inspect selected query rows using the same actual RoPE Q/K as SDPA.
            heads, positions, output_rows = attention_rows
            for head in heads:
                for position in positions:
                    query = q[:, head, position:position + 1, :]
                    keys = k[:, head, :position + 1, :]
                    raw = (query.float() @ keys.float().transpose(-2, -1)) / self.head_dim ** 0.5
                    output_rows[(head, position)] = torch.nn.functional.pad(
                        raw.softmax(-1).squeeze(1), (0, T - position - 1))
        if head_mask is not None:
            contextual = contextual * head_mask.reshape(1, self.num_heads, 1, 1)
        context_vectors = contextual.transpose(1, 2).reshape(B, T, D)
        output = self.out_proj(context_vectors)
        if use_cache:
           return output, (k, v)

        return output


class SwiGLU(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        hidden_dim = (8 * d_model) // 3

        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        gate = torch.nn.functional.silu(self.gate_proj(x))
        content = self.up_proj(x)

        gated_features = gate * content
        output = self.down_proj(gated_features)

        return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        self.norm1 = nn.RMSNorm(d_model)
        self.attention = MultiHeadCausalAttention(d_model, num_heads)
        self.norm2 = nn.RMSNorm(d_model)

        self.ffn = SwiGLU(d_model)

    def forward(
        self,
        x,
        rope_tables=None,
        past_kv=None,
        use_cache=False,
        cache_buffers=None,
        cache_length=0,
        head_mask=None,
        attention_rows=None,
    ):

        normalized_x = self.norm1(x)

        if use_cache:

            attention_output, present_kv = self.attention(
                normalized_x,
                rope_tables=rope_tables,
                past_kv=past_kv,
                use_cache=True,
                cache_buffers=cache_buffers,
                cache_length=cache_length
            )

        else:

            attention_output = self.attention(
                normalized_x,
                rope_tables=rope_tables,
                head_mask=head_mask,
                attention_rows=attention_rows,
            )

        residual_output = x + attention_output

        normalized_residual = self.norm2(residual_output)

        ffn_output = self.ffn(normalized_residual)

        output = residual_output + ffn_output

        if use_cache:
            return output, present_kv

        return output


class PreallocatedKVCache:

    def __init__(self, model, batch_size=1, capacity=None):

        if not torch.is_inference_mode_enabled():
            raise ValueError(
                "Preallocated cache requires inference mode"
            )

        if model.training:
            raise ValueError(
                "Preallocated cache requires evaluation mode"
            )

        if capacity is None:
            capacity = model.config["context_length"]

        if type(capacity) is not int or not (
            1 <= capacity <= model.config["context_length"]
        ):
            raise ValueError("Invalid cache capacity")

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid cache batch size")

        self.model = model

        self.capacity = capacity

        self.length = 0

        self.valid = True

        self.layers = []

        H = model.config["num_heads"]

        head_dim = model.config["d_model"] // H

        shape = (
            batch_size,
            H,
            capacity,
            head_dim
        )

        for block in model.blocks:

            k_buffer = model.rope_cos.new_empty(shape)

            v_buffer = model.rope_cos.new_empty(shape)

            self.layers.append(
                (k_buffer, v_buffer)
            )


class LifeLMGPT(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config["vocab_size"],
            config["d_model"]
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                config['d_model'],
                config['num_heads']
            )
            for _ in range(config['transformer_blocks'])
        ])

        head_dim = config["d_model"] // config["num_heads"]

        cos_table, sin_table = build_rope_tables(
            config["context_length"],
            head_dim
        )

        self.register_buffer(
            "rope_cos",
            cos_table,
            persistent=False
        )

        self.register_buffer(
            "rope_sin",
            sin_table,
            persistent=False
        )

        self.final_norm = nn.RMSNorm(config['d_model'])

        self.lm_head = nn.Linear(
            config['d_model'],
            config['vocab_size'])

    def validate_kv_cache(self, kv_cache, input_ids):

        if kv_cache is None:
            return 0

        if not isinstance(kv_cache, (list, tuple)):
            raise ValueError("KV cache must be a list or tuple")

        if len(kv_cache) != len(self.blocks):
            raise ValueError("Incorrect number of KV cache layers")

        B = input_ids.shape[0]

        H = self.config["num_heads"]

        head_dim = self.config["d_model"] // H

        past_length = None

        for layer_cache in kv_cache:

            if not isinstance(layer_cache, (list, tuple)):
                raise ValueError("Invalid layer cache")

            if len(layer_cache) != 2:
                raise ValueError("Layer cache must contain K and V")

            k, v = layer_cache

            if not isinstance(k, torch.Tensor):
                raise ValueError("Cached K must be a tensor")

            if not isinstance(v, torch.Tensor):
                raise ValueError("Cached V must be a tensor")

            if k.ndim != 4 or v.ndim != 4:
                raise ValueError("KV cache must be four-dimensional")

            if k.shape != v.shape:
                raise ValueError("Cached K and V shapes must match")

            if (
                k.shape[0] != B
                or k.shape[1] != H
                or k.shape[3] != head_dim
            ):
                raise ValueError("Incorrect KV cache dimensions")

            if k.device != input_ids.device or v.device != input_ids.device:
                raise ValueError("KV cache device mismatch")

            if k.dtype != self.rope_cos.dtype or v.dtype != self.rope_cos.dtype:
                raise ValueError("KV cache dtype mismatch")

            if k.shape[2] == 0:
                raise ValueError("KV cache cannot contain zero positions")

            if past_length is None:

                past_length = k.shape[2]

            elif k.shape[2] != past_length:

                raise ValueError(
                    "KV cache layers have different sequence lengths"
                )

        return past_length

    def validate_preallocated_cache(self, kv_cache, input_ids):

        if not torch.is_inference_mode_enabled():
            raise ValueError(
                "Preallocated cache requires inference mode"
            )

        if not kv_cache.valid:
            raise ValueError(
                "Preallocated cache is no longer valid"
            )

        if kv_cache.model is not self:
            raise ValueError(
                "Preallocated cache belongs to another model"
            )

        capacity = self.validate_kv_cache(
            kv_cache.layers,
            input_ids
        )

        if capacity != kv_cache.capacity:
            raise ValueError(
                "Preallocated cache capacity mismatch"
            )

        if type(kv_cache.length) is not int or not (
            0 <= kv_cache.length <= capacity
        ):
            raise ValueError(
                "Invalid preallocated cache length"
            )

        return kv_cache.length

    def forward(
        self,
        input_ids,
        last_token_only=False,
        use_precomputed_rope=False,
        use_cache=False,
        kv_cache=None
    ):

        B, T = input_ids.shape

        if T == 0:
            raise ValueError("Input must contain at least one token")

        if type(use_cache) is not bool:
            raise ValueError("use_cache must be a boolean")

        if kv_cache is not None and not use_cache:
            raise ValueError(
                "Providing a KV cache requires use_cache=True"
            )

        preallocated = isinstance(
            kv_cache,
            PreallocatedKVCache
        )

        past_length = 0

        capacity = self.config["context_length"]

        if use_cache:

            if self.training:
                raise ValueError(
                    "KV caching requires evaluation mode"
                )

            if preallocated:

                past_length = self.validate_preallocated_cache(
                    kv_cache,
                    input_ids
                )

                capacity = kv_cache.capacity

            else:

                past_length = self.validate_kv_cache(
                    kv_cache,
                    input_ids
                )

            if past_length > 0 and T != 1:
                raise ValueError(
                    "Cached decoding requires one new token"
                )

        if past_length + T > self.config["context_length"]:
            raise ValueError(
                "Input exceeds Maximum Context Length"
            )

        if past_length + T > capacity:
            raise ValueError(
                "Input exceeds KV cache capacity"
            )

        if preallocated:
            kv_cache.valid = False

        x = self.token_embedding(input_ids)

        rope_tables = None

        if use_precomputed_rope or use_cache:

            rope_tables = (
                self.rope_cos,
                self.rope_sin
            )

        if use_cache:

            updated_cache = []

            for layer_index, block in enumerate(self.blocks):

                past_kv = None

                cache_buffers = None

                if preallocated:

                    cache_buffers = kv_cache.layers[layer_index]

                elif kv_cache is not None:

                    past_kv = kv_cache[layer_index]

                x, present_kv = block(
                    x,
                    rope_tables=rope_tables,
                    past_kv=past_kv,
                    use_cache=True,
                    cache_buffers=cache_buffers,
                    cache_length=past_length if preallocated else 0
                )

                if not preallocated:

                    updated_cache.append(present_kv)

        else:

            for block in self.blocks:

                x = block(
                    x,
                    rope_tables=rope_tables
                )

        if last_token_only:

            x = x[:, -1:, :]

        final_norm = self.final_norm(x)

        logits = self.lm_head(final_norm)

        if preallocated:

            kv_cache.length = past_length + T

            kv_cache.valid = True

            return logits, kv_cache

        if use_cache:

            return logits, updated_cache

        return logits



if __name__ == "__main__":
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    embedding = nn.Embedding(10, 4)
    attention = MultiHeadCausalAttention(4, 2)
    norm = nn.LayerNorm(4)

    x = embedding(ids)
    normalized_x = norm(x)

    output = attention(normalized_x)
    residual_output = x + output 
    print("Original:", x[0, 0])
    print("Attention output:", output[0, 0])
    print("After residual:", residual_output[0, 0])
    print("Residual shape:", residual_output.shape)
    print("Original token features:", x[0, 0])
    print("Normalized token features:", normalized_x[0, 0])
    print("Gamma:", norm.weight)
    print("Beta:", norm.bias)
    print("Attention output shape:", output.shape)

    block = TransformerBlock(4, 2)
    block_output = block(x)
    print("Transformer block output shape:", block_output.shape)

    config = {
    "vocab_size": 1024,
    "d_model": 4,
    "num_heads": 2,
    "transformer_blocks": 2,
    "context_length": 64
    }

    model = LifeLMGPT(config)

    logits = model(ids)

    print("GPT input shape:", ids.shape)
    print("GPT logits shape:", logits.shape)
    print("First token's first 5 logits:", logits[0, 0, :5])