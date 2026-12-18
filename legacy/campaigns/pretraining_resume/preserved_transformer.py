from torch import nn
import torch

def apply_rope(x):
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

    def forward(self, x):
        B, T, D = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q)
        k = apply_rope(k)
        contextual = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=0.0
        )
        context_vectors = contextual.transpose(1, 2).reshape(B, T, D)
        output = self.out_proj(context_vectors)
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
    def forward(self, x):
        normalized_x = self.norm1(x)
        attention_ouput = self.attention(normalized_x)
        residual_output = x + attention_ouput
        normalized_residual = self.norm2(residual_output)
        ffn_output = self.ffn(normalized_residual)
        output = residual_output + ffn_output
        return output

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

        self.final_norm = nn.RMSNorm(config['d_model'])

        self.lm_head = nn.Linear(
            config['d_model'],
            config['vocab_size'])

        
    def forward(self, input_ids):
        B, T = input_ids.shape
        if T > self.config['context_length']:
            raise ValueError("Input exceeds Maximum Context Length")
        
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        final_norm = self.final_norm(x)
        logits = self.lm_head(final_norm)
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