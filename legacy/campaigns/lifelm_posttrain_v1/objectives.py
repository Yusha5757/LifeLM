"""Training-time projection, low-rank reparameterization, and normalized losses."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from lifelm_v02_week_3.transformer import LifeLMGPT


class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.down = nn.Parameter(linear.weight.new_empty(rank, linear.in_features))
        self.up = nn.Parameter(linear.weight.new_zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, inputs):
        return self.base(inputs) + self.scale * F.linear(F.linear(inputs, self.down), self.up)

    def merged_weight(self):
        return self.base.weight + self.scale * (self.up @ self.down)


def configure_updates(model, mode, rank, alpha):
    if mode == "full":
        return
    if mode != "lora" or rank < 1 or alpha <= 0:
        raise ValueError("Invalid update parameterization")
    model.requires_grad_(False)
    for block in model.blocks:
        for parent in (block.attention, block.ffn):
            for name, linear in list(parent.named_children()):
                if isinstance(linear, nn.Linear):
                    setattr(parent, name, LoRALinear(linear, rank, alpha))


class TrainingModel(LifeLMGPT):
    """Keep native forward for inference. Project only supervised positions in training."""

    def supervised_logits(self, inputs, mask):
        hidden = self.token_embedding(inputs)
        tables = self.rope_cos, self.rope_sin
        for block in self.blocks:
            hidden = block(hidden, rope_tables=tables)
        active = hidden.reshape(-1, hidden.size(-1)).index_select(0, mask)
        return self.lm_head(self.final_norm(active))


@torch.no_grad()
def native_state(model):
    state = model.state_dict()
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            for suffix in ("down", "up", "base.weight"):
                del state[f"{name}.{suffix}"]
            state[f"{name}.weight"] = module.merged_weight()
    return {name: tensor.detach().cpu() for name, tensor in state.items()}


def instruction_loss(logits, targets, weights):
    losses = F.cross_entropy(logits.float(), targets, reduction="none")
    eos = targets == 0
    return (losses * weights).sum(), losses.detach()[~eos].sum(), losses.detach()[eos].sum()


def replay_loss(logits, targets, teacher_logits=None):
    ce = F.cross_entropy(logits.float(), targets, reduction="sum")
    if teacher_logits is None:
        return ce, None
    base_log_p = F.log_softmax(teacher_logits.float(), dim=-1)
    current_log_p = F.log_softmax(logits.float(), dim=-1)
    kl = F.kl_div(current_log_p, base_log_p, reduction="sum", log_target=True)
    return ce, kl
