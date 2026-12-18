"""Compatible training wrapper around the frozen LifeLMGPT.

The wrapper subclasses the frozen architecture and only changes the *forward
path used for loss computation*: it projects the language-model head at
supervised positions instead of every position.  Native inference (the
``position_mask is None`` path) calls the untouched parent forward, so the
checkpoint, parameter names, shapes and generation semantics are identical.
"""

from __future__ import annotations

import torch
from torch import nn

from .model import LifeLMGPT


class TrainingLifeLM(LifeLMGPT):
    def forward(self, input_ids, position_mask=None, supervised_positions=None, **native_kwargs):
        if supervised_positions is not None:
            if position_mask is not None:
                raise ValueError("provide either position_mask or supervised_positions")
        elif position_mask is None:
            return super().forward(input_ids, **native_kwargs)
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, time]")
        if position_mask is not None and position_mask.shape != (input_ids.shape[0], input_ids.shape[1] - 1):
            raise ValueError("position_mask must be [batch, time-1]")
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x, rope_tables=None)
        x = self.final_norm(x)
        flat = x[:, :-1, :].reshape(-1, x.shape[-1])
        if supervised_positions is None:
            supervised_positions = torch.nonzero(position_mask.reshape(-1), as_tuple=False).squeeze(1)
        selected = flat.index_select(0, supervised_positions)
        return self.lm_head(selected)


def build_model(config: dict, checkpoint_state: dict[str, torch.Tensor] | None = None,
                training: bool = False) -> nn.Module:
    model = TrainingLifeLM(config) if training else LifeLMGPT(config)
    if checkpoint_state is not None:
        model.load_state_dict(checkpoint_state, strict=True)
    return model


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def split_weight_decay(model: nn.Module) -> list[dict]:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    return [
        {"params": decay, "weight_decay": 0.1},
        {"params": no_decay, "weight_decay": 0.0},
    ]
