"""Objective, selective projection, RoPE profiles, and aligned training batches."""

from collections import Counter
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from lifelm_posttrain_v1.objectives import TrainingModel


class Student(TrainingModel):
    def __init__(self, config, length, position_profile="pi"):
        super().__init__({**config,"context_length":length})
        self.position_profile = position_profile
        if length > 2048:
            if position_profile not in ("pi","ramp"):
                raise ValueError("Unknown rotary profile")
            dim = config["d_model"] // config["num_heads"]
            inv = 10000.0 ** (-torch.arange(0,dim,2,dtype=torch.float32)/dim)
            factor = 2048 / length
            if position_profile == "ramp":
                # Interpolate low frequency channels more strongly. A distinct experimental profile.
                factor = torch.linspace(1.0, factor, dim//2)
            angle = torch.outer(torch.arange(length,dtype=torch.float32), inv*factor)
            self.rope_cos, self.rope_sin = angle.cos(), angle.sin()

    def supervised_logits(self, inputs, mask):
        if inputs.size(1) > self.config["context_length"]:
            raise ValueError("Length block exceeds configured model profile")
        hidden = self.token_embedding(inputs)
        tables = self.rope_cos, self.rope_sin
        for block in self.blocks:
            if self.training and inputs.size(1)>2048:
                hidden = recompute(block, hidden, rope_tables=tables, use_reentrant=False)
            else:
                hidden = block(hidden, rope_tables=tables)
        vectors = hidden.reshape(-1,hidden.size(-1)).index_select(0,mask)
        return self.lm_head(self.final_norm(vectors))


def pack(examples, device):
    lengths = [len(x.prompt)+len(x.answer) for x in examples]
    width = max(lengths)
    batch = torch.zeros((len(examples),width),dtype=torch.long)
    positions, labels, margins = [], [], []
    first = []
    for i, example in enumerate(examples):
        ids = example.prompt + example.answer
        batch[i,:len(ids)] = torch.tensor(ids)
        start = len(labels)
        ending = (0,)
        targets = example.answer + ending
        labels.extend(targets)
        first.append(start)
        pos = len(example.prompt)-1
        positions.extend(range(i*width+pos,i*width+pos+len(targets)))
        if example.divergence is not None:
            slot,pos_id,neg_id = example.divergence
            margins.append((start+slot,pos_id,neg_id))
    return (batch.to(device), torch.tensor(positions,device=device),torch.tensor(labels,device=device),
            torch.tensor(margins,device=device,dtype=torch.long).reshape(-1,3),
            torch.tensor(first,device=device,dtype=torch.long))


def losses(logits, labels, margins, eos_weight, first=None, first_weight=1.0):
    logits = logits.float()
    ce = F.cross_entropy(logits,labels,reduction="none")
    eos = labels == 0
    supervised = ce[~eos].sum() + eos_weight*ce[eos].sum()
    if first is not None and first_weight != 1:
        supervised = supervised + (first_weight-1)*ce[first].sum()
    ix, pos, neg = margins.unbind(1)
    delta = logits[ix,pos] - logits[ix,neg]
    preference = F.softplus(.5-delta).sum()
    return supervised, preference, ce, delta


def batches(values, micro, max_positions):
    batch = []
    width = 0
    for example in sorted(values,key=lambda x:len(x.prompt)+len(x.answer)):
        size = len(example.prompt)+len(example.answer)
        if batch and (len(batch)>=micro or max(width,size)*(len(batch)+1)>max_positions):
            yield batch
            batch,width = [],0
        batch.append(example)
        width = max(size,width)
    if batch:
        yield batch
