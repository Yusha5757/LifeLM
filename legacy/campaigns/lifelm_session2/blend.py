"""Derive a small retention adjustment between two authenticated native states."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from lifelm_posttrain_v1 import checkpoint
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256

ALPHA=.75


def tensor_digest(state):
    digest=sha256()
    for name,tensor in sorted(state.items()):
        digest.update((json.dumps([name,list(tensor.shape),str(tensor.dtype)],separators=(",",":"))+"\n").encode())
        digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def make_state(base_path,parent_path,parent_sha):
    base=checkpoint.starting_weights(Path(base_path),CHECKPOINT_SHA256,False)
    parent=checkpoint.starting_weights(Path(parent_path),parent_sha,True)
    if base.keys()!=parent.keys():
        raise ValueError("Integrity failure: blend model keys disagree")
    # Float64 avoids rounding differences in fused FP32 interpolation across CPU builds.
    return {name:(base[name].double()*(1-ALPHA)+parent[name].double()*ALPHA).float() for name in base}
