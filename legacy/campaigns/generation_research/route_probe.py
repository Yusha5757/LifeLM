"""Measure actual and relative first-answer attention and native decode parity."""

import argparse
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import apply_precomputed_rope
from research.lifelm_generation_final.binding_pilot import BLOCK, PARENTS, prepare, start_model
from research.lifelm_generation_phase_a.pilot import TOKENIZER, generate, load, save_json


@torch.inference_mode()
def inspect(model, tokenizer, rows):
    layer = model.blocks[BLOCK].attention
    table = model.rope_cos, model.rope_sin
    captures = {}
    handles = [module.register_forward_hook(lambda _m, _a, val, key=key: captures.update({key: val}))
               for key, module in (("q", layer.q_proj), ("k", layer.k_proj))]
    records = []
    for start in range(0, len(rows), 12):
        chunk = [row for row in rows[start:start + 12] if row["spans"]]
        width = max(len(row["prompt"]) for row in chunk)
        inputs = torch.zeros((len(chunk), width), dtype=torch.long)
        positions = [len(row["prompt"]) - 1 for row in chunk]
        for index, (row, position) in enumerate(zip(chunk, positions, strict=True)):
            inputs[index, :position + 1] = torch.tensor(row["prompt"])
        indices = torch.tensor([i * width + pos for i, pos in enumerate(positions)])
        projected = model.supervised_logits(inputs, indices)
        shape = (len(chunk), width, layer.num_heads, layer.head_dim)
        q, k = (apply_precomputed_rope(captures[field].view(shape).transpose(1, 2), table)
                for field in ("q", "k"))
        for i, (pos, row) in enumerate(zip(positions, chunk, strict=True)):
            scores = (q[i, :, pos:pos + 1] * k[i, :, :pos + 1]).sum(-1) / math.sqrt(layer.head_dim)
            visible_mass = scores.softmax(-1)
            correct, rival = [visible_mass[:, span].sum(-1) for span in row["spans"]]
            records.append(dict(group=row["group"], query=row["query"], order=row["order"],
                                gold=correct.tolist(), foil=rival.tolist()))
            if i < 2 and start == 0:
                logits, _ = model(inputs[i:i + 1, :pos + 1], last_token_only=True, use_cache=True)
                torch.testing.assert_close(projected[i], logits[0, -1], atol=8e-5, rtol=8e-5)
    for handle in handles:
        handle.remove()
    fixture = rows[:7]
    batch = generate(model, tokenizer, fixture, cap=10, collect_choice=False)
    for row, output in zip(fixture, batch, strict=True):
        generated = []
        ids = torch.tensor([row["prompt"]], dtype=torch.long)
        prefix = None
        for _ in range(10):
            logits, prefix = model(ids, last_token_only=True, use_cache=True, kv_cache=prefix)
            token = int(logits[0, -1].argmax())
            if token == 0:
                break
            generated.append(token)
            ids = torch.tensor([[token]], dtype=torch.long)
        assert generated == output["new_ids"] and (token == 0) == output["eos"]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=PARENTS, default="blend")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.sha256):
        parser.error("Supply both --checkpoint and --sha256")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    model, digest = (load(args.checkpoint, args.sha256) if args.checkpoint else start_model(args.parent))
    rows = prepare(tokenizer, "confirm")
    records = inspect(model, tokenizer, rows)
    reported = {}
    for key in ("gold", "foil"):
        reported[key] = [sum(item[key][head] for item in records) / len(records) for head in range(10)]
    save_json(args.out, dict(checkpoint=digest, head_means=reported, nucleus="native FP32", records=records))
    print(reported, flush=True)


if __name__ == "__main__":
    main()
