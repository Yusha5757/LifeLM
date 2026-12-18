"""Download or load one published LifeLM Safetensors checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "Yusha7878/LifeLM"
REVISION = "3ce98147ccc097b2271af4d81d6df2b293b70c2c"
CONFIG = {
    "vocab_size": 16_384,
    "d_model": 640,
    "num_heads": 10,
    "transformer_blocks": 16,
    "context_length": 2_048,
}


def checked_path(name, expected, local):
    if local:
        path = local / name
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(REPOSITORY, name, revision=REVISION, token=False))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
        raise ValueError(f"Published identity mismatch for {name}")
    return path


def main():
    manifest = json.loads((ROOT / "release/artifact-hashes.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(manifest["checkpoints"]), default="final")
    parser.add_argument("--local", type=Path, help="Directory with checkpoints/ and tokenizer.json")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()

    records = manifest["files"]
    name = f"checkpoints/{args.model}.safetensors"
    weights = checked_path(name, records[name], args.local)
    path = checked_path("tokenizer.json", records["tokenizer.json"], args.local)
    tokenizer = Tokenizer.from_file(str(path))
    prompt = tokenizer.encode(args.prompt).ids
    if not prompt or args.tokens < 1 or len(prompt) + args.tokens > CONFIG["context_length"]:
        parser.error("Provide a nonempty prompt and keep prompt plus generated tokens within 2048")

    torch.set_num_threads(4)
    model = LifeLMGPT(CONFIG).eval()
    model.load_state_dict(load_file(weights, device="cpu"), strict=True)
    if sum(parameter.numel() for parameter in model.parameters()) != 99_631_744:
        raise ValueError("Unexpected parameter count")
    token_ids = torch.tensor([prompt], dtype=torch.long)
    generated = []
    with torch.inference_mode():
        for _ in range(args.tokens):
            logits = model(token_ids)
            next_id = int(logits[0, -1].argmax())
            if next_id == 0:
                break
            generated.append(next_id)
            token_ids = torch.cat((token_ids, token_ids.new_tensor([[next_id]])), dim=1)
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
