from pathlib import Path
from typing import Optional

from lifelm_v02_week_3.inference.load_model import (
    load_model,
    get_model_metadata,
    list_available_models,
    MODEL_REGISTRY,
    DEFAULT_MODEL,
    resolve_tokenizer_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]



def load_deployment(model_name=DEFAULT_MODEL, device="cpu"):
    model, tokenizer, config, eos_token_id, metadata = load_model(
        model_id=model_name,
        device=device,
        project_root=PROJECT_ROOT,
    )
    return model, tokenizer, config, eos_token_id, metadata


def verify_tokenizer():
    resolve_tokenizer_path(PROJECT_ROOT)
    return True


if __name__ == "__main__":
    print("Available models:")
    for m in list_available_models():
        print(f"  {m['model_id']}: {m['name']}")
        print(f"    {m['description']}")
        print(f"    Checkpoint: {m['checkpoint_path']}")
        print(f"    Checkpoint SHA256: {m['checkpoint_sha256']}")
        print(f"    Weights SHA256: {m['weights_sha256']}")

    print("\nVerifying tokenizer...")
    verify_tokenizer()
    print("Tokenizer verified.")

    print("\nLoading default model...")
    model, tokenizer, config, eos_token_id, metadata = load_deployment()
    print(f"Loaded: {metadata.name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
    print(f"Context length: {config['context_length']}")
    print(f"EOS token ID: {eos_token_id}")
    print(f"Training mode: {model.training}")
    print("Default model loaded successfully.")
