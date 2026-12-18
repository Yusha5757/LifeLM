#!/usr/bin/env python3
"""
FCL-01 Comprehensive Evaluation
Evaluates Base, Blend, Arm A, Arm B on:
- Development prompts
- Crossed-query evaluation
"""

import json
import re
from typing import List, Dict

import torch
from pathlib import Path
from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, starting_weights
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256


def load_model(checkpoint_path: Path, device: torch.device) -> LifeLMGPT:
    """Load model from checkpoint."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = state.get("model_config", MODEL_CONFIG)
    model = LifeLMGPT(model_config)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model


def generate(model: LifeLMGPT, tokenizer: Tokenizer, prompt: str, max_new: int = 128, device: torch.device = None) -> str:
    """Generate completion."""
    if device is None:
        device = next(model.parameters()).device
    formatted = f"Question: {prompt}\nAnswer:"
    input_ids = torch.tensor([tokenizer.encode(formatted).ids], device=device)
    
    with torch.inference_mode():
        for _ in range(max_new):
            logits = model(input_ids)
            next_id = torch.argmax(logits[0, -1, :]).item()
            if next_id == 0:
                break
            input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=device)], dim=1)
            if input_ids.shape[1] >= 2048:
                break
    
    gen_ids = input_ids[0].tolist()[len(tokenizer.encode(formatted).ids):]
    return tokenizer.decode(gen_ids)


def evaluate_prompts(model: LifeLMGPT, tokenizer: Tokenizer, prompts: List[str], device: torch.device) -> List[Dict]:
    """Evaluate on a list of prompts."""
    results = []
    for prompt in prompts:
        gen = generate(model, tokenizer, prompt, device=device)
        results.append({"prompt": prompt, "generation": gen})
    return results


def main():
    device = torch.device("cpu")
    out_dir = Path("independent-research/FCL-01")
    
    # Load tokenizer
    tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    
    # Load all checkpoints
    checkpoints = {
        "base": out_dir / "base.pt",
        "blend": out_dir / "blend_75_25.pt",
        "arm_a": out_dir / "checkpoints" / "arm_a_final.pt",
        "arm_b": out_dir / "checkpoints" / "arm_b_final.pt",
    }
    
    models = {}
    for name, path in checkpoints.items():
        print(f"Loading {name}...")
        models[name] = load_model(path, device)
        param_count = sum(p.numel() for p in models[name].parameters())
        print(f"  {name}: {param_count:,} parameters")
    
    # Development prompts
    dev_prompts = [
        "What is gradient descent?",
        "Explain the difference between precision and recall.",
        "How does a causal attention mask work?",
        "What is a validation set?",
        "What are embeddings?",
        "What is overfitting?",
        "How does batch normalization help?",
        "What is the difference between supervised and unsupervised learning?",
        "Standardization centers features and scales by standard deviation. Min-max scales to [0,1]. Which suits data with outliers?",
        "A model has 99% training accuracy and 62% test accuracy. What does this suggest?",
        "In a Transformer, what does the attention mechanism compute?",
        "What is the purpose of a learning rate schedule?",
        "If Sarah uses standardization and Daniel uses min-max, who handles outliers better?",
        "The training set determines standardization parameters. Why not use the test set?",
        "What does a causal mask prevent in autoregressive decoding?",
        "How does dropout prevent overfitting?",
    ]
    
    print("\n=== Development Prompt Evaluation ===")
    all_results = {}
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        results = evaluate_prompts(model, tokenizer, dev_prompts, device)
        all_results[name] = results
        
        # Save
        (out_dir / "evaluations").mkdir(exist_ok=True)
        with open(out_dir / "evaluations" / f"{name}_dev.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        
        # Print first few
        for r in results[:3]:
            print(f"  Q: {r['prompt'][:60]}...")
            print(f"  A: {r['generation'][:100]}...")
    
    # Crossed-query evaluation
    print("\n=== Crossed-Query Evaluation ===")
    crossed_prompts = [
        # Group 1: Standardization vs Min-max (Daria/Edda)
        ("Daria reports that needs to center features by their mean and divide by their standard deviation. Edda reports that needs to map the observed feature range into zero to one.\nWhich preprocessing choice suits Daria, and why?", "Standardization"),
        ("Daria reports that needs to center features by their mean and divide by their standard deviation. Edda reports that needs to map the observed feature range into zero to one.\nWhich preprocessing choice suits Edda, and why?", "Min-max"),
        ("Edda reports that needs to map the observed feature range into zero to one. Daria reports that needs to center features by their mean and divide by their standard deviation.\nWhich preprocessing choice suits Daria, and why?", "Standardization"),
        ("Edda reports that needs to map the observed feature range into zero to one. Daria reports that needs to center features by their mean and divide by their standard deviation.\nWhich preprocessing choice suits Edda, and why?", "Min-max"),
    ]
    
    for name, model in models.items():
        print(f"\nCrossed-Query: {name}")
        correct = 0
        for prompt, expected in crossed_prompts:
            gen = generate(model, tokenizer, prompt, device=device)
            # Simple check: does expected keyword appear?
            if expected.lower() in gen.lower():
                correct += 1
                print(f"  ✓ {expected}")
            else:
                print(f"  ✗ Expected {expected}, got: {gen[:80]}")
        print(f"  {name}: {correct}/4 correct")
    
    print("\n=== Evaluation Complete ===")


if __name__ == "__main__":
    main()