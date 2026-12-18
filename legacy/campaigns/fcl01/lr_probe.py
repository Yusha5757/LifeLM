#!/usr/bin/env python3
"""
FCL-01 Learning Rate Probes
Tests 2e-5, 1e-4, 2e-4 on foundational CPT data from identical Base.
Each probe: ~32,768 scheduled positions (16 updates at 2048 positions/update).
"""

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, starting_weights
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256


def to_serializable(obj):
    """Recursively convert tensors to native Python types."""
    if isinstance(obj, torch.Tensor):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    else:
        return str(obj)


def load_base_model(device: torch.device, base_path: Path):
    """Load authenticated Base model."""
    base_state = starting_weights(base_path, CHECKPOINT_SHA256, allow_candidate=False)
    model = LifeLMGPT({**MODEL_CONFIG, "context_length": 256})
    model.load_state_dict(base_state, strict=True)
    return model


def build_optimizer(model: LifeLMGPT, lr: float):
    """Build fresh AdamW."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95)
    )


def build_scheduler(optimizer: AdamW, total_steps: int, warmup: int = 4):
    """Cosine schedule with warmup."""
    def lr_lambda(step: int):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.15 + 0.85 * (1 + torch.cos(torch.pi * torch.tensor(min(1.0, progress)))) / 2
    return LambdaLR(optimizer, lr_lambda)


def prepare_cpt_data(tokenizer: Tokenizer, num_examples: int = 200):
    """Prepare instruction-augmented CPT data."""
    examples = []
    
    # Instruction-augmented synthetic data
    templates = [
        "Sarah uses standardization because her features have different scales. Standardization transforms features to have mean zero and std one. Question: Which technique does Sarah use? Answer: Sarah uses standardization.",
        "Daniel uses a validation set to compare model configurations. A validation set measures performance during development. Question: Why does Daniel need a validation set? Answer: To compare model configurations.",
        "The training set determines the mean and scale for standardization. These values are then applied to validation and test sets. Question: Which split determines the standardization parameters? Answer: The training set.",
        "A causal attention mask prevents tokens from attending to future positions. This ensures autoregressive generation only uses past context. Question: What does a causal mask prevent? Answer: It prevents attending to future tokens.",
        "Embeddings map discrete tokens to continuous vectors. Similar tokens have similar embeddings. Question: What do embeddings capture? Answer: Semantic relationships between tokens.",
        "Overfitting occurs when a model memorizes training data instead of learning generalizable patterns. Question: What is overfitting? Answer: Memorizing training data leading to poor test performance.",
    ]
    
    for i in range(num_examples):
        text = templates[i % len(templates)]
        ids = tokenizer.encode(text).ids
        # Use full sequence for CPT
        examples.append({
            "ids": ids,
            "source": f"cpt:synthetic:{i % len(templates)}"
        })
    
    return examples


def run_lr_probe(lr: float, probe_name: str, out_dir: Path, device: torch.device):
    """Run a single LR probe."""
    print(f"\n=== LR Probe: {probe_name} (lr={lr}) ===")
    
    tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    base_path = out_dir / "base.pt"
    
    # Prepare data
    cpt_data = prepare_cpt_data(tokenizer, num_examples=200)
    
    # Model
    model = load_base_model(device, base_path).to(device)
    model.train()
    
    # Optimizer & scheduler
    optimizer = build_optimizer(model, lr)
    total_steps = 16  # 32768 / 2048
    scheduler = build_scheduler(optimizer, total_steps)
    
    # Metrics
    metrics = {
        "lr": lr,
        "probe": probe_name,
        "steps": [],
        "initial_loss": None,
        "final_loss": None,
        "grad_norms": [],
        "param_movement": None,
        "nonfinite_count": 0,
        "skipped_updates": 0,
    }
    
    # Initial loss (eval mode)
    model.eval()
    with torch.inference_mode():
        test_batch = cpt_data[:8]
        input_ids = torch.zeros((len(test_batch), 256), dtype=torch.long, device=device)
        target_ids = torch.zeros((len(test_batch), 256), dtype=torch.long, device=device)
        for i, ex in enumerate(test_batch):
            ids = ex["ids"][:256]
            input_ids[i, :len(ids)] = torch.tensor(ids, device=device)
            target_ids[i, :len(ids)-1] = input_ids[i, 1:len(ids)]
            target_ids[i, len(ids)-1] = 0
        logits = model(input_ids)
        initial_loss = F.cross_entropy(
            logits.reshape(-1, 16384).float(), target_ids.reshape(-1)
        ).item()
    metrics["initial_loss"] = initial_loss
    print(f"  Initial loss: {initial_loss:.4f}")
    
    model.train()
    
    # Training loop
    random.shuffle(cpt_data)
    data_idx = 0
    effective_batch = 8
    microbatch = 2
    grad_accum = 4
    
    initial_params = {k: v.clone().cpu() for k, v in model.state_dict().items()}
    
    for step in range(total_steps):
        # Get batch
        batch = cpt_data[data_idx:data_idx + effective_batch]
        if len(batch) < effective_batch:
            random.shuffle(cpt_data)
            data_idx = 0
            batch = cpt_data[:effective_batch]
        data_idx += effective_batch
        
        optimizer.zero_grad(set_to_none=True)
        
        # Gradient accumulation
        for i in range(0, len(batch), microbatch):
            micro = batch[i:i+microbatch]
            
            # Prepare microbatch
            input_ids = torch.zeros((len(micro), 256), dtype=torch.long, device=device)
            target_ids = torch.zeros((len(micro), 256), dtype=torch.long, device=device)
            for j, ex in enumerate(micro):
                ids = ex["ids"][:256]
                input_ids[j, :len(ids)] = torch.tensor(ids, device=device)
                target_ids[j, :len(ids)-1] = input_ids[j, 1:len(ids)]
                target_ids[j, len(ids)-1] = 0
            
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, 16384).float(), target_ids.reshape(-1)
            ) / grad_accum
            
            if not torch.isfinite(loss):
                metrics["nonfinite_count"] += 1
                print(f"  Step {step}: Non-finite loss!")
                break
            
            loss.backward()
        
        # Gradient step
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if isinstance(grad_norm, torch.Tensor):
            grad_norm = grad_norm.item()
        metrics["grad_norms"].append(grad_norm)
        
        if not torch.isfinite(torch.tensor(grad_norm)):
            metrics["nonfinite_count"] += 1
            print(f"  Step {step}: Non-finite gradient!")
            metrics["skipped_updates"] += 1
            continue
        
        optimizer.step()
        scheduler.step()
        
        # Track loss
        loss_val = loss.item() * grad_accum
        if isinstance(loss_val, torch.Tensor):
            loss_val = loss_val.item()
        metrics["steps"].append({
            "step": step,
            "loss": loss_val,
            "grad_norm": grad_norm,
            "lr": optimizer.param_groups[0]["lr"],
        })
        
        if step % 4 == 0:
            print(f"  Step {step}: loss={loss.item()*grad_accum:.4f}, grad_norm={grad_norm:.4f}, lr={optimizer.param_groups[0]['lr']:.2e}")
    
    # Final loss
    model.eval()
    with torch.inference_mode():
        logits = model(input_ids)
        final_loss = F.cross_entropy(
            logits.reshape(-1, 16384).float(), target_ids.reshape(-1)
        ).item()
    metrics["final_loss"] = final_loss
    
    # Parameter movement
    final_params = model.state_dict()
    total_movement = 0.0
    for k in initial_params:
        diff = (final_params[k].cpu() - initial_params[k]).abs().mean().item()
        total_movement += diff
    metrics["param_movement"] = total_movement / len(initial_params)
    
    print(f"  Final loss: {final_loss:.4f}")
    print(f"  Avg grad norm: {sum(metrics['grad_norms'])/len(metrics['grad_norms']):.4f}")
    print(f"  Param movement: {metrics['param_movement']:.6f}")
    print(f"  Non-finite count: {metrics['nonfinite_count']}")
    print(f"  Skipped updates: {metrics['skipped_updates']}")
    
    # Save metrics
    out_file = out_dir / "lr_probes" / f"{probe_name}.json"
    out_file.parent.mkdir(exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(to_serializable(metrics), f, indent=2)
    
    return metrics


def main():
    out_dir = Path("independent-research/FCL-01")
    device = torch.device("cpu")
    
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    import random
    random.seed(42)
    
    # LR probes to test
    lrs = [
        (2e-5, "lr_2e-5"),
        (1e-4, "lr_1e-4"),
        (2e-4, "lr_2e-4"),
    ]
    
    results = {}
    for lr, name in lrs:
        results[name] = run_lr_probe(lr, name, out_dir, device)
    
    # Summary
    print("\n" + "=" * 60)
    print("LR PROBE SUMMARY")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Initial loss: {metrics['initial_loss']:.4f}")
        print(f"  Final loss: {metrics['final_loss']:.4f}")
        print(f"  Loss reduction: {metrics['initial_loss'] - metrics['final_loss']:.4f}")
        print(f"  Avg grad norm: {sum(metrics['grad_norms'])/len(metrics['grad_norms']):.4f}")
        print(f"  Param movement: {metrics['param_movement']:.6f}")
        print(f"  Non-finite: {metrics['nonfinite_count']}")
        print(f"  Skipped: {metrics['skipped_updates']}")
    
    # Save summary
    with open(out_dir / "lr_probes" / "summary.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)
    
    print("\nDone!")


if __name__ == "__main__":
    main()