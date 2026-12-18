#!/usr/bin/env python3
"""
FCL-01 Main Training Script
Runs Arm A (SFT only) and Arm B (CPT + SFT) from authenticated Base.
"""

import json
import random
import time
from pathlib import Path
from typing import List, Dict

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, starting_weights, native_state
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256


class TrainingExample:
    def __init__(self, prompt_ids: List[int], answer_ids: List[int], source: str):
        self.prompt_ids = prompt_ids
        self.answer_ids = answer_ids
        self.source = source
    
    @property
    def total_length(self) -> int:
        return len(self.prompt_ids) + len(self.answer_ids)


class FCLTrainer:
    def __init__(self, config: Dict, device: torch.device, out_dir: Path):
        self.config = config
        self.device = device
        self.out_dir = out_dir
        
        # Load tokenizer
        self.tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
        
        # Load base state
        base_path = out_dir / "base.pt"
        self.base_state = starting_weights(base_path, CHECKPOINT_SHA256, allow_candidate=False)
        
        # Training state
        self.model: LifeLMGPT = None
        self.optimizer: AdamW = None
        self.scheduler: LambdaLR = None
        self.step = 0
        self.global_step = 0
        self.epoch = 0
        
        # Metrics
        self.metrics_file = out_dir / "training_logs" / "metrics.jsonl"
        self.metrics_file.parent.mkdir(exist_ok=True)
        self.totals = {
            "input_tokens": 0, "answer_tokens": 0, "eos_tokens": 0,
            "replay_tokens": 0, "updates": 0, "skips": 0
        }
        
        # Data
        self.cpt_data: List[TrainingExample] = []
        self.sft_data: List[TrainingExample] = []
        self.replay_data: List[TrainingExample] = []
        self.replay_index = 0
        
        # Seeds
        torch.manual_seed(config["seed"])
        random.seed(config["seed"])
    
    def load_data(self):
        """Load prepared data from manifests."""
        manifests_dir = self.out_dir / "manifests"
        
        # CPT data
        with open(manifests_dir / "cpt_data.jsonl") as f:
            for line in f:
                ex = json.loads(line)
                self.cpt_data.append(TrainingExample(
                    ex["prompt_ids"], ex["answer_ids"], ex["source"]
                ))
        
        # SFT data
        with open(manifests_dir / "sft_data.jsonl") as f:
            for line in f:
                ex = json.loads(line)
                self.sft_data.append(TrainingExample(
                    ex["prompt_ids"], ex["answer_ids"], ex["source"]
                ))
        
        # Replay data
        with open(manifests_dir / "replay_data.jsonl") as f:
            for line in f:
                ex = json.loads(line)
                self.replay_data.append(TrainingExample(
                    ex["prompt_ids"], ex["answer_ids"], ex["source"]
                ))
        
        print(f"Loaded: {len(self.cpt_data)} CPT, {len(self.sft_data)} SFT, {len(self.replay_data)} replay")
    
    def build_model(self) -> LifeLMGPT:
        model_config = {**MODEL_CONFIG, "context_length": self.config["context_length"]}
        model = LifeLMGPT(model_config)
        model.load_state_dict(self.base_state, strict=True)
        return model
    
    def build_optimizer(self, model: LifeLMGPT) -> AdamW:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        return AdamW(
            [{"params": decay, "weight_decay": self.config["weight_decay"]},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=self.config["lr"], betas=(self.config["beta1"], self.config["beta2"])
        )
    
    def build_scheduler(self, optimizer: AdamW, total_steps: int) -> LambdaLR:
        warmup = self.config["warmup_steps"]
        def lr_lambda(step: int):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.15 + 0.85 * (1 + torch.cos(torch.pi * torch.tensor(min(1.0, progress)))) / 2
        return LambdaLR(optimizer, lr_lambda)
    
    def log(self, event: str, **data):
        # Convert all values to native Python types
        clean_data = {}
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                clean_data[k] = v.item()
            elif isinstance(v, (int, float, str, bool)) or v is None:
                clean_data[k] = v
            else:
                clean_data[k] = str(v)
        
        entry = {
            "event": event,
            "step": self.step,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "elapsed_s": time.time() - self.start_time,
            **clean_data
        }
        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
        if event != "update" or self.step <= 4 or self.step % 50 == 0:
            print(json.dumps(entry), flush=True)
    
    def get_replay_batch(self, batch_size: int) -> List[TrainingExample]:
        if not self.replay_data:
            return []
        examples = []
        for _ in range(batch_size):
            if self.replay_index >= len(self.replay_data):
                random.shuffle(self.replay_data)
                self.replay_index = 0
            examples.append(self.replay_data[self.replay_index])
            self.replay_index += 1
        return examples
    
    def training_step_sft(self, examples: List[TrainingExample]) -> Dict:
        """SFT step - supervise only answer positions."""
        self.model.train()
        
        max_len = max(min(e.total_length, self.config["context_length"]) for e in examples)
        batch_size = len(examples)
        
        input_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.device)
        target_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.device)
        answer_masks = torch.zeros((batch_size, max_len), dtype=torch.bool, device=self.device)
        
        for i, ex in enumerate(examples):
            total_len = min(ex.total_length, max_len)
            prompt_len = min(len(ex.prompt_ids), total_len)
            answer_len = total_len - prompt_len
            
            input_ids[i, :prompt_len] = torch.tensor(ex.prompt_ids[:prompt_len], device=self.device)
            input_ids[i, prompt_len:total_len] = torch.tensor(ex.answer_ids[:answer_len], device=self.device)
            
            target_ids[i, :total_len-1] = input_ids[i, 1:total_len]
            target_ids[i, total_len-1] = 0  # EOS
            
            answer_masks[i, prompt_len-1:total_len] = True
        
        logits = self.model(input_ids)
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = target_ids.reshape(-1)
        flat_mask = answer_masks.reshape(-1)
        
        valid_targets = flat_targets[flat_mask]
        valid_logits = flat_logits[flat_mask]
        
        if len(valid_targets) > 0:
            loss = F.cross_entropy(valid_logits.float(), valid_targets, reduction="mean")
        else:
            loss = flat_logits.new_zeros(())
        
        loss.backward()
        
        self.totals["answer_tokens"] += flat_mask.sum().item()
        self.totals["eos_tokens"] += batch_size
        
        return {"loss": loss.item()}
    
    def training_step_cpt(self, examples: List[TrainingExample]) -> Dict:
        """CPT step - supervise all positions."""
        self.model.train()
        
        max_len = max(min(e.total_length, self.config["context_length"]) for e in examples)
        batch_size = len(examples)
        
        input_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.device)
        target_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.device)
        
        for i, ex in enumerate(examples):
            total_len = min(ex.total_length, max_len)
            full_ids = ex.prompt_ids + ex.answer_ids
            input_ids[i, :total_len] = torch.tensor(full_ids[:total_len], device=self.device)
            target_ids[i, :total_len-1] = input_ids[i, 1:total_len]
            target_ids[i, total_len-1] = 0
        
        logits = self.model(input_ids)
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = target_ids.reshape(-1)
        
        loss = F.cross_entropy(flat_logits.float(), flat_targets, reduction="mean")
        loss.backward()
        
        self.totals["answer_tokens"] += flat_targets.numel()
        
        return {"loss": loss.item()}
    
    def training_step_replay(self, examples: List[TrainingExample]) -> Dict:
        """Replay step - supervise all positions."""
        return self.training_step_cpt(examples)
    
    def run_phase(self, name: str, data: List[TrainingExample], steps: int, 
                  is_cpt: bool, reset_optimizer: bool = True):
        """Run a training phase."""
        print(f"\n=== {name} ({'CPT' if is_cpt else 'SFT'}) ===")
        
        if reset_optimizer or self.model is None:
            self.model = self.build_model().to(self.device)
            self.optimizer = self.build_optimizer(self.model)
        
        self.scheduler = self.build_scheduler(self.optimizer, steps)
        self.start_time = time.time()
        self.step = 0
        
        random.shuffle(data)
        data_idx = 0
        
        while self.step < steps:
            # Get batch
            batch = data[data_idx:data_idx + self.config["effective_batch"]]
            if len(batch) < self.config["effective_batch"]:
                random.shuffle(data)
                data_idx = 0
                batch = data[:self.config["effective_batch"]]
            data_idx += self.config["effective_batch"]
            
            # Get replay batch
            replay_batch = self.get_replay_batch(
                int(self.config["effective_batch"] * self.config["replay_proportion"])
            )
            
            # Gradient accumulation
            self.optimizer.zero_grad(set_to_none=True)
            
            # Main data microbatches
            train_fn = self.training_step_cpt if is_cpt else self.training_step_sft
            for i in range(0, len(batch), self.config["microbatch"]):
                micro = batch[i:i + self.config["microbatch"]]
                train_fn(micro)
            
            # Replay microbatches
            for i in range(0, len(replay_batch), self.config["microbatch"]):
                micro = replay_batch[i:i + self.config["microbatch"]]
                self.training_step_replay(micro)
            
            # Gradient step
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["grad_clip"])
            if isinstance(grad_norm, torch.Tensor):
                grad_norm = grad_norm.item()
            
            if not torch.isfinite(torch.tensor(grad_norm)):
                self.totals["skips"] += 1
                print(f"  Step {self.step}: Non-finite gradient, skipping")
                continue
            
            self.optimizer.step()
            self.scheduler.step()
            self.step += 1
            self.global_step += 1
            self.totals["updates"] += 1
            
            # Logging
            if self.step % 10 == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                self.log("update", phase=name, step=self.step, lr=lr, grad_norm=float(grad_norm))
            
            # Evaluation
            if self.step % self.config["eval_interval"] == 0:
                self.evaluate(name, f"step_{self.step}")
        
        # Final evaluation
        self.evaluate(name, "final")
    
    def run_arm_a(self):
        """Arm A: Broad natural SFT only."""
        self.load_data()
        total_sft_steps = self.config["sft_positions"] // self.config["scheduled_positions_per_update"]
        self.run_phase("arm_a_sft", self.sft_data, total_sft_steps, is_cpt=False)
        self.save_checkpoint("arm_a_final.pt")
    
    def run_arm_b(self):
        """Arm B: CPT + SFT."""
        self.load_data()
        
        # Phase 1: CPT
        total_cpt_steps = self.config["cpt_positions"] // self.config["scheduled_positions_per_update"]
        self.run_phase("arm_b_cpt", self.cpt_data, total_cpt_steps, is_cpt=True)
        self.save_checkpoint("arm_b_cpt_final.pt")
        
        # Phase 2: SFT (reset optimizer)
        total_sft_steps = self.config["sft_positions"] // self.config["scheduled_positions_per_update"]
        self.run_phase("arm_b_sft", self.sft_data, total_sft_steps, is_cpt=False, reset_optimizer=True)
        self.save_checkpoint("arm_b_final.pt")
    
    def evaluate(self, arm_name: str, suffix: str):
        """Run generation evaluation."""
        self.model.eval()
        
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
        ]
        
        results = []
        for prompt in dev_prompts:
            formatted = f"Question: {prompt}\nAnswer:"
            input_ids = torch.tensor([self.tokenizer.encode(formatted).ids], device=self.device)
            
            with torch.inference_mode():
                for _ in range(128):
                    logits = self.model(input_ids)
                    next_id = torch.argmax(logits[0, -1, :]).item()
                    if next_id == 0:
                        break
                    input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=self.device)], dim=1)
                    if input_ids.shape[1] >= 2048:
                        break
            
            generated_ids = input_ids[0].tolist()[len(self.tokenizer.encode(formatted).ids):]
            generation = self.tokenizer.decode(generated_ids)
            results.append({"prompt": prompt, "generation": generation})
        
        # Save
        out_file = self.out_dir / "raw_generations" / f"{arm_name}_{suffix}.jsonl"
        out_file.parent.mkdir(exist_ok=True)
        with open(out_file, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        
        self.log("eval", arm=arm_name, suffix=suffix, num_prompts=len(dev_prompts))
    
    def save_checkpoint(self, name: str):
        path = self.out_dir / "checkpoints" / name
        path.parent.mkdir(exist_ok=True)
        
        weights = native_state(self.model)
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all().item() for t in weights.values()):
            raise FloatingPointError("Export contains invalid tensors")
        
        torch.save({
            "model": weights,
            "model_config": self.model.config,
            "base_sha256": CHECKPOINT_SHA256,
            "step": self.global_step,
        }, path)
        
        print(f"Saved checkpoint to {path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="FCL-01 Training")
    parser.add_argument("--arm", choices=["a", "b", "both"], default="both")
    parser.add_argument("--lr", type=float, default=1e-4)  # From LR probe results
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("independent-research/FCL-01"))
    args = parser.parse_args()
    
    config = {
        "seed": 42,
        "context_length": 256,
        "lr": args.lr,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "warmup_steps": 16,
        "microbatch": 2,
        "grad_accum": 4,
        "effective_batch": 8,
        "scheduled_positions_per_update": 2048,
        "cpt_positions": 262144,
        "sft_positions": 262144,
        "replay_proportion": 0.25,
        "eval_interval": 32,
    }
    config["effective_batch"] = config["microbatch"] * config["grad_accum"]
    config["scheduled_positions_per_update"] = config["effective_batch"] * config["context_length"]
    
    device = torch.device(args.device)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    
    trainer = FCLTrainer(config, device, args.out)
    
    if args.arm in ["a", "both"]:
        trainer.run_arm_a()
    
    if args.arm in ["b", "both"]:
        trainer.run_arm_b()


if __name__ == "__main__":
    main()