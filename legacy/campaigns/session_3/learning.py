"""Shared native supervised forward, exact batch accounting and recoverable updates."""

import hashlib
import json
import random
import platform

import numpy as np
import torch
from torch.nn import functional as F

from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, atomic_torch, starting_weights
from lifelm_posttrain_v1.objectives import TrainingModel
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256, verify_sha256
from lifelm_v02_week_3.inference.prompting import format_prompt

from .assets import PARENT_TENSOR, digest


def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update((json.dumps([name, list(tensor.shape), str(tensor.dtype)], separators=(",", ":")) + "\n").encode())
        h.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    return h.hexdigest()


def pack(tokenizer, pairs, device):
    values, positions, targets, sizes = [], [], [], []
    for prompt, answer in pairs:
        text = format_prompt(prompt, "qa")
        prefix = tokenizer.encode(text).ids
        whole = tokenizer.encode(text + " " + answer).ids
        if whole[:len(prefix)] != prefix or len(whole) <= len(prefix) or 0 in whole or len(whole) >= 2048:
            raise ValueError("Invalid causal prompt/answer token boundary")
        values.append((whole, len(prefix)))
    width = max(len(whole) for whole, _ in values)
    padded = torch.zeros((len(values), width), dtype=torch.long)
    for index, (whole, begin) in enumerate(values):
        padded[index, :len(whole)] = torch.tensor(whole)
        positions.extend(index * width + j for j in range(begin - 1, len(whole)))
        labels = whole[begin:] + [0]
        targets.extend(labels)
        sizes.append(len(labels))
    return (padded.to(device), torch.tensor(positions, device=device),
            torch.tensor(targets, device=device), sizes, sum(len(x) for x, _ in values))


def optimizer_for(model, cfg, device):
    weights = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": weights, "weight_decay": .01},
                              {"params": vectors, "weight_decay": 0.0}],
                             lr=cfg["lr"], betas=(.9, .95), fused=device.type == "cuda")


def schedule(seed, count, step, size):
    if count < size:
        raise ValueError("Insufficient distinct groups")
    result = []
    pointer = step * size
    while len(result) < size:
        cycle, index = divmod(pointer, count)
        order = list(range(count))
        random.Random(seed + cycle).shuffle(order)
        take = min(count - index, size - len(result))
        result.extend(order[index:index + take])
        pointer += take
    return result


def recipe_signature(config, mode, device):
    return digest({"config": config, "mode": mode, "device": str(device), "torch": str(torch.__version__),
                   "architecture": platform.machine(),
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None})


class Lane:
    def __init__(self, name, device, state, tokenizer, task, replay, cfg, input_sha):
        self.name, self.device, self.tokenizer = name, device, tokenizer
        self.model = TrainingModel(MODEL_CONFIG)
        self.model.load_state_dict(state, strict=True)
        self.model.to(device)
        self.optimizer = optimizer_for(self.model, cfg, device)
        self.scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda", init_scale=512)
        self.task, self.replay, self.cfg, self.input_sha = task, replay, cfg, input_sha
        self.step = self.attempt = self.skips = self.consecutive_skips = 0
        self.identity = recipe_signature(cfg, name, device)

    def update(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.attempt += 1
        cfg = self.cfg
        group_ids = schedule(cfg["seed"], len(self.task), self.step, cfg["groups_per_update"])
        selected = [row for index in group_ids for row in self.task[index]]
        direct = [(row["prompt"], row["answer"]) for row in selected]
        if self.name == "evidence":
            aux = [(row["trace_prompt"], row["trace_answer"]) for row in selected]
        else:
            aux = [(row["control_prompt"], row["answer"]) for row in selected]
        cuda = self.device.type == "cuda"
        lr = cfg["lr"] * min(1.0, (self.step + 1) / cfg["warmup_updates"])
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        summary = {}
        for name, pairs, coefficient in (("direct", direct, 1.0), ("aux", aux, cfg["auxiliary_weight"])):
            loss_sum = content = eos = seen = 0
            for start in range(0, len(pairs), cfg["microbatch"]):
                data, positions, labels, sizes, tokens = pack(
                    self.tokenizer, pairs[start:start + cfg["microbatch"]], self.device)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=cuda):
                    output = self.model.supervised_logits(data, positions)
                terms = F.cross_entropy(output.float(), labels, reduction="none")
                if not torch.isfinite(terms).all().item():
                    self.optimizer.zero_grad(set_to_none=True)
                    return self.skip_record("nonfinite_forward", group_ids)
                row_losses = [(part[:-1].sum() + cfg["eos_weight"] * part[-1])
                              / (len(part) - 1 + cfg["eos_weight"]) for part in terms.split(sizes)]
                loss = torch.stack(row_losses).sum() / len(pairs)
                self.scaler.scale(loss * coefficient).backward()
                loss_sum += float(loss.detach())
                content += labels.numel() - len(sizes)
                eos += len(sizes)
                seen += tokens
            summary[name] = {"loss": loss_sum, "answer_tokens": content, "eos_targets": eos, "input_tokens": seen}
        idx = (np.arange(len(self.replay)) * 307 + self.step * 103 + cfg["seed"]) % self.replay.shape[1]
        raw = self.replay[np.arange(len(self.replay)), idx].astype(np.int64)
        ids = torch.as_tensor(raw, device=self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=cuda):
            pred = self.model(ids[:, :-1], use_precomputed_rope=True)
        original = F.cross_entropy(pred.float().flatten(0, 1), ids[:, 1:].flatten())
        if not torch.isfinite(original).item():
            self.optimizer.zero_grad(set_to_none=True)
            return self.skip_record("nonfinite_replay", group_ids)
        self.scaler.scale(original * cfg["replay_weight"]).backward()
        self.scaler.unscale_(self.optimizer)
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=not cuda)
        prior_scale = self.scaler.get_scale()
        if not torch.isfinite(grad).item():
            self.scaler.update(new_scale=prior_scale * 0.5)
            self.optimizer.zero_grad(set_to_none=True)
            return self.skip_record("nonfinite_gradient_norm", group_ids)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() < prior_scale:
            return self.skip_record("fp16_gradient_overflow", group_ids)
        self.step += 1
        self.consecutive_skips = 0
        return {"step": self.step, "attempt": self.attempt, "applied": True, "lr": lr, "groups": group_ids,
                "grad_norm": float(grad), "scaler": self.scaler.get_scale(), "instruction": summary,
                "replay_ce": float(original.detach()), "replay_targets": int(ids[:, 1:].numel()),
                "replay_indices": idx.tolist()}

    def skip_record(self, reason, groups):
        self.skips += 1
        self.consecutive_skips += 1
        return {"step": self.step, "attempt": self.attempt, "applied": False, "reason": reason,
                "groups": groups, "scaler": self.scaler.get_scale()}

    def save(self, path, controller):
        atomic_torch(path, {"marker": "session3-recovery-v1", "identity": self.identity,
                            "input_sha256": self.input_sha, "config": self.cfg,
                            "lane": self.name, "model": self.model.state_dict(),
                            "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                            "step": self.step, "attempt": self.attempt, "skips": self.skips,
                            "consecutive_skips": self.consecutive_skips, "controller": controller})
        return file_sha256(path)

    def restore(self, path, pin):
        verify_sha256(path, pin)
        artifact = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (artifact["marker"], artifact["input_sha256"], artifact["identity"], artifact["lane"]) != (
                "session3-recovery-v1", self.input_sha, self.identity, self.name):
            raise ValueError("Recovery identity or runtime differs")
        self.model.load_state_dict(artifact["model"], strict=True)
        self.optimizer.load_state_dict(artifact["optimizer"])
        self.scaler.load_state_dict(artifact["scaler"])
        for key in ("step", "attempt", "skips", "consecutive_skips"):
            setattr(self, key, artifact[key])
        return artifact["controller"]

    def native(self, path, recovery_sha):
        state = {key: tensor.detach().cpu() for key, tensor in self.model.state_dict().items()}
        atomic_torch(path, dict(model=state, model_config=MODEL_CONFIG, base_sha256=CHECKPOINT_SHA256,
                               parent_tensor_sha256=PARENT_TENSOR, input_sha256=self.input_sha,
                               step=self.step, lane=self.name, recovery_sha256=recovery_sha))
        pin = file_sha256(path)
        reloaded = starting_weights(path, pin, allow_candidate=True)
        if not all(torch.equal(tensor, reloaded[key]) for key, tensor in state.items()):
            raise ValueError("Native state failed tensor round-trip")
        return pin
