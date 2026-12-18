"""Answer-only fine-tuning of the verified LifeLM Base on the corrected release."""

import json
from math import ceil, isfinite
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from lifelm_v02_week_3.inference.context import encode_prompt, pack_chat_history
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, load_assets


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "artifacts_v02/phase95_short_context_25k_v1_1_20261209"
TOKENIZER_PATH = ROOT / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"
BASE_CHECKPOINT = (Path.home() / "Downloads/LIFE_LM TRAINING/KAGGLE_FINAL_Training_for_real_this_Time"
                   / "FINAL_KAGGLE_TRAINING_11hr/best_model.pt")
TRAIN_SIZE = 512
FILES_PER_CUT = {512: 1, 4000: 2, 12000: 3, 25000: 4}
EPOCHS = 2
MICRO_BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.08
CLIP_NORM = 1.0
SEED = 9513
EOS = 0
IGNORE_INDEX = -100


def encode_example(row, tokenizer, context_length):
    question, mode = row["question"], row["mode"]
    if mode == "chat":
        prompt, prefix, dropped = pack_chat_history(
            question, row.get("history", []), tokenizer, context_length, max_new_tokens=1,
        )
        if dropped:
            raise ValueError("Chat history exceeded the context budget")
    else:
        evidence = [item["text"] for item in row.get("evidence", [])]
        prompt, prefix = encode_prompt(
            question, tokenizer, context_length, max_new_tokens=1, mode=mode, evidence=evidence,
        )

    text = prompt + row["separator"] + row["answer"]
    inputs = tokenizer.encode(text).ids
    if not prefix or inputs[:len(prefix)] != prefix:
        raise ValueError("Joint BPE changed the prompt prefix")
    if tokenizer.decode(prefix) != prompt or tokenizer.decode(inputs) != text:
        raise ValueError("Prompt or full text failed the tokenizer round trip")
    answer = inputs[len(prefix):]
    if not answer or EOS in inputs or len(inputs) + 1 > context_length:
        raise ValueError("Missing answer, inline EOS, or exceeded context budget")

    # The final prompt position predicts the first answer token.
    labels = [IGNORE_INDEX] * (len(prefix) - 1) + answer + [EOS]
    return inputs, labels


def load_examples(paths, tokenizer, context_length):
    examples = []
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                try:
                    examples.append(encode_example(row, tokenizer, context_length))
                except ValueError as error:
                    raise ValueError(f"{path.name}, {row['id']}: {error}") from error
    return examples


def collate(examples):
    width = max(len(inputs) for inputs, _ in examples)
    x = torch.full((len(examples), width), EOS, dtype=torch.long)
    y = torch.full_like(x, IGNORE_INDEX)
    for row, (inputs, labels) in enumerate(examples):
        x[row, :len(inputs)] = torch.tensor(inputs)
        y[row, :len(labels)] = torch.tensor(labels)
    return x, y


def count_targets(examples):
    return sum(len(labels) - labels.count(IGNORE_INDEX) for _, labels in examples)


def batch_loss(model, examples, device):
    x, y = collate(examples)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits = model(x.to(device))
        return F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(),
                               ignore_index=IGNORE_INDEX, reduction="sum")


def train_one_update(model, optimizer, scaler, examples, device):
    optimizer.zero_grad(set_to_none=True)
    total_targets = count_targets(examples)
    total_loss = 0.0
    for start in range(0, len(examples), MICRO_BATCH_SIZE):
        loss = batch_loss(model, examples[start:start + MICRO_BATCH_SIZE], device)
        total_loss += loss.detach()
        scaler.scale(loss / total_targets).backward()

    scaler.unscale_(optimizer)
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(gradients)
    if torch.isfinite(norm):
        torch.nn.utils.clip_grads_with_norm_(model.parameters(), CLIP_NORM, norm)
    elif not scaler.is_enabled() or all(torch.isfinite(grad).all() for grad in gradients):
        raise FloatingPointError("Non-finite gradient norm without a recoverable AMP overflow")

    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return float(total_loss) / total_targets, float(norm), scaler.get_scale() >= scale


@torch.no_grad()
def evaluate_loss(model, examples, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    for start in range(0, len(examples), MICRO_BATCH_SIZE):
        total_loss += batch_loss(model, examples[start:start + MICRO_BATCH_SIZE], device)
    model.train(was_training)
    return float(total_loss) / count_targets(examples)


def build_optimizer(model, total_updates, device):
    matrix_weights = [p for p in model.parameters() if p.ndim >= 2]
    other_weights = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": matrix_weights, "weight_decay": WEIGHT_DECAY},
         {"params": other_weights, "weight_decay": 0.0}],
        lr=LEARNING_RATE, betas=(0.9, 0.95), eps=1e-8,
    )
    warmup = max(1, round(total_updates * WARMUP_FRACTION))

    def lr_multiplier(completed):
        if completed < warmup:
            return (completed + 1) / warmup
        return max(0, total_updates - completed) / (total_updates - warmup + 1)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    return optimizer, scheduler, scaler


def save_checkpoint(path, model, config, successful_updates, train_size):
    if path.exists():
        raise FileExistsError(path)
    checkpoint = {"model": model.state_dict(), "model_config": config,
                  "step": successful_updates, "train_size": train_size,
                  "base_sha256": CHECKPOINT_SHA256}
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("xb") as file:
        torch.save(checkpoint, file)
    temporary_path.replace(path)


def run_training(train_size=TRAIN_SIZE, base_checkpoint=BASE_CHECKPOINT, run_dir=None, device="cuda:0"):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the default FP16 run")
    if train_size not in FILES_PER_CUT:
        raise ValueError(f"Choose one of {list(FILES_PER_CUT)} training sizes")
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model, tokenizer, config, _ = load_assets(base_checkpoint, TOKENIZER_PATH, device=device)
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("The Base must load as FP32 before autocast")
    paths = [DATA_DIR / f"train_{i:02d}.jsonl" for i in range(1, FILES_PER_CUT[train_size] + 1)]
    train = load_examples(paths, tokenizer, config["context_length"])
    validation = load_examples([DATA_DIR / "sft_validation.jsonl"], tokenizer, config["context_length"])
    if len(train) != train_size or len(validation) != 48:
        raise ValueError("Unexpected training or validation row count")

    update_size = MICRO_BATCH_SIZE * GRADIENT_ACCUMULATION
    first_sizes = [train_size // 2, train_size // 2] if train_size == 512 else [train_size]
    total_updates = sum(ceil(n / update_size) for n in first_sizes)
    total_updates += (EPOCHS - 1) * ceil(train_size / update_size)
    optimizer, scheduler, scaler = build_optimizer(model, total_updates, device)
    run_dir = Path(run_dir) if run_dir is not None else Path(f"checkpoints/sft_{train_size}")
    run_dir.mkdir(parents=True, exist_ok=False)

    attempt = successful = 0
    model.train()
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(train)
        end = 0
        for size in first_sizes if epoch == 1 else [train_size]:
            start, end = end, end + size
            for offset in range(start, end, update_size):
                batch = train[offset:min(offset + update_size, end)]
                lr = optimizer.param_groups[0]["lr"]
                loss, norm, applied = train_one_update(model, optimizer, scaler, batch, device)
                attempt += 1
                if applied:
                    successful += 1
                    scheduler.step()
                print(f"Attempt {attempt}/{total_updates} | success {successful} | skipped {not applied} | "
                      f"loss {loss:.4f} | norm {norm:.3f} | lr {lr:.2e}", flush=True)

            validation_loss = evaluate_loss(model, validation, device)
            if not successful or not isfinite(validation_loss):
                raise FloatingPointError("Checkpoint requires a successful update and finite validation loss")
            path = run_dir / f"attempt-{attempt:06d}.pt"
            save_checkpoint(path, model, config, successful, train_size)
            print(f"Epoch {epoch}, examples {end}/{train_size} | validation {validation_loss:.4f} | {path}", flush=True)


if __name__ == "__main__":
    run_training()
