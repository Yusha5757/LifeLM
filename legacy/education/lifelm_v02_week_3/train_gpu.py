import torch.nn.functional as F
import torch
from pathlib import Path
from lifelm_v02_week_3.train_config import MODEL_CONFIG
from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_v02_week_3.batches import TokenBatcher

learning_rate = 3e-4
weight_decay = 0.1
micro_batch_size = 1
gradient_accumulation = 32

def build_training_objects(data_root):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this training run")

    device = torch.device("cuda:0")

    model = LifeLMGPT(MODEL_CONFIG).to(device)

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("MODEL PARAMETERS:", parameters)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    scaler = torch.amp.GradScaler("cuda")

    train_batcher = TokenBatcher(
        split="train",
        context_length=MODEL_CONFIG["context_length"],
        batch_size=micro_batch_size,
        data_root=data_root,
        seed=42
    )

    validation_batcher = TokenBatcher(
        split="validation",
        context_length=MODEL_CONFIG["context_length"],
        batch_size=micro_batch_size,
        data_root=data_root,
        seed=43
    )

    return model, optimizer, scaler, train_batcher, validation_batcher, device


def train_one_update(
    model,
    optimizer,
    scaler,
    train_batcher,
    device
):
    optimizer.zero_grad(set_to_none=True)

    mean_loss = 0.0

    for micro_step in range(gradient_accumulation):
        x, y = train_batcher.next_batch()

        x = x.to(device)
        y = y.to(device)

        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, MODEL_CONFIG["vocab_size"]),
                y.reshape(-1)
            )

        mean_loss += loss.detach().item() / gradient_accumulation

        scaled_loss = loss / gradient_accumulation
        scaler.scale(scaled_loss).backward()

    scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    scaler.step(optimizer)
    scaler.update()

    return mean_loss, grad_norm.item()



def evaluate_loss(model, validation_batcher, device, num_batches=4):
    was_training = model.training
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for _ in range(num_batches):
            x, y = validation_batcher.next_batch()

            x = x.to(device)
            y = y.to(device)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)

                loss = F.cross_entropy(
                    logits.reshape(-1, MODEL_CONFIG["vocab_size"]),
                    y.reshape(-1)
                )

            total_loss += loss.item()

    model.train(was_training)

    return total_loss / num_batches



def save_checkpoint(path, model, optimizer, scaler, step):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "model_config": MODEL_CONFIG
    }

    temporary_path = path.with_name(path.name + ".tmp")

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)

    print(f"Checkpoint saved: {path} | Step: {step}")


def load_checkpoint(path, model, optimizer, scaler, device):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["model_config"] != MODEL_CONFIG:
        raise ValueError("Checkpoint model configuration does not match")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint["scaler"])

    step = checkpoint["step"]

    print(f"Checkpoint loaded: {path} | Step: {step}")

    return step



def run_training(
    data_root,
    checkpoint_path="checkpoints/latest.pt",
    max_updates=1000,
    log_every=10,
    val_every=100,
    save_every=100
):
    model, optimizer, scaler, train_batcher, val_batcher, device = (
        build_training_objects(data_root)
    )

    checkpoint_path = Path(checkpoint_path)
    start_step = 0

    if checkpoint_path.is_file():
        start_step = load_checkpoint(
            checkpoint_path, model, optimizer, scaler, device
        )

    for step in range(start_step + 1, max_updates + 1):
        train_loss, grad_norm = train_one_update(
            model, optimizer, scaler, train_batcher, device
        )

        if step % log_every == 0 or step == start_step + 1:
            print(
                f"Step {step} | "
                f"Train loss: {train_loss:.4f} | "
                f"Grad norm: {grad_norm:.4f}",
                flush=True
            )

        if step % val_every == 0:
            val_loss = evaluate_loss(model, val_batcher, device)
            print(f"Step {step} | Validation loss: {val_loss:.4f}", flush=True)

        if step % save_every == 0 or step == max_updates:
            save_checkpoint(
                checkpoint_path, model, optimizer, scaler, step
            )

    return model
