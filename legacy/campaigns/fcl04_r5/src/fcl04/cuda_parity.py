"""Compare the distributed kernel path with a serial, synthetic reference."""
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from fcl03.modeling import build_model, split_weight_decay
from fcl03.dist_utils import all_gather_object
from fcl03.checkpointing import weights_digest
from fcl03.objectives import backward_update, build_sft_plan, optimizer_step


def batches(cfg, rank):
    rng = torch.Generator().manual_seed(42045 + rank)
    steps = []
    for i in range(cfg["accumulation"]):
        raw, boundaries = [], []
        for j in range(cfg["microbatch"]):
            n = cfg["sft_context"] - (11 * i + j + rank) % 23
            raw.append(torch.randint(1, 64, (n-1,), generator=rng).tolist() + [0])
            boundaries.append(n//2 + (i+j+rank) % 7)
        steps.append(("sft", build_sft_plan(raw, boundaries, [0]*len(raw)), ()))
    replay = torch.randint(1, 64, (cfg["replay_count"]//cfg["world"], cfg["replay_context"]+1), generator=rng)
    return steps + [("replay", replay, ())]


def reference_loss(model, stream, batch, device):
    inputs = (batch.input_ids if stream == "sft" else batch).to(device)
    logits = model(inputs, use_precomputed_rope=False)[:, :-1]
    targets = inputs[:, 1:]
    if stream == "sft":
        mask = batch.position_mask.to(device)
        logits, targets = logits[mask], targets[mask]
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"), targets.numel()


def adamw_first_step_reference(model, optimizer, scale, clip):
    """Independent first-step AdamW oracle, using the actual unscaled gradients."""
    params = list(model.parameters())
    grads = [p.grad.detach().double() / scale for p in params]
    if not all(torch.isfinite(g).all().item() for g in grads):
        raise FloatingPointError("Nonfinite gradient in AdamW oracle")
    norm = sum(g.square().sum().item() for g in grads)**.5
    factor = min(1., clip / (norm + 1e-6))
    by_id = {id(p): g * factor for p, g in zip(params, grads, strict=True)}
    predictions = {}
    for group in optimizer.param_groups:
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        for p in group["params"]:
            if optimizer.state.get(p):
                raise ValueError("AdamW oracle requires fresh optimizer state")
            g = by_id[id(p)]
            # At t=1, bias corrected m=g and v=g^2, for either beta pair.
            predictions[id(p)] = p.detach().double() * (1-lr*wd) - lr*g/(g.abs()+eps)
    return [predictions[id(p)] for p in params]


def verify_adamw_update(sample, serial, expected_sample, expected_serial, old):
    # Near zero, g/(|g|+eps) is not Lipschitz at the scale of FP16
    # gradient noise. Compare each update to its own independent oracle.
    actual_sample = [p.detach().double() for p in sample.parameters()]
    actual_serial = [p.detach().double() for p in serial.parameters()]
    error = max((a-b).abs().max().item() for a,b in
                list(zip(actual_sample, expected_sample, strict=True)) +
                list(zip(actual_serial, expected_serial, strict=True)))
    raw = max((a-b).abs().max().item() for a,b in zip(actual_sample, actual_serial, strict=True))
    explained = max((a-b).abs().max().item() for a,b in zip(expected_sample, expected_serial, strict=True))
    residual = max(((a-b)-(x-y)).abs().max().item()
                   for a,b,x,y in zip(actual_sample, actual_serial, expected_sample, expected_serial, strict=True))
    if not (error <= 2e-6 and residual <= 2e-6
            and any(not torch.equal(a,p) for a,p in zip(old, sample.parameters(), strict=True))):
        raise ValueError(f"AdamW analytical parity failed: {error=}, {residual=}, {raw=}")
    return raw, explained, residual, error


def compare(cfg, rank, device, precision):
    sizes = {"context_length": cfg["model"]["context_length"], "num_heads": 2,
             "transformer_blocks": 1, "vocab_size": 64, "d_model": 32}
    world = cfg["world"]
    torch.manual_seed(7401)
    sample = build_model(sizes, training=True).to(device)
    serial = build_model(sizes, training=True).to(device)
    serial.load_state_dict(sample.state_dict())
    wrapped = DistributedDataParallel(sample, device_ids=[device.index] if device.type == "cuda" else None,
                                      broadcast_buffers=False)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=128)
    reference_scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=128)
    optim = torch.optim.AdamW(split_weight_decay(sample), lr=cfg["sft_peak_lr"], betas=(.9,.95), eps=1e-8)
    ref_optim = torch.optim.AdamW(split_weight_decay(serial), lr=cfg["sft_peak_lr"], betas=(.9,.95), eps=1e-8)
    weights = {"sft": .60, "replay": .40}
    counts, metrics = backward_update(wrapped, batches(cfg, rank), weights, scaler, device, precision, 1, world)
    expected_counts = dict.fromkeys(weights, 0)
    expected_sums = dict.fromkeys(weights, 0.)
    cast = precision if amp else torch.bfloat16
    for replica in range(world):
        for kind, batch, _ in batches(cfg, replica):
            with torch.autocast(device_type=device.type, dtype=cast, enabled=amp):
                loss, n = reference_loss(serial, kind, batch, device)
            expected_counts[kind] += n
            expected_sums[kind] += float(loss.detach())
            reference_scaler.scale(loss * weights[kind] / counts[kind]).backward()
    if any(counts[k] != n for k,n in expected_counts.items()):
        raise ValueError("Parity global valid-target denominators differ")
    observed_sums = {"sft": metrics["answer_content"][0] + metrics["eos"][0], "replay": metrics["replay"][0]}
    loss_relative = max(abs(observed_sums[k]-v)/v for k,v in expected_sums.items())
    squared, reference_squared, max_absolute = 0., 0., 0.
    scale = scaler.get_scale()
    old = [p.detach().clone() for p in sample.parameters()]
    for lhs, rhs in zip(sample.parameters(), serial.parameters(), strict=True):
        delta = (lhs.grad-rhs.grad)/scale
        squared += delta.square().sum().item()
        reference_squared += (rhs.grad/scale).square().sum().item()
        max_absolute = max(max_absolute, delta.abs().max().item())
    relative_l2 = (squared/reference_squared)**.5
    if not (relative_l2 <= .015 and max_absolute <= .0015 and loss_relative <= .001):
        raise ValueError(f"Reference parity failed: gradient {relative_l2=}, {max_absolute=}, {loss_relative=}")
    # The explicit reference never performs distributed scaling or reductions.
    expected_sample = adamw_first_step_reference(sample, optim, scale, 1.)
    expected_serial = adamw_first_step_reference(serial, ref_optim, reference_scaler.get_scale(), 1.)
    reference_scaler.unscale_(ref_optim)
    torch.nn.utils.clip_grad_norm_(serial.parameters(), 1.)
    reference_scaler.step(ref_optim)
    reference_scaler.update()
    if optimizer_step(wrapped, optim, scaler, device, 1.)[0]:
        raise FloatingPointError("Synthetic parity optimizer step was skipped")
    update_maximum, explained, residual, oracle_error = verify_adamw_update(
        sample, serial, expected_sample, expected_serial, old)
    if len(set(all_gather_object(weights_digest(sample.state_dict())))) != 1:
        raise ValueError("Distributed optimizer weights differ between ranks")
    skipped_and_synchronized = False
    if amp:
        before = [p.detach().clone() for p in sample.parameters()]
        optim.zero_grad(set_to_none=True)
        backward_update(wrapped, batches(cfg, rank), weights, scaler, device, precision, 1, world)
        if rank == 0:
            next(sample.parameters()).grad.reshape(-1)[0] = float("inf")
        previous = scaler.get_scale()
        skipped, norm = optimizer_step(wrapped, optim, scaler, device, 1.)
        skipped_and_synchronized = (skipped and norm is None and scaler.get_scale() == previous/2
                                    and all(torch.equal(a, p) for a,p in zip(before, sample.parameters())))
        if not skipped_and_synchronized:
            raise RuntimeError("Injected rank-local AMP overflow did not skip on every rank")
    return {"global_targets": counts, "gradient_relative_l2": relative_l2, "gradient_absolute_max": max_absolute,
            "loss_relative_max": loss_relative, "adamw_absolute_max": update_maximum,
            "adamw_expected_cross_path_max": explained, "adamw_cross_path_residual_max": residual,
            "adamw_oracle_error_max": oracle_error, "parity_revision": "R2",
            "injected_overflow_passed": skipped_and_synchronized, "uses_training_exposures": False,
            "tolerances": {"gradient_relative_l2": .015, "gradient_absolute_max": .0015,
                           "loss_relative_max": .001, "adamw_oracle_error_max": 2e-6,
                           "adamw_cross_path_residual_max": 2e-6}}
