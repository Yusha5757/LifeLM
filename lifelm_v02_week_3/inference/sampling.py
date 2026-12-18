from collections import Counter
import math
import torch


class ConstraintError(ValueError):
    """No model token satisfies the active constraints."""


def validate_sampling_settings(
    temperature,
    top_k,
    top_p,
    repetition_penalty,
    repetition_window,
    eos_id,
    vocab_size=None,
    min_p=0.0,
    eta=0.0,
    typical_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    dynamic_temperature_min=None,
    no_repeat_ngram_size=0,
    logit_bias=None,
    banned_tokens=None,
    allowed_tokens=None,
    eos_logit_bias=0.0,
):
    limits = torch.finfo(torch.float32)

    if (
        type(temperature) not in (int, float)
        or not 0 <= temperature <= limits.max
        or 0 < temperature < limits.tiny
    ):
        raise ValueError("Invalid or unsupported temperature")

    if (
        type(top_p) not in (int, float)
        or not 0 < top_p <= 1
    ):
        raise ValueError("Invalid top-p")

    if (
        type(min_p) not in (int, float)
        or not 0 <= min_p <= 1
    ):
        raise ValueError("Invalid min-p")

    if (
        type(eta) not in (int, float)
        or not 0 <= eta <= 1
    ):
        raise ValueError("Invalid eta")    
    
    if (
        type(typical_p) not in (int, float)
        or not 0 < typical_p <= 1
    ):
        raise ValueError("Invalid typical-p")

    if (
        type(frequency_penalty) not in (int, float)
        or not 0 <= frequency_penalty <= limits.max
    ):
        raise ValueError("Invalid frequency penalty")

    if (
        type(presence_penalty) not in (int, float)
        or not 0 <= presence_penalty <= limits.max
    ):
        raise ValueError("Invalid presence penalty")

    if dynamic_temperature_min is not None:

        if (
            type(dynamic_temperature_min) not in (int, float)
            or not limits.tiny <= dynamic_temperature_min <= temperature
        ):
            raise ValueError("Invalid dynamic temperature minimum")
    
    if top_k is not None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("Invalid top-k")

    if (
        type(repetition_penalty) not in (int, float)
        or not 1 <= repetition_penalty <= limits.max
    ):
        raise ValueError("Invalid repetition penalty")

    if type(repetition_window) is not int or repetition_window < 1:
        raise ValueError("Invalid repetition window")

    if type(eos_id) is not int or eos_id < 0:
        raise ValueError("Invalid EOS token ID")

    if vocab_size is not None:

        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("Invalid vocabulary size")

        if top_k is not None and top_k > vocab_size:
            raise ValueError("Invalid top-k")

        if eos_id >= vocab_size:
            raise ValueError("Invalid EOS token ID")

    if no_repeat_ngram_size is not None:
        if type(no_repeat_ngram_size) is not int or no_repeat_ngram_size < 0:
            raise ValueError("Invalid no-repeat ngram size")
        if vocab_size is not None and no_repeat_ngram_size > vocab_size:
            raise ValueError("no_repeat_ngram_size cannot exceed vocab_size")

    if logit_bias is not None:
        if not isinstance(logit_bias, dict):
            raise ValueError("logit_bias must be a dict mapping token_id -> bias")
        for token_id, bias in logit_bias.items():
            if type(token_id) is not int or token_id < 0:
                raise ValueError("logit_bias keys must be non-negative integers")
            if vocab_size is not None and token_id >= vocab_size:
                raise ValueError(f"logit_bias token_id {token_id} exceeds vocab_size")
            if type(bias) not in (int, float) or not -100 <= bias <= 100:
                raise ValueError("logit_bias values must be numbers in [-100, 100]")

    if banned_tokens is not None:
        if not isinstance(banned_tokens, (list, set, tuple)):
            raise ValueError("banned_tokens must be a list, set, or tuple")
        for token_id in banned_tokens:
            if type(token_id) is not int or token_id < 0:
                raise ValueError("banned_tokens must contain non-negative integers")
            if vocab_size is not None and token_id >= vocab_size:
                raise ValueError(f"banned token_id {token_id} exceeds vocab_size")

    if allowed_tokens is not None:
        if not isinstance(allowed_tokens, (list, set, tuple)):
            raise ValueError("allowed_tokens must be a list, set, or tuple")
        if len(allowed_tokens) == 0:
            raise ValueError("allowed_tokens cannot be empty")
        for token_id in allowed_tokens:
            if type(token_id) is not int or token_id < 0:
                raise ValueError("allowed_tokens must contain non-negative integers")
            if vocab_size is not None and token_id >= vocab_size:
                raise ValueError(f"allowed token_id {token_id} exceeds vocab_size")

    if type(eos_logit_bias) not in (int, float) or not -100 <= eos_logit_bias <= 100:
        raise ValueError("eos_logit_bias must be a number in [-100, 100]")

def apply_min_p(probabilities, min_p):

    threshold = probabilities.max() * min_p

    probabilities = probabilities.masked_fill(
        probabilities < threshold,
        0.0
    )

    return probabilities / probabilities.sum()


def apply_eta(probabilities, eta):

    positive = probabilities[probabilities > 0].double()

    entropy = -(positive * positive.log()).sum()

    threshold = min(
        eta,
        math.sqrt(eta) * math.exp(-entropy.item()),
        probabilities.max().item()
    )

    probabilities = probabilities.masked_fill(
        probabilities < threshold,
        0.0
    )

    return probabilities / probabilities.sum()


def apply_typical(probabilities, typical_p):

    positive_ids = torch.where(probabilities > 0)[0]

    positive = probabilities[positive_ids].double()

    surprise = -positive.log()

    entropy = (positive * surprise).sum()

    distance = (surprise - entropy).abs()

    order = torch.argsort(distance, stable=True)

    sorted_ids = positive_ids[order]

    sorted_probs = positive[order]

    cumulative = torch.cumsum(sorted_probs, dim=0)

    keep = (cumulative - sorted_probs) < typical_p

    keep[0] = True

    filtered = torch.zeros_like(probabilities)

    retained_ids = sorted_ids[keep]

    filtered[retained_ids] = probabilities[retained_ids]

    return filtered / filtered.sum()


def apply_frequency_penalty(
    scores,
    recent_ids,
    frequency_penalty,
    repetition_window=64,
    eos_id=0,
):

    scores = scores.clone()

    counts = Counter(
        recent_ids[-repetition_window:]
    )

    counts.pop(eos_id, None)

    limits = torch.finfo(torch.float32)

    for token_id, count in counts.items():

        if not torch.isfinite(scores[token_id]):
            continue

        adjusted = (
            scores[token_id].item()
            - frequency_penalty * count
        )

        if not -limits.max <= adjusted <= limits.max:
            raise ValueError(
                "Frequency penalty caused numerical overflow"
            )

        scores[token_id] = adjusted

    return scores


def apply_presence_penalty(
    scores,
    recent_ids,
    presence_penalty,
    repetition_window=64,
    eos_id=0,
):

    scores = scores.clone()

    seen_ids = set(
        recent_ids[-repetition_window:]
    )

    seen_ids.discard(eos_id)

    limits = torch.finfo(torch.float32)

    for token_id in seen_ids:

        if not torch.isfinite(scores[token_id]):
            continue

        adjusted = (
            scores[token_id].item()
            - presence_penalty
        )

        if not -limits.max <= adjusted <= limits.max:
            raise ValueError(
                "Presence penalty caused numerical overflow"
            )

        scores[token_id] = adjusted

    return scores


def resolve_dynamic_temperature(
    scores,
    temperature,
    dynamic_temperature_min,
):

    eligible_count = torch.isfinite(scores).sum().item()

    if eligible_count == 0:
        raise ValueError("No eligible tokens")

    if eligible_count == 1:
        return dynamic_temperature_min

    probabilities = torch.softmax(
        scores.double(),
        dim=0
    )

    positive = probabilities[probabilities > 0]

    entropy = -(positive * positive.log()).sum()

    normalized_entropy = (
        entropy.item() / math.log(eligible_count)
    )

    normalized_entropy = max(
        0.0, min(1.0, normalized_entropy)
    )

    effective_temperature = (
        dynamic_temperature_min
        + (temperature - dynamic_temperature_min)
        * normalized_entropy
    )

    return effective_temperature


def sample_next(
    logits,
    rng,
    temperature=0.85,
    top_k=None,
    top_p=0.92,
    repetition_penalty=1.0,
    recent_ids=(),
    repetition_window=64,
    eos_id=0,
    min_p=0.0,
    eta=0.0,
    typical_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    dynamic_temperature_min=None,
    suppress_eos=False,
    no_repeat_ngram_size=0,
    logit_bias=None,
    banned_tokens=None,
    allowed_tokens=None,
    eos_logit_bias=0.0,
    epsilon=0.0,
    strict_eos_mask=False,
    forced_id=None,
    diagnostics=None,
    diagnostic_top_k=5,
):
    

    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("Expected nonempty one-dimensional logits")

    vocab_size = logits.numel()

    validate_sampling_settings(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
        eos_id=eos_id,
        vocab_size=vocab_size,
        min_p=min_p,
        eta=eta,    
        typical_p=typical_p,
        frequency_penalty=frequency_penalty,  
        presence_penalty=presence_penalty,
        dynamic_temperature_min=dynamic_temperature_min,  
        no_repeat_ngram_size=no_repeat_ngram_size,
        logit_bias=logit_bias,
        banned_tokens=banned_tokens,
        allowed_tokens=allowed_tokens,
        eos_logit_bias=eos_logit_bias,
    )

    if type(epsilon) not in (int, float) or not 0 <= epsilon <= 1:
        raise ValueError("Invalid epsilon cutoff")
    if type(diagnostic_top_k) is not int or not 1 <= diagnostic_top_k <= 32:
        raise ValueError("Invalid diagnostic top-k")
    if type(suppress_eos) is not bool:
        raise ValueError("Invalid EOS suppression setting")

    for token_id in recent_ids:
        if type(token_id) is not int or not 0 <= token_id < vocab_size:
            raise ValueError("Invalid history token ID")


    scores = logits.detach().float().clone()

    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("Invalid logits")

    if (torch.isfinite(logits) & ~torch.isfinite(scores)).any():
        raise ValueError("Logits overflowed during FP32 conversion")

    eligible = torch.isfinite(scores)

    if not eligible.any():
        raise ConstraintError("No eligible tokens")

    if repetition_penalty > 1:

        seen_ids = set(recent_ids[-repetition_window:])
        seen_ids.discard(eos_id)

        for token_id in seen_ids:

            if not eligible[token_id]:
                continue

            if scores[token_id] >= 0:
                scores[token_id] /= repetition_penalty
            else:
                scores[token_id] *= repetition_penalty


    if not torch.isfinite(scores[eligible]).all():
        raise ValueError("Repetition penalty caused numerical overflow")

    if frequency_penalty > 0:

        scores = apply_frequency_penalty(
            scores,
            recent_ids,
            frequency_penalty,
            repetition_window,
            eos_id
        )

    if presence_penalty > 0:

        scores = apply_presence_penalty(
            scores,
            recent_ids,
            presence_penalty,
            repetition_window,
            eos_id
        )

    if no_repeat_ngram_size > 0:
        scores = apply_no_repeat_ngram(
            scores,
            recent_ids,
            no_repeat_ngram_size,
            eos_id
        )

    # Apply logit bias
    if logit_bias:
        for token_id, bias in logit_bias.items():
            if 0 <= token_id < scores.numel() and torch.isfinite(scores[token_id]):
                scores[token_id] += bias

    # Ban tokens
    if banned_tokens:
        for token_id in banned_tokens:
            if 0 <= token_id < scores.numel():
                scores[token_id] = -float("inf")

    # Allow only specific tokens
    if allowed_tokens:
        allowed_mask = torch.zeros_like(scores, dtype=torch.bool)
        for token_id in allowed_tokens:
            if 0 <= token_id < scores.numel():
                allowed_mask[token_id] = True
        scores = scores.masked_fill(~allowed_mask, -float("inf"))

    # Apply EOS logit bias
    if eos_logit_bias != 0.0:
        if 0 <= eos_id < scores.numel() and torch.isfinite(scores[eos_id]):
            scores[eos_id] += eos_logit_bias

    if suppress_eos:

        if type(eos_id) is not int or not 0 <= eos_id < scores.numel():
            raise ValueError("Invalid EOS token ID")

        eligible_count = torch.isfinite(scores).sum().item()

        if strict_eos_mask or eligible_count > 1:

            scores = scores.clone()

            scores[eos_id] = -float("inf")


    if forced_id is not None:
        if type(forced_id) is not int or not 0 <= forced_id < vocab_size or not torch.isfinite(scores[forced_id]):
            raise ConstraintError("Forced token violates the active constraints")
        forced_score = scores[forced_id].clone()
        scores.fill_(-torch.inf)
        scores[forced_id] = forced_score

    if not torch.isfinite(scores).any():
        raise ConstraintError("No tokens satisfy the active constraints")
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("Logit controls caused numerical overflow")

    if temperature == 0:
        selected = torch.argmax(scores).item()
        if diagnostics is not None:
            probabilities = torch.zeros_like(scores)
            probabilities[selected] = 1
            describe_distribution(diagnostics, logits, scores, probabilities, selected, temperature, diagnostic_top_k)
        return selected

    if dynamic_temperature_min is not None:

        temperature = resolve_dynamic_temperature(
            scores,
            temperature,
            dynamic_temperature_min
        )

    centered = scores.double() - scores.max().double()

    scaled = (centered / temperature).float()

    probabilities = torch.softmax(scaled, dim=0)

    if not torch.isfinite(probabilities).all():
        raise ValueError("Invalid sampling probabilities")

    candidate_ids = torch.arange(
        vocab_size,
        device=scores.device
    )

    if epsilon > 0:
        keep = probabilities >= epsilon
        keep[torch.argmax(probabilities)] = True
        probabilities = probabilities.masked_fill(~keep, 0)
        probabilities /= probabilities.sum()

    if eta > 0:
        probabilities = apply_eta(probabilities, eta)

    if min_p > 0:
        probabilities = apply_min_p(probabilities, min_p)

    if typical_p < 1.0:
        probabilities = apply_typical(probabilities, typical_p)

    if top_k is not None:

        probabilities, candidate_ids = torch.topk(
            probabilities,
            k=top_k
        )

        probabilities = probabilities / probabilities.sum()


    if top_p < 1:

        probabilities, order = torch.sort(
            probabilities,
            descending=True
        )

        candidate_ids = candidate_ids[order]

        cumulative = torch.cumsum(probabilities, dim=0)

        keep = (cumulative - probabilities) < top_p

        probabilities = probabilities[keep]
        candidate_ids = candidate_ids[keep]

        probabilities = probabilities / probabilities.sum()

    

    if (
        probabilities.numel() == 0
        or not torch.isfinite(probabilities).all()
        or probabilities.sum() <= 0
    ):
        raise ValueError("No valid sampling candidates")

 

    choice = torch.multinomial(
        probabilities,
        num_samples=1,
        generator=rng
    ).item()

    selected = candidate_ids[choice].item()
    if diagnostics is not None:
        dense = torch.zeros_like(scores)
        dense[candidate_ids] = probabilities
        describe_distribution(diagnostics, logits, scores, dense, selected, temperature, diagnostic_top_k)
    return selected


def describe_distribution(output, logits, scores, probabilities, selected, temperature, top_k=5):
    def describe(values, probs):
        ids = probs.argsort(descending=True, stable=True)
        positive = probs > 0
        entropy = -(probs[positive] * probs[positive].log()).sum().item()
        return {
            "selected_probability": probs[selected].item(),
            "selected_log_probability": probs[selected].log().item() if probs[selected] > 0 else None,
            "selected_rank": int((ids == selected).nonzero()[0]) + 1,
            "entropy_nats": entropy,
            "support_size": int(positive.sum()),
            "top": [{"id": int(i), "logit": float(values[i]), "probability": float(probs[i])}
                    for i in ids[:top_k] if probs[i] > 0],
        }

    output.update(raw=describe(logits, logits.float().softmax(0)),
                  sampling=describe(scores, probabilities), selected_id=selected,
                  effective_temperature=temperature, masked_count=int((~scores.isfinite()).sum()))


def apply_no_repeat_ngram(scores, generated_ids, ngram_size, eos_id=0):
    if ngram_size < 1 or len(generated_ids) < ngram_size:
        return scores
    prefix_len = ngram_size - 1
    prefix = tuple(generated_ids[-prefix_len:]) if prefix_len else ()
    banned = {generated_ids[i + prefix_len] for i in range(len(generated_ids) - prefix_len)
              if tuple(generated_ids[i:i + prefix_len]) == prefix}
    banned.discard(eos_id)
    if banned:
        scores = scores.clone()
        scores[list(banned)] = -torch.inf
    return scores


if __name__ == "__main__":

    logits = torch.tensor([0.0, 3.0, 2.0, 1.0])

    rng = torch.Generator().manual_seed(42)

    greedy_id = sample_next(
        logits, rng, temperature=0
    )

    top_k_id = sample_next(
        logits, rng, top_k=1
    )

    penalized_id = sample_next(
        logits,
        rng,
        temperature=0,
        repetition_penalty=2.0,
        recent_ids=[1]
    )

    assert greedy_id == 1
    assert top_k_id == 1
    assert penalized_id == 2

    print("Greedy ID:", greedy_id)
    print("Top-k ID:", top_k_id)
    print("Penalized ID:", penalized_id)
    print("All three sampling checks passed")

    invalid_cases = [
        {
            "top_k": 1.5
        },
        {
            "temperature": 1e-46
        },
        {
            "repetition_penalty": 2.0,
            "recent_ids": [-1]
        },
        {
            "repetition_window": 0
        },
        {
            "eos_id": 100
        }
    ]

    for settings in invalid_cases:

        try:
            sample_next(logits, rng, **settings)

        except ValueError as error:
            print("Expected error:", error)

        else:
            raise AssertionError(
                f"Invalid settings accepted: {settings}"
            )

    print("Parameter validation tests passed")


    extreme_logits = torch.tensor([
        float("-inf"),
        -1e38,
        -2e38
    ])

    try:
        sample_next(
            extreme_logits,
            rng,
            temperature=0,
            repetition_penalty=100,
            recent_ids=[1, 2]
        )

    except ValueError as error:
        print("Expected error:", error)

    else:
        raise AssertionError("Numerical overflow was accepted")

    print("Overflow protection test passed")


    masked_logits = torch.tensor([
        float("-inf"),
        3.0,
        2.0
    ])

    result = sample_next(
        masked_logits,
        rng,
        temperature=0
    )

    assert result == 1

    print("Excluded token protection test passed")


    result = sample_next(
        masked_logits,
        rng,
        temperature=1e-20
    )

    assert result == 1

    print("Stable temperature scaling test passed")

    print("All sampler safety tests passed")
