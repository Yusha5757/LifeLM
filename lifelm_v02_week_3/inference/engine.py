import time
from dataclasses import dataclass
import torch
from lifelm_v02_week_3.transformer import PreallocatedKVCache
from lifelm_v02_week_3.inference.sampling import (
    sample_next,
    validate_sampling_settings
)
from lifelm_v02_week_3.inference.stopping import (
    detect_repetition,
    repeated_ngram_rate,
    repeated_sentences,
    detect_short_repetition,
    detect_sentence_boundary,
    detect_generation_stop,
)

LENGTH_PROFILES = {
    "short": 48,
    "default": 96,
    "extended": 160
}

@dataclass(frozen=True)
class AdaptiveRepetition:
    base: float = 1.12
    maximum: float = 1.45
    increment: float = 0.05
    window: int = 32
    threshold: float = 0.20
    interval: int = 8
    relax: bool = False

    def __post_init__(self):
        if (not 1 <= self.base <= self.maximum <= 2 or not 0 < self.increment <= 1
            or type(self.window) is not int or not 8 <= self.window <= 256
            or not 0 < self.threshold <= 1 or type(self.interval) is not int or not 1 <= self.interval <= 64
            or type(self.relax) is not bool):
            raise ValueError("Invalid adaptive repetition settings")

    def adjust(self, penalty, ids):
        if len(ids) < 8 or len(ids) % self.interval:
            return penalty, None
        rate = repeated_ngram_rate(ids[-self.window:])
        if rate >= self.threshold:
            return min(self.maximum, penalty + self.increment), rate
        if self.relax:
            return max(self.base, penalty - self.increment), rate
        return penalty, rate


def generate_ids(
    model,
    prompt_ids,
    context_length=2048,
    eos_id=0,
    max_new_tokens=256,
    temperature=0.85,
    top_k=None,
    top_p=0.92,
    repetition_penalty=1.0,
    repetition_window=64,
    seed=42,
    device="cpu",
    tokenizer=None,
    stop_sequences=(),
    vocab_size=None,
    allow_prompt_eos=False,
    min_p=0.0,
    eta=0.0,
    typical_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    dynamic_temperature_min=None,
    short_cycle_detection=False,
    initial_eos_suppression=False,
    soft_stop_tokens=None,
    role_stopping=False,
    use_optimized=False,
    timings=None,
    on_token=None,
    no_repeat_ngram_size=0,
    repetition_scope="generated",
    repetition_guard=True,
    repetition_threshold=3,
    sentence_repetition_threshold=0,
    adaptive=None,
    eos_stopping=True,
    min_new_tokens=0,
    stop_token_ids=(),
    logit_bias=None,
    banned_tokens=None,
    allowed_tokens=None,
    eos_logit_bias=0.0,
    epsilon=0.0,
    forced_ids=(),
    answer_options=(),
    kv_cache_enabled=None,
    cancellation=None,
    time_limit=60.0,
    diagnostics=None,
    diagnostic_steps=0,
    diagnostic_top_k=5,
):

    if timings is not None:
        timings["prefill_seconds"] = None
        timings["first_token_at"] = None
    
    if type(context_length) is not int or not 1 <= context_length <= 2048:
        raise ValueError("Invalid context length")

    if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 2048:
        raise ValueError("Invalid generation budget")
    if type(time_limit) not in (int, float) or not 0 <= time_limit <= 60:
        raise ValueError("Invalid generation time limit")

    if type(seed) is not int or not -(2**63) <= seed <= 2**64 - 1:
        raise ValueError("Invalid seed")

    if type(short_cycle_detection) is not bool:
        raise ValueError("Invalid short-cycle detection setting")

    if type(initial_eos_suppression) is not bool:
        raise ValueError("Invalid initial EOS suppression setting")

    if initial_eos_suppression and tokenizer is None:
        raise ValueError("EOS suppression requires a tokenizer")

    if soft_stop_tokens is not None:

        if (
            type(soft_stop_tokens) is not int
            or not 1 <= soft_stop_tokens < max_new_tokens
        ):
            raise ValueError("Invalid soft stopping limit")

        if tokenizer is None:
            raise ValueError("Soft stopping requires a tokenizer")

    if type(role_stopping) is not bool:
        raise ValueError("Invalid role stopping setting")

    if role_stopping and tokenizer is None:
        raise ValueError("Role stopping requires a tokenizer")

    if type(use_optimized) is not bool:
        raise ValueError("use_optimized must be a boolean")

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
    )

    if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
        raise ValueError("Prompt must contain token IDs")

    for token_id in prompt_ids:

        if type(token_id) is not int or token_id < 0:
            raise ValueError("Invalid prompt token ID")

        if vocab_size is not None and token_id >= vocab_size:
            raise ValueError("Prompt token exceeds vocabulary")

    if type(allow_prompt_eos) is not bool:
        raise ValueError("Invalid prompt EOS policy")

    if not allow_prompt_eos and eos_id in prompt_ids:
        raise ValueError("Prompt contains a reserved EOS token")
    
    prompt_ids = list(prompt_ids)

    if len(prompt_ids) > context_length:
        raise ValueError("Prompt exceeds context length")

    if not isinstance(stop_sequences, (list, tuple)):
        raise ValueError("Invalid stop sequences")

    for stop in stop_sequences:
        if not isinstance(stop, str) or not stop:
            raise ValueError("Stop sequence must be a nonempty string")

    if stop_sequences and tokenizer is None:
        raise ValueError("Stop sequences require a tokenizer")

    
    generated_ids = []
    if kv_cache_enabled is None:
        kv_cache_enabled = use_optimized
    penalty = adaptive.base if adaptive else repetition_penalty
    deadline = time.perf_counter() + time_limit
    if diagnostics is not None:
        diagnostics.update(adjustments=[], externally_selected=[], steps=[], model_steps=0)
    if len(forced_ids) > max_new_tokens or any(len(option) + 1 > max_new_tokens for option in answer_options):
        raise ValueError("Constrained output exceeds generation budget")

    def interruption():
        if cancellation is not None and cancellation.is_set():
            return "cancelled"
        if time.perf_counter() >= deadline:
            return "time_limit"
        return None

    rng = torch.Generator(device=device).manual_seed(seed)

    prompt_length = len(prompt_ids)

    token_buffer = None

    kv_cache = None

    for step in range(max_new_tokens):
        step_started = time.perf_counter()
        if reason := interruption():
            return generated_ids, reason

        current_length = prompt_length + len(generated_ids)

        if current_length >= context_length:
            return generated_ids, "context_limit"

        if timings is not None and step == 0:
            prefill_started = time.perf_counter()

        with torch.inference_mode():

            if kv_cache_enabled and use_optimized:

                if current_length > model.config["context_length"]:
                    raise ValueError(
                        "Input exceeds Maximum Context Length"
                    )

                if kv_cache is None:

                    capacity = min(
                        context_length,
                        model.config["context_length"],
                        prompt_length + max_new_tokens
                    )

                    token_buffer = torch.empty(
                        (1, capacity),
                        dtype=torch.long,
                        device=device
                    )

                    token_buffer[:, :prompt_length] = torch.tensor(
                        [prompt_ids],
                        dtype=torch.long,
                        device=device
                    )

                    kv_cache = PreallocatedKVCache(
                        model,
                        batch_size=1,
                        capacity=capacity
                    )

                    input_ids = token_buffer[:, :prompt_length]

                else:

                    token_buffer[0, current_length - 1] = (
                        generated_ids[-1]
                    )

                    input_ids = token_buffer[
                        :, current_length - 1:current_length
                    ]

                logits, kv_cache = model(
                    input_ids,
                    last_token_only=True,
                    use_precomputed_rope=use_optimized,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            elif kv_cache_enabled:
                input_ids = torch.tensor([prompt_ids if kv_cache is None else generated_ids[-1:]],
                                         dtype=torch.long, device=device)
                logits, kv_cache = model(input_ids, use_cache=True, kv_cache=kv_cache)
            else:

                current_ids = list(prompt_ids) + generated_ids

                input_ids = torch.tensor(
                    [current_ids],
                    dtype=torch.long,
                    device=device
                )

                if use_optimized:
                    logits = model(input_ids, last_token_only=True, use_precomputed_rope=True)
                else:
                    logits = model(input_ids)

        if timings is not None and step == 0:
            timings["prefill_seconds"] = (
                time.perf_counter() - prefill_started
            )

        if diagnostics is not None:
            diagnostics["model_steps"] += 1
        if reason := interruption():
            return generated_ids, reason
        last_logits = logits[0, -1, :]

        suppress_eos = False

        if initial_eos_suppression and len(generated_ids) < 2:

            generated_text = tokenizer.decode(generated_ids)

            if not generated_text.strip():

                suppress_eos = True

        if adaptive is not None:
            adjusted, rate = adaptive.adjust(penalty, generated_ids)
            if adjusted != penalty and diagnostics is not None:
                diagnostics["adjustments"].append({"step": step, "from": penalty, "to": adjusted, "repeat4": rate})
            penalty = adjusted
        forced = forced_ids[step] if step < len(forced_ids) else None
        step_allowed = allowed_tokens
        if answer_options:
            prefix = tuple(generated_ids)
            choices = {option[step] if step < len(option) else eos_id
                       for option in answer_options if tuple(option[:step]) == prefix}
            if allowed_tokens is not None:
                choices.intersection_update(allowed_tokens)
            if not choices:
                from lifelm_v02_week_3.inference.sampling import ConstraintError
                raise ConstraintError("No enumerated answer can continue from this prefix")
            step_allowed = choices
        step_diagnostic = {} if diagnostics is not None and step < diagnostic_steps else None
        history = prompt_ids + generated_ids if repetition_scope == "full_context" else generated_ids

        next_id = sample_next(
            last_logits,
            rng,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=penalty,
            recent_ids=history,
            repetition_window=repetition_window,
            eos_id=eos_id,
            min_p=min_p,
            eta=eta,
            typical_p=typical_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            dynamic_temperature_min=dynamic_temperature_min,
            suppress_eos=suppress_eos or step < min_new_tokens,
            strict_eos_mask=step < min_new_tokens,
            logit_bias=logit_bias,
            banned_tokens=banned_tokens,
            allowed_tokens=step_allowed,
            eos_logit_bias=eos_logit_bias,
            epsilon=epsilon,
            forced_id=forced,
            diagnostics=step_diagnostic,
            diagnostic_top_k=diagnostic_top_k,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

        if step_diagnostic is not None:
            step_diagnostic.update(step=step, seconds=time.perf_counter() - step_started,
                                   repetition_penalty=penalty, frequency_penalty=frequency_penalty,
                                   presence_penalty=presence_penalty, forced=forced is not None)
            diagnostics["steps"].append(step_diagnostic)
        if timings is not None and step == 0:
            timings["first_token_at"] = time.perf_counter()
        if next_id == eos_id and eos_stopping:
            return generated_ids, "eos"

        generated_ids.append(next_id)
        if forced is not None and diagnostics is not None:
            diagnostics["externally_selected"].append(step)
        if on_token is not None:
            on_token(tuple(generated_ids))
        if reason := interruption():
            return generated_ids, reason

        if next_id in stop_token_ids:
            return generated_ids, "stop_token"
        if answer_options:
            continue
        if stop_sequences or role_stopping:
            generated_text = tokenizer.decode(generated_ids)
            _, matched_stop = detect_generation_stop(generated_text, stop_sequences, role_stopping=role_stopping)
            if matched_stop is not None:
                return generated_ids, "stop_sequence"

        if repetition_guard and (
            (short_cycle_detection and detect_short_repetition(generated_ids))
            or detect_repetition(generated_ids, repeats=repetition_threshold)
            or (sentence_repetition_threshold and
                repeated_sentences(tokenizer.decode(generated_ids)) >= sentence_repetition_threshold)
        ):
            return generated_ids, "repetition"

        if (
            soft_stop_tokens is not None
            and soft_stop_tokens <= len(generated_ids) < max_new_tokens
            and len(prompt_ids) + len(generated_ids) < context_length
        ):
            generated_text = tokenizer.decode(generated_ids)

            if detect_sentence_boundary(generated_text):
                return generated_ids, "sentence_boundary"

    return generated_ids, "max_tokens"

def generate_text(
    model,
    prompt_ids,
    tokenizer,
    stop_sequences=(),
    role_stopping=False,
    include_stop_text=False,
    **generation_options
):

    generated_ids, reason = generate_ids(
        model,
        prompt_ids,
        tokenizer=tokenizer,
        stop_sequences=stop_sequences,
        role_stopping=role_stopping,
        **generation_options
    )

    visible_ids = generated_ids[:-1] if reason == "stop_token" and not include_stop_text else generated_ids
    text = tokenizer.decode(visible_ids)
    if not include_stop_text:
        text, _ = detect_generation_stop(text, stop_sequences, role_stopping=role_stopping)

    return text, generated_ids, reason

if __name__ == "__main__":

    predictions = [2, 0, 3]
    calls = []

    def fake_model(input_ids):
        next_id = predictions[len(calls)]

        calls.append(input_ids.tolist()[0])

        logits = torch.zeros(1, input_ids.shape[1], 4)

        logits[0, -1, next_id] = 10.0

        return logits

    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1],
        temperature=0,
        max_new_tokens=5
    )

    assert result == [2]
    assert reason == "eos"
    assert calls == [[1], [1, 2]]

    print("Generated IDs:", result)
    print("Stop reason:", reason)
    print("Model inputs:", calls)
    print("EOS test passed")

    pattern = [1, 2, 3, 1, 3, 2, 1, 2]

    predictions = pattern * 3 + [0]
    calls.clear()

    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1],
        temperature=0,
        max_new_tokens=50
    )

    assert result == pattern * 3
    assert reason == "repetition"
    assert len(calls) == 24

    print("Generated IDs:", result)
    print("Stop reason:", reason)
    print("Model calls:", len(calls))
    print("Repetition stopping test passed")

    class FakeTokenizer:
        def decode(self, ids):
            pieces = {
                1: "Answer.",
                2: "\nUs",
                3: "er: Hello"
            }

            return "".join(pieces[token_id] for token_id in ids)


    predictions = [1, 2, 3, 0]
    calls.clear()

    text, result, reason = generate_text(
        fake_model,
        prompt_ids=[1],
        tokenizer=FakeTokenizer(),
        stop_sequences=["\nUser:"],
        temperature=0,
        max_new_tokens=50
    )

    assert text == "Answer."
    assert result == [1, 2, 3]
    assert reason == "stop_sequence"
    assert len(calls) == 3

    print("Cleaned text:", text)
    print("Stop reason:", reason)
    print("Model calls:", len(calls))
    print("Stop sequence integration test passed")

    predictions = [1, 2, 3]
    calls.clear()

    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1],
        temperature=0,
        max_new_tokens=2
    )

    assert result == [1, 2]
    assert reason == "max_tokens"
    assert len(calls) == 2

    print("Maximum length test passed")


    predictions = [2, 0, 3]
    calls.clear()

    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1],
        temperature=0,
        max_new_tokens=LENGTH_PROFILES["short"]
    )

    assert result == [2]
    assert reason == "eos"
    assert len(calls) == 2

    print("Natural stopping test passed")

    invalid_requests = [
        {"temperature": -1},
        {"top_k": 1.5},
        {"top_k": 5, "vocab_size": 4},
        {"top_p": 0},
        {"repetition_window": 0},
        {"seed": 1.5},
        {"stop_sequences": [""]}
    ]

    calls.clear()

    for settings in invalid_requests:

        try:
            generate_ids(
                fake_model,
                prompt_ids=[1],
                max_new_tokens=0,
                **settings
            )

        except ValueError as error:
            print("Expected error:", error)

        else:
            raise AssertionError(
                f"Invalid request accepted: {settings}"
            )

    assert len(calls) == 0

    print("Request validation tests passed")
    print("Model calls:", len(calls))


    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1],
        max_new_tokens=0
    )

    assert result == []
    assert reason == "max_tokens"
    assert len(calls) == 0

    print("Valid zero-budget test passed")

    calls.clear()

    try:
        generate_ids(
            fake_model,
            prompt_ids=[1, 0, 2],
            max_new_tokens=0
        )

    except ValueError as error:
        print("Expected error:", error)

    else:
        raise AssertionError("Prompt EOS was accepted")

    assert len(calls) == 0

    print("Reserved EOS rejection test passed")


    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1, 0, 2],
        max_new_tokens=0,
        allow_prompt_eos=True
    )

    assert result == []
    assert reason == "max_tokens"
    assert len(calls) == 0

    print("Explicit prompt EOS permission test passed")


    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1, 2],
        context_length=2,
        max_new_tokens=1
    )

    assert result == []
    assert reason == "context_limit"
    assert len(calls) == 0

    print("Full context stopping test passed")


    result, reason = generate_ids(
        fake_model,
        prompt_ids=[1, 2],
        context_length=2,
        max_new_tokens=0
    )

    assert result == []
    assert reason == "max_tokens"
    assert len(calls) == 0

    print("Zero-budget precedence test passed")