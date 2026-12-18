from pathlib import Path
from time import perf_counter

from lifelm_v02_week_3.inference.load_model import load_assets
from lifelm_v02_week_3.inference.context import encode_prompt
from lifelm_v02_week_3.inference.engine import (
    generate_text,
    LENGTH_PROFILES
)


def main():

    checkpoint_path = (
        Path.home()
        / "Downloads/LIFE_LM TRAINING"
        / "KAGGLE_FINAL_Training_for_real_this_Time"
        / "FINAL_KAGGLE_TRAINING_11hr"
        / "best_model.pt"
    )

    tokenizer_path = (
        Path(__file__).resolve().parents[1]
        / "data/bpe_16k/tokenizer.json"
    )

    model, tokenizer, config, eos_id = load_assets(
        checkpoint_path,
        tokenizer_path
    )

    question = "What is gradient descent?"

    max_tokens = LENGTH_PROFILES["default"]

    print("Checkpoint:", checkpoint_path)
    print("Checkpoint step: 41851")
    print("Temperature: 0.85")
    print("Top-k: None")
    print("Top-p: 0.92")
    print("Repetition penalty: 1.0")
    print("Repetition detection: Enabled")
    print("Explicit stop sequences: Disabled")
    print("Maximum new tokens:", max_tokens)
    print("Seed: 42")

    for mode in ["raw", "qa", "chat"]:

        prompt, prompt_ids = encode_prompt(
            question,
            tokenizer,
            context_length=config["context_length"],
            max_new_tokens=max_tokens,
            mode=mode
        )

        print("\n" + "=" * 50)
        print("Mode:", mode)
        print("Prompt:", prompt)
        print("Prompt tokens:", len(prompt_ids))
        print("Generating...", flush=True)

        start = perf_counter()

        text, generated_ids, reason = generate_text(
            model,
            prompt_ids,
            tokenizer,
            context_length=config["context_length"],
            eos_id=eos_id,
            max_new_tokens=max_tokens,
            temperature=0.85,
            top_k=None,
            top_p=0.92,
            repetition_penalty=1.0,
            seed=42
        )

        elapsed = perf_counter() - start

        print("Response:", text)
        print("Generated IDs:", generated_ids)
        print("Generated tokens:", len(generated_ids))
        print("Stop reason:", reason)
        print("Generation seconds:", round(elapsed, 2))


if __name__ == "__main__":
    main()