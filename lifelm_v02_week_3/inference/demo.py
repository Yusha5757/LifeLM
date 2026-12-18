
from pathlib import Path

from lifelm_v02_week_3.inference.load_model import load_assets
from lifelm_v02_week_3.inference.engine import generate_ids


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

    prompt = "Machine Learning is"
    prompt_ids = tokenizer.encode(prompt).ids

    generated_ids, reason = generate_ids(
        model=model,
        prompt_ids=prompt_ids,
        context_length=config["context_length"],
        eos_id=eos_id,
        max_new_tokens=50,
        temperature=0.85,
        top_k=None,
        top_p=0.92,
        repetition_penalty=1.1,
        seed=42,
        use_optimized=True,
    )

    print("Prompt:", prompt)
    print("Generated IDs:", generated_ids)
    print("Generated tokens:", len(generated_ids))
    print("Continuation:", tokenizer.decode(generated_ids))
    print("Full text:", tokenizer.decode(prompt_ids + generated_ids))
    print("Stop reason:", reason)


if __name__ == "__main__":
    main()
