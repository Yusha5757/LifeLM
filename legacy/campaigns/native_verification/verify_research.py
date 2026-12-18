"""Small real-model research and final application smoke tests."""
import json
from pathlib import Path
from threading import Event

import torch

from lifelm_v02_week_3.inference.app import create_app
from lifelm_v02_week_3.inference.research import ManualTokens, open_tokenizer_lab


HERE = Path(__file__).resolve().parent


def main():
    session = create_app({"max_new_tokens": 12, "collect_token_ids": True})
    lab = open_tokenizer_lab()
    encoded = lab.encode("User: What does regularization do?\nAssistant:")
    ids = encoded["ids"]
    opts = dict(ids=ids, layers=[0, 15], heads=[0, 2], positions=[0, len(ids) - 1], lens_layers=[0, 15], top_k=5)
    normal = session.research("transformer", **opts)
    assert normal["logit_lens"][-1]["top"] == normal["top"]
    assert all(abs(sum(row["probabilities"]) - 1) < 1e-6 for row in normal["attention"])
    assert all(not any(row["probabilities"][row["position"] + 1:]) for row in normal["attention"])
    with session._local_model() as (model, _, _, _, _), torch.inference_mode():
        baseline = model(torch.tensor([ids]), last_token_only=True, use_precomputed_rope=True)[0, -1]
        assert all(abs(float(baseline[item["id"]]) - item["logit"]) < 1e-5 for item in normal["top"])
    masked = session.research("transformer", **opts, masked_heads=[(0, 0)])
    ablated = session.research("transformer", **(opts | {"layers": [0], "lens_layers": [0]}), skip_blocks=[15])
    assert masked["top"] != normal["top"] and ablated["top"] != normal["top"]
    cancel = Event()
    cancel.set()
    try:
        session.research("transformer", ids=ids, cancellation=cancel, masked_heads=[(0, 0)])
    except InterruptedError:
        pass
    else:
        raise AssertionError("Cancelled research call completed")
    assert session.research("transformer", **opts) == normal
    manual = ManualTokens(tuple(ids)).append(normal["top"][0]["id"], 16384)
    next_step = session.research("manual_tokens", branch=manual)
    assert next_step["externally_selected"] == list(manual.selected_ids)
    embeddings = session.research("embeddings", token_id=ids[-1], compare_id=ids[-2], neighbors=4)
    params = session.research("parameters", names=["final_norm.weight"])
    loss = session.research("loss", ids=ids)
    assert params["parameter_count"] == 99631744
    assert loss["target_ids"] == ids[1:] and loss["perplexity"] > 0

    streamed = ""
    for event in session.stream_input("Hello!"):
        if event["event"] == "final":
            final = event["result"]
        else:
            streamed = streamed[:event["replace_from"]] + event["text"]
    assert streamed == final["text"] and final["success"] and len(session.conversation) == 1
    followup = session.process_input("Can you say more?")
    assert followup["success"] and len(session.conversation) == 2
    assert len(followup["record"]["prompt_ids"]) > len(final["record"]["prompt_ids"])
    session.process_input("/reset")
    assert len(session.conversation) == 0
    second = create_app({"max_new_tokens": 12, "seed": 7})
    cancelled = session.process_input("Hello!", on_event=lambda _: session.cancel_generation())
    assert cancelled["reason"] == "cancelled" and len(session.conversation) == len(second.conversation) == 0
    assert second.process_input("Hello!")["record"]["seed"] == 7
    session.update_config({"prompt_mode": "grounded"})
    grounded = session.process_input("What is gradient descent?")
    direct = session.process_input("/lookup What is gradient descent?")
    assert grounded["provenance"] == "evidence_grounded_native"
    assert grounded["verification"]["status"] == "unverified_synthesis"
    assert direct["provenance"] == "source_excerpts" and direct["result"]["excerpts"]
    assert session.process_input("Volnora Observatory Zzyzx")["error_code"] == "MISSING_EVIDENCE"
    math_check = session.verify_answer("math", "15% of 600", "90")
    assert math_check["status"] == "verified" and session.verify_answer("math", "1+1", "3")["status"] == "mismatch"
    retry_app = create_app({"prompt_mode": "raw", "quality_retry": True, "max_new_tokens": 24})
    retry = retry_app.process_input("The difference between training loss and validation loss is")
    assert len(retry["selection"]["attempts"]) == 2 and retry["selection"]["retry_reason"]
    assert retry["selection"]["model_steps"] <= 48
    comparison = session.compare_embeddings(ids[-1], "fcl03_s075")
    assert comparison["cosine"] is not None
    results = {"tokenizer": {"example": encoded, "special": lab.special_tokens(), "merge_page": lab.merges(limit=3)},
               "baseline": normal, "masked": masked, "ablated": ablated, "restored": True, "cancelled_research": True,
               "manual": next_step, "embedding": embeddings, "cross_checkpoint_embedding": comparison,
               "parameters": params, "loss": loss, "stream": final, "followup": followup,
               "cancelled_generation": cancelled, "grounded": grounded, "direct": direct, "math_check": math_check,
               "quality_retry": retry}
    (HERE / "research_results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
