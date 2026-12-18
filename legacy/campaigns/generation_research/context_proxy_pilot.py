"""Test entity binding in the retained Session 2 8192-position PI model."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from lifelm_campaign_v2 import data, evaluation, learning
from lifelm_posttrain_v1 import checkpoint
from lifelm_posttrain_v1.data import load_tokenizer
from lifelm_session2 import curriculum


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "LIFE_LM TRAINING/SESSION_2_FINAL_OUTPUT/lifelm_autonomous_session2"
CANDIDATE = CAMPAIGN / "candidates/context-8k-lora/native.pt"
CANDIDATE_SHA = "92e345a1634ee128dd03a2fbb34670cecf78cb636fbb46cfb1f60c9ed100b3e8"
CONTEXT = 8192


def controls():
    for row in curriculum.evaluation("confirmation", CONTEXT):
        if row.key.startswith("s2-confirmation-15313-long-select-"):
            yield replace(row, key="control-" + row.key)


def authored_cross():
    background = curriculum.long_pair("audit", 94049, CONTEXT, .23, False)[0]
    filler = tuple(row for row in background.evidence if not row.startswith(
        ("Approved dispatch note.", "An obsolete worksheet")))
    for assignment, marks in enumerate((('cedar', 'quartz'), ('quartz', 'cedar'))):
        passages = list(filler)
        passages.insert(34, f"Approved dispatch note. The crate for Middale has mark {marks[0]}.")
        passages.insert(43, "An obsolete worksheet uses the mark comet for the crate for Welsbury.")
        passages.insert(151, f"Approved dispatch note. The crate for Redwell has mark {marks[1]}.")
        for query, name in enumerate(("Middale", "Redwell")):
            question = (f"After the inventory, read the approved dispatch note. "
                        f"What mark does it give for the crate for {name}? If absent, say unknown.")
            yield data.Example("cross", "grounded", f"cross-{assignment}-{query}", question,
                               marks[query], None, marks[query], "words", tuple(passages))


def novel_layout():
    rng = random.Random(521104)
    locations = ("West yard", "North entrance", "Old staircase", "Service deck", "Loading road", "Annex")
    materials = ("paper bundles", "wax pots", "cable ties", "screws", "scrap cloth", "handles")
    names = ("Asha", "Imani", "Neil", "Pia", "Kim", "Dan", "Nadim", "Rick")
    passages = []
    for index in range(178):
        name, location, material = rng.choice(names), rng.choice(locations), rng.choice(materials)
        count = rng.randrange(12, 96)
        if index % 2:
            line = f"{name}'s handover lists {count} {material} on the upper shelf by the {location.lower()}. The repair staff moved the trolley to make room for a delivery."
        else:
            line = f"{location} maintenance: {name} counted {count} {material}. The storage room will be locked once the evening delivery leaves and the hall closes."
        passages.append(line)
    passages.insert(36, "Radio check, final schedule: For Marsh Point use channel tag amber. Keep this entry on the staffed shift.")
    passages.insert(139, "Radio check, final schedule: For Quarry Lodge use channel tag violet. Keep this entry on the staffed shift.")
    for query, (name, mark) in enumerate((("Marsh Point", "amber"), ("Quarry Lodge", "violet"))):
        question = f"Which channel tag should the shift use when calling {name}? Give only the tag."
        yield data.Example("memo", "grounded", f"memo-{query}", question, mark, None, mark, "words", tuple(passages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cpu")
    tokenizer = load_tokenizer(ROOT / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json")
    model = learning.Student(checkpoint.MODEL_CONFIG, CONTEXT, "pi").eval()
    model.load_state_dict(checkpoint.starting_weights(CANDIDATE, CANDIDATE_SHA, True), strict=True)
    prompt_cases = [data.encode(row, tokenizer, CONTEXT)
                    for source in (controls, authored_cross, novel_layout) for row in source()]
    assert len(prompt_cases) == 8
    assert all(6500 <= len(row.prompt) < 8000 for row in prompt_cases)
    decoder = evaluation.Decoder(model, device)
    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".jsonl").open("x") as journal:
        for row in prompt_cases:
            begin = perf_counter()
            text, stop = evaluation.generate(decoder, row.prompt, tokenizer, max_new=20)
            strict, content = evaluation.answer_matches(row.case, text)
            evidence = asdict(row.case)
            assert row.case.expected in " ".join(row.case.evidence)
            result = dict(case=evidence, response=text, stop=stop, exact=strict,
                          semantic_content=content, usable=strict and stop == "eos",
                          prompt_tokens=len(row.prompt), elapsed_s=perf_counter() - begin)
            results.append(result)
            print(row.case.key, row.case.expected, repr(text), stop, result["prompt_tokens"],
                  round(result["elapsed_s"], 1), flush=True)
            journal.write(json.dumps(result) + "\n")
            journal.flush()
    report = dict(checkpoint_sha256=CANDIDATE_SHA, context_length=CONTEXT, rope="pi",
                  threads=2, tokens_cap=20, device="cpu", torch=str(torch.__version__),
                  decode_fallbacks=decoder.fallbacks, rows=results)
    report["groups"] = {}
    for family in ("control", "cross", "memo"):
        items = [item for item in results if item["case"]["key"].startswith(family + "-")]
        report["groups"][family] = dict(usable=sum(item["usable"] for item in items), n=len(items),
                                         complete=all(item["usable"] for item in items))
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
