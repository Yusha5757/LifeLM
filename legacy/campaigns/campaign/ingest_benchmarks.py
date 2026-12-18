"""Normalize publisher data to the explicit offline scorer protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import zipfile
import zlib

from .assets import sha
from .store import atomic, json_bytes, write_json


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def import_datasets(source, out, local_arc=None):
    out.mkdir(parents=True, exist_ok=True)
    def save(name, rows, sources, source_url, license_name, attribution, split, revision=None, license_text=None):
        payload = b"".join(json_bytes(r) for r in rows)
        source_hashes = {p.name: sha(p) for p in sources}
        path = out / f"{name}.jsonl"
        atomic(path, payload)
        write_json(out / f"{name}.json", {"source": source_url, "attribution": attribution,
                   "source_sha256": source_hashes, "license": license_name, "split": split,
                   "revision": revision or "sha256:" + next(iter(source_hashes.values())),
                   "sha256": sha(path), "normalization": "Selected publisher evaluation split fields reserialized as JSONL"})
        if license_text:
            atomic(out / f"{name}.LICENSE.txt", license_text)

    lambada = source / "lambada"
    if lambada.is_file():
        def continuation():
            for index, row in enumerate(read_lines(lambada)):
                prompt, word = row["text"].rstrip().rsplit(" ", 1)
                yield {"id": f"lambada-{index}", "prompt": prompt, "continuation": " " + word}
        save("lambada", continuation(), [lambada],
             "https://huggingface.co/datasets/EleutherAI/lambada_openai", "MIT per EleutherAI dataset card",
             "Paperno et al., LAMBADA; OpenAI GPT-2 English test reformat; EleutherAI dataset card",
             "test", license_text=(source / "lambada_license").read_bytes())

    piqa, labels = source / "piqa", source / "piqa_labels"
    if piqa.is_file() and labels.is_file():
        rows = ({"id": f"piqa-{i}", "prompt": "Question: " + row["goal"] + "\nAnswer:",
                 "options": [" " + row["sol1"], " " + row["sol2"]], "answer": int(label)}
                for i, (row, label) in enumerate(zip(read_lines(piqa), labels.read_text().split(), strict=True)))
        save("piqa", rows, [piqa, labels], "https://yonatanbisk.com/piqa/data/", "AFL-3.0",
             "Yonatan Bisk and coauthors, PIQA. License https://opensource.org/license/afl-3-0-php", "validation")

    blimp = source / "blimp"
    if blimp.is_file():
        with zipfile.ZipFile(blimp) as z:
            def blimp_rows():
                for name in sorted(z.namelist()):
                    if name.startswith("blimp-master/data/") and name.endswith(".jsonl"):
                        for line in z.open(name):
                            row = json.loads(line)
                            yield {"id": f'{row["UID"]}-{row["pairID"]}', "prompt": "",
                                   "options": [row["sentence_good"], row["sentence_bad"]], "answer": 0,
                                   "paradigm": row["UID"], "category": row["linguistics_term"]}
            save("blimp", blimp_rows(), [blimp], "https://github.com/alexwarstadt/blimp", "CC-BY-4.0 per nyu-mll dataset card",
                 "Alex Warstadt and coauthors. https://huggingface.co/datasets/nyu-mll/blimp", "train",
                 revision=z.comment.decode("ascii"))
    gsm = source / "gsm8k"
    if gsm.is_file():
        rows = ({"id": f"gsm8k-{i}", "prompt": row["question"],
                 "answer": row["answer"].rsplit("####", 1)[1].strip().replace(",", "")}
                for i, row in enumerate(read_lines(gsm)))
        save("gsm8k", rows, [gsm], "https://github.com/openai/grade-school-math", "MIT",
             "OpenAI, Grade School Math 8K", "test", license_text=(source / "gsm8k_license").read_bytes())
    wiki = source / "wikitext2_test"
    if wiki.is_file():
        # WikiText-2 tokenized text is scored by document. Preserve line spaces and
        # <unk> markers, and qualify results as tokenized-release scores.
        docs = []
        current = []
        for line in wiki.read_text().splitlines(keepends=True):
            if re.fullmatch(r"\s*= [^=\n]+ =\s*", line) and any(x.strip() for x in current):
                docs.append("".join(current))
                current = []
            current.append(line)
        if any(x.strip() for x in current):
            docs.append("".join(current))
        save("wikitext", ({"id": f"wikitext2-{i}", "text": text, "variant": "WikiText-2 tokenized"}
                           for i, text in enumerate(docs)),
             [wiki], "https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2",
             "CC-BY-SA-3.0 / GFDL", "Stephen Merity and coauthors, WikiText-2 tokenized; English Wikipedia contributors. https://huggingface.co/datasets/Salesforce/wikitext",
             "test")

    if local_arc is not None:
        local_arc.mkdir(parents=True, exist_ok=True)
        archives = {"arc_easy": (3439951403, 223558), "arc_challenge": (3157251212, 127743)}
        for name, (crc, compressed_size) in archives.items():
            path = source / f"{name}_chunk"
            if not path.is_file():
                continue
            data = path.read_bytes()
            header = struct.unpack_from("<4s5H3I2H", data)
            at = 30 + header[-1] + header[-2]
            payload = zlib.decompress(data[at:at + compressed_size], -15)
            if zlib.crc32(payload) != crc:
                raise ValueError(f"Publisher ARC ZIP CRC failed for {name}")
            def arc_rows():
                for row in map(json.loads, payload.splitlines()):
                    question = row["question"]
                    choices = question["choices"]
                    yield {"id": row["id"], "prompt": "Question: " + question["stem"] + "\nAnswer:",
                           "options": [" " + option["text"] for option in choices],
                           "answer": [option["label"] for option in choices].index(row["answerKey"])}
            normal = local_arc / f"{name}.jsonl"
            atomic(normal, b"".join(json_bytes(r) for r in arc_rows()))
            write_json(local_arc / f"{name}.json", {"split": "test", "sha256": sha(normal),
                       "source": "https://s3-us-west-2.amazonaws.com/ai2-website/data/ARC-V1-Feb2018.zip",
                       "revision": "ARC-V1-Feb2018 publisher ZIP byte range, CRC verified",
                       "license": "Original archive restricts redistribution; local only",
                       "local_only": True, "publisher_member_sha256": hashlib.sha256(payload).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local-arc", type=Path)
    args = parser.parse_args()
    import_datasets(args.source, args.output, args.local_arc)
