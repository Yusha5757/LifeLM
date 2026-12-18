
import json
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import URLError

params = {
    "dataset": "AI-MO/PolyUniMath",
    "config": "default",
    "split": "train",
    "offset": 100000,
    "length": 100
}

url = "https://datasets-server.huggingface.co/rows?" + urlencode(params)

try:
    with urlopen(url, timeout=30) as response:
        data = json.load(response)
except (URLError, TimeoutError, ValueError) as error:
    print("Dataset preview request failed:", error)
    raise SystemExit(1)

seen = set()
selected = 0

for item in data["rows"]:
    row = item["row"]

    if row.get("lang") != "en":
        continue

    if not row.get("problem") or not row.get("solution"):
        continue

    if row.get("doc_id") in seen:
        continue

    seen.add(row["doc_id"])

    print("\nDOCUMENT:", selected + 1)
    print("University score:", row["score_university"])
    print("Topic:", row["math_type"])
    print("PROBLEM:", row["problem"][:500])
    print("SOLUTION:", row["solution"][:700])

    selected += 1

    if selected == 3:
        break

print("\nSelected documents:", selected)
