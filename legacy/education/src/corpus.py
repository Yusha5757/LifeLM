from pathlib import Path
import re

LIFE_OS_ROOT = Path(r"C:\Users\Yusha\Documents\Life OS")

math_folder = LIFE_OS_ROOT / "Math"
ml_folder = LIFE_OS_ROOT / "Machine Learning"



math_sources = [
    math_folder / "Linear Algebra",
    math_folder / "Multivariable Calculus",
]



ml_sources = [
    ml_folder / "Google ML Crash Course",
    ml_folder / "Intermediate Machine Learning",
    ml_folder / "Kaggle Intro to Machine Learning",
    ml_folder / "Kaggle Learn Pandas",
    ml_folder / "Scikit-Learn Learning",
]


selected_files = []


for folder in math_sources + ml_sources:
    selected_files += list(folder.rglob("*.md"))


# print("Selected training notes:", len(selected_files))

# print("\nFirst 10 selected files:")

# for file in selected_files[:10]:
#     print(file.relative_to(LIFE_OS_ROOT))

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "corpus_manifest.md"
)

RAW_CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "life_os_corpus_raw.txt"
)
CLEAN_CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "life_os_corpus_clean.txt"
)

def clean_note(text):
    lines = text.splitlines()

    cleaned_lines = []
    inside_yaml = False

    for line_number, line in enumerate(lines):

        if line_number == 0 and line.strip() == "---":
            inside_yaml = True
            continue

        if inside_yaml:
            if line.strip() == "---":
                inside_yaml = False

            continue

        stripped_line = line.strip()

        if (
        stripped_line.startswith("http://")
        or stripped_line.startswith("https://")
        ):
            continue

        if (
            stripped_line.startswith("**Source:**")
            and (
                "http://" in stripped_line
                or "https://" in stripped_line
            )
        ):
         continue

        lower_line = stripped_line.lower()

        if (
            "http" in lower_line
            and (
                "official lesson:" in lower_line
                or "official session page:" in lower_line
                or "recitation video:" in lower_line
                or "lecture video:" in lower_line
                or "public quiz page:" in lower_line
                or "official quiz:" in lower_line
                or lower_line.startswith("- video:")
            )
        ):
            continue

        if stripped_line.startswith("![[") and stripped_line.endswith("]]"):
            continue

        if (
            stripped_line.startswith("[[")
            or stripped_line.startswith("- [[")
            or stripped_line.startswith("* [[")
        ) and stripped_line.endswith("]]"):
            continue

        line = re.sub(
           r"\[([^\]]+)\]\(https?://[^)]+\)",
           r"\1",
           line
        )

        stripped_line = line.strip()

        if (
            stripped_line.startswith("- http://")
            or stripped_line.startswith("- https://")
        ):
            continue

        if r"C:\Users\Yusha\Documents\Life OS\scikit-learn-mooc" in line:
         continue

        line = re.sub(
    r"\[\[[^|\]]+\|([^\]]+)\]\]",
    r"\1",
    line
)
        line = re.sub(
                r"\[\[([^\]]+)\]\]",
                r"\1",
                line
                )


        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


raw_texts = []
cleaned_texts = []


for file in selected_files:
    text = file.read_text(encoding="utf-8")

    raw_texts.append(text)

    cleaned_text = clean_note(text)
    cleaned_texts.append(cleaned_text)


raw_corpus = "\n\n".join(raw_texts)
clean_corpus = "\n\n".join(cleaned_texts)


RAW_CORPUS_PATH.write_text(
    raw_corpus,
    encoding="utf-8"
)

CLEAN_CORPUS_PATH.write_text(
    clean_corpus,
    encoding="utf-8"
)


print("\nRaw characters:", len(raw_corpus))
print("Clean characters:", len(clean_corpus))

print("\nRaw saved to:", RAW_CORPUS_PATH)
print("Clean saved to:", CLEAN_CORPUS_PATH)
print("\nRemaining junk checks:")
print("https links:", clean_corpus.count("https://"))
print("Obsidian links:", clean_corpus.count("[["))
print("Windows paths:", clean_corpus.count("C:\\"))
print("\nSample remaining HTTPS lines:")

count = 0

for line in clean_corpus.splitlines():
    if "https://" in line:
        print(line[:200])

print("\nSample remaining Obsidian-link lines:")

count = 0

for line in clean_corpus.splitlines():
    if "[[" in line:
        print(line[:200])
        count += 1

        if count == 10:
            break


print("\nSample remaining Windows-path lines:")

count = 0

for line in clean_corpus.splitlines():
    if "C:\\" in line:
        print(line[:200])
        count += 1

        if count == 10:
            break

sample_size = 500

middle = len(clean_corpus) // 2

print("\n--- BEGINNING SAMPLE ---")
print(clean_corpus[:sample_size])

print("\n--- MIDDLE SAMPLE ---")
print(clean_corpus[middle:middle + sample_size])

print("\n--- END SAMPLE ---")
print(clean_corpus[-sample_size:])

manifest_lines = [
    "# LifeLM Corpus Manifest",
    "",
    "## Corpus Statistics",
    f"- Selected Markdown files: {len(selected_files)}",
    f"- Raw characters: {len(raw_corpus)}",
    f"- Clean characters: {len(clean_corpus)}",
    "",
    "## Included Sources",
    "- Math / Linear Algebra",
    "- Math / Multivariable Calculus",
    "- Google ML Crash Course",
    "- Kaggle Intro to Machine Learning",
    "- Intermediate Machine Learning",
    "- Kaggle Learn Pandas",
    "- Scikit-Learn Learning",
    "",
    "## Excluded Content",
    "- Weekly tests",
    "- Retention/test reports",
    "- Project-management notes",
    "- Personal/non-technical Life OS content",
    "- YAML frontmatter",
    "- Resource-only URLs",
    "- Obsidian navigation syntax",
    "- Local repository/file paths",
    "",
    "## Included Files",
]

for file in selected_files:
    relative_path = file.relative_to(LIFE_OS_ROOT)
    manifest_lines.append(f"- `{relative_path}`")

manifest_text = "\n".join(manifest_lines)

MANIFEST_PATH.write_text(
    manifest_text,
    encoding="utf-8"
)

print("\nCorpus manifest created!")
print("Saved to:", MANIFEST_PATH)

total_chars = len(clean_corpus)

train_end = int(total_chars * 0.8)
validation_end = int(total_chars * 0.9)

train_text = clean_corpus[:train_end]
validation_text = clean_corpus[train_end:validation_end]
test_text = clean_corpus[validation_end:]
print("\nData split:")
print("Train characters:", len(train_text))
print("Validation characters:", len(validation_text))
print("Test characters:", len(test_text))