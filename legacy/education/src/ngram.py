from pathlib import Path
import random
import math

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "life_os_corpus_clean.txt"
)


clean_corpus = CLEAN_CORPUS_PATH.read_text(encoding="utf-8")

total_chars = len(clean_corpus)
train_end = int(total_chars * 0.8)

train_text = clean_corpus[:train_end]

validation_end = int(total_chars * 0.9)

validation_text = clean_corpus[train_end:validation_end]

print("Validation characters:", len(validation_text))



print("Training characters:", len(train_text))

unigram_counts = {}

for char in train_text:
    unigram_counts[char] = unigram_counts.get(char, 0) + 1

print("Unique training characters:", len(unigram_counts))
print("Count of 'a':", unigram_counts.get("a", 0))
print("Total counted characters:", sum(unigram_counts.values()))

unigram_probs = {}

for char, count in unigram_counts.items():
    unigram_probs[char] = count / len(train_text)

print("Probability of 'a':", unigram_probs["a"])
print("Sum of all probabilities:", sum(unigram_probs.values()))

generated_chars = random.choices(
    list(unigram_probs.keys()),
    weights=list(unigram_probs.values()),
    k=200
)

generated_text = "".join(generated_chars)

print("\nGenerated unigram text:")
print(generated_text)

vocab = set(clean_corpus)
vocab_size = len(vocab)

total_nll = 0

for char in validation_text:
    count = unigram_counts.get(char, 0)

    probability = (count + 1) / (
        len(train_text) + vocab_size
    )

    total_nll += -math.log(probability)

average_nll = total_nll / len(validation_text)

print("Validation NLL:", average_nll)

perplexity = math.exp(average_nll)

print("Validation perplexity:", perplexity)

bigram_counts = {}

for i in range(len(train_text) - 1):
    current_char = train_text[i]
    next_char = train_text[i + 1]

    if current_char not in bigram_counts:
        bigram_counts[current_char] = {}

    bigram_counts[current_char][next_char] = (
        bigram_counts[current_char].get(next_char, 0) + 1
    )

print("Characters with outgoing bigrams:", len(bigram_counts))

print("What follows 'q':", bigram_counts.get("q", {}))
print("What follows 'a':", bigram_counts.get("a", {}))

bigram_probs = {}

for current_char, next_counts in bigram_counts.items():
    total_after_current = sum(next_counts.values())

    bigram_probs[current_char] = {}

    for next_char, count in next_counts.items():
        bigram_probs[current_char][next_char] = (
            count / total_after_current
        )

print("P(u | q):", bigram_probs["q"].get("u", 0))
print("Sum of probabilities after q:", sum(bigram_probs["q"].values()))

def generate_bigram(start_char, length=200):
    current_char = start_char
    generated_chars = [current_char]

    for _ in range(length - 1):
        next_chars = list(bigram_probs[current_char].keys())
        probabilities = list(bigram_probs[current_char].values())

        next_char = random.choices(
            next_chars,
            weights=probabilities,
            k=1
        )[0]

        generated_chars.append(next_char)
        current_char = next_char

    return "".join(generated_chars)


bigram_text = generate_bigram("m", 200)

print("\nGenerated bigram text:")
print(bigram_text)

bigram_total_nll = 0

for i in range(len(validation_text) - 1):
    current_char = validation_text[i]
    next_char = validation_text[i + 1]

    next_counts = bigram_counts.get(current_char, {})

    pair_count = next_counts.get(next_char, 0)
    total_after_current = sum(next_counts.values())

    probability = (pair_count + 1) / (
        total_after_current + vocab_size
    )

    bigram_total_nll += -math.log(probability)

bigram_average_nll = bigram_total_nll / (len(validation_text) - 1)

bigram_perplexity = math.exp(bigram_average_nll)

print("Bigram NLL:", bigram_average_nll)
print("Bigram Perplexity:", bigram_perplexity)