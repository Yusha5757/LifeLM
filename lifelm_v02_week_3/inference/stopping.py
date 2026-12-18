import re


def repeated_ngram_rate(ids, n=4):
    count = len(ids) - n + 1
    if count <= 0:
        return None
    return 1 - len({tuple(ids[i:i + n]) for i in range(count)}) / count


def repeated_sentences(text):
    sentences = [" ".join(s.casefold().split()) for s in re.findall(r"[^.!?\n]+[.!?]", text)]
    counts = [sentences.count(s) for s in set(sentences) if len(s.split()) >= 3]
    return max(counts, default=0)


def detect_repetition(generated_ids, min_span=8, max_span=32, repeats=3):

    for span in range(min_span, max_span + 1):
        if len(generated_ids) >= span * repeats:
            if generated_ids[-span * repeats:] == generated_ids[-span:] * repeats:
                return True

    return False


def detect_stop_sequence(generated_text, stop_sequences):

    earliest_index = None
    matched_stop = None

    for stop in stop_sequences:

        if not stop:
            raise ValueError("Stop sequence cannot be empty")

        index = generated_text.find(stop)

        if index != -1:

            if earliest_index is None or index < earliest_index:
                earliest_index = index
                matched_stop = stop

    if matched_stop is not None:
        return generated_text[:earliest_index], matched_stop

    return generated_text, None


def detect_short_repetition(generated_ids):

    for span in range(1, 8):

        repeats = 5 if span == 1 else 4

        required = span * repeats

        if len(generated_ids) < required:
            continue

        pattern = generated_ids[-span:]

        tail = generated_ids[-required:]

        if tail == pattern * repeats:
            return True

    return False

def detect_sentence_boundary(generated_text):

    text = generated_text.rstrip()

    if not text:
        return False

    return (
        text.endswith((".", "!", "?"))
        and any(char.isalnum() for char in text[:-1])
    )


def detect_generation_stop(
    generated_text,
    stop_sequences=(),
    role_stopping=False
):

    if role_stopping:

        match = re.search(
            r"(?:\A|\r?\n)[ \t]*(?:User|Assistant|Question):",
            generated_text,
            flags=re.IGNORECASE
        )

        if match is not None:

            stop_sequences = tuple(stop_sequences) + (
                match.group(),
            )

    return detect_stop_sequence(
        generated_text,
        stop_sequences
    )

if __name__ == "__main__":

    normal = list(range(24))
    repeated = list(range(8)) * 3

    assert detect_repetition(normal) == False
    assert detect_repetition(repeated) == True

    print("Repetition detection tests passed")

    
    text = "Gradient descent minimizes loss.\nUser: Hello"

    result, matched = detect_stop_sequence(
        text,
        ["\nUser:", "\nQuestion:"]
    )

    assert result == "Gradient descent minimizes loss."
    assert matched == "\nUser:"

    assert detect_stop_sequence(
        "Machine learning",
        ["\nUser:"]
    ) == ("Machine learning", None)

    assert detect_stop_sequence(
        "Answer.\nUser: Hello\nQuestion: Next",
        ["\nQuestion:", "\nUser:"]
    ) == ("Answer.", "\nUser:")

    print("Stop sequence tests passed")