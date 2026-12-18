def format_prompt(
        user_text,
        mode="qa",
        examples=(),
        evidence=()
    ):

    if not user_text.strip():
        raise ValueError("Prompt cannot be empty")

    if mode == "raw":
        return user_text

    elif mode == "qa":
        return f"Question: {user_text}\nAnswer:"

    elif mode == "chat":
        return f"User: {user_text}\nAssistant:"

    if mode == "definition":
        return f"{user_text.strip()} is"

    if mode == "worked_solution":
        return f"Problem: {user_text.strip()}\n\nSolution:"

    if mode == "few_shot":

        if not isinstance(examples, (list, tuple)) or not examples:
            raise ValueError("Few-shot mode requires examples")

        sections = []

        for example in examples:

            if not isinstance(example, (list, tuple)) or len(example) != 2:
                raise ValueError("Expected a question-answer pair")

            question, answer = example

            if (
                not isinstance(question, str)
                or not isinstance(answer, str)
                or not question.strip()
                or not answer.strip()
            ):
                raise ValueError("Invalid few-shot example")

            sections.append(
                f"Question: {question.strip()}\n"
                f"Answer: {answer.strip()}"
            )

        sections.append(
            f"Question: {user_text.strip()}\nAnswer:"
        )

        return "\n\n".join(sections)

    if mode == "grounded":

        if not isinstance(evidence, (list, tuple)) or not evidence:
            raise ValueError("Grounded mode requires evidence")

        sections = []

        for index, passage in enumerate(evidence, start=1):

            if not isinstance(passage, str) or not passage.strip():
                raise ValueError("Invalid evidence passage")

            sections.append(
                f"[{index}] {passage.strip()}"
            )

        evidence_text = "\n\n".join(sections)

        return (
            f"Evidence:\n{evidence_text}\n\n"
            f"Question: {user_text.strip()}\n"
            "Answer:"
        )

    else:
        raise ValueError("Unknown prompt mode")


def adapt_prompt(user_text):

    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("Invalid user text")

    text = user_text.strip()

    definition_subjects = (
        "machine learning",
        "gradient descent",
        "a tensor"
    )

    if text.casefold().startswith("what is ") and text.endswith("?"):

        subject = text[len("what is "):-1].strip()

        if subject.casefold() in definition_subjects:
            return subject, "definition"

    if text.casefold().startswith("calculate "):
        return text, "worked_solution"

    return text, "qa"

if __name__ == "__main__":

    question = "What is gradient descent?"

    assert format_prompt(question, "raw") == question

    assert format_prompt(question, "qa") == (
        "Question: What is gradient descent?\nAnswer:"
    )

    assert format_prompt(question, "chat") == (
        "User: What is gradient descent?\nAssistant:"
    )

    print("Prompt formatting tests passed")