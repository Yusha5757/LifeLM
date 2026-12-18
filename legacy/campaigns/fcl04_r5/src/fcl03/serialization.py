"""Canonical User:/Assistant: serialization shared by training and inference.

Rules (verified against the frozen 16k ByteLevel BPE tokenizer):

* a completed turn is rendered as ``User: <text>`` or ``Assistant: <text>``;
* completed turns are joined with a single ``\\n``;
* the current prompt ends with ``Assistant:`` and no trailing space;
* the supervised answer is rendered with exactly one leading space and is
  appended to the prompt; EOS (id 0) is appended once by the packer, never
  stored inside history;
* the answer boundary is derived from full-string tokenization.  A separate
  prompt-only tokenization must be an exact token prefix of the full string or
  preparation fails loudly.  Adjacent-fragment tokenization is never assumed.

This module has no dependency on the training engine and is used by data
preparation, evaluation and the local chat script.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"

_WS = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


class SerializationError(ValueError):
    pass


def clean_message(text: str) -> str:
    """Conservative whitespace cleanup that preserves wording and grammar."""
    if text is None:
        raise SerializationError("message is None")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    fenced = False
    lines = []
    for line in text.split("\n"):
        marker = line.lstrip().startswith("```")
        lines.append(line.rstrip() if fenced else _WS.sub(" ", line).rstrip())
        if marker:
            fenced = not fenced
    text = "\n".join(lines)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def render_turn(role: str, text: str) -> str:
    if role == ROLE_USER:
        return f"User: {text}"
    if role == ROLE_ASSISTANT:
        return f"Assistant: {text}"
    raise SerializationError(f"unknown role: {role}")


@dataclass(frozen=True)
class EncodedExample:
    input_ids: list[int]
    answer_start: int
    prompt_text: str
    answer_text: str

    @property
    def answer_ids(self) -> list[int]:
        return self.input_ids[self.answer_start:-1]

    @property
    def eos_id(self) -> int:
        return self.input_ids[-1]

    @property
    def prompt_ids(self) -> list[int]:
        return self.input_ids[:self.answer_start]


def build_prompt_text(completed_turns: list[tuple[str, str]], user_text: str) -> str:
    lines = [render_turn(role, text) for role, text in completed_turns]
    lines.append(f"User: {user_text}")
    lines.append("Assistant:")
    return "\n".join(lines)


def encode_at_boundary(tokenizer, prompt_text: str, answer_text: str) -> tuple[list[int], int]:
    """Tokenize the full string and locate the answer boundary by token prefix.

    Returns (full_ids, answer_start).  Raises SerializationError when the
    prompt-only tokenization is not an exact prefix of the full tokenization.
    """
    if not prompt_text.startswith("User: ") or not prompt_text.endswith("\nAssistant:"):
        raise SerializationError("prompt must end with 'Assistant:'")
    full_text = prompt_text + " " + answer_text
    prompt_ids = tokenizer.encode(prompt_text).ids
    full_ids = tokenizer.encode(full_text).ids
    if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
        raise SerializationError(
            "answer boundary is not token-prefix stable for this prompt/answer"
        )
    # The decoded full string must round-trip the text we intended to train on,
    # otherwise offsets and supervision would silently disagree.
    if not prompt_ids or tokenizer.decode(prompt_ids) != prompt_text or 0 in full_ids:
        raise SerializationError("prompt does not round-trip or contains an embedded EOS")
    if tokenizer.decode(full_ids) != full_text:
        raise SerializationError("full-string tokenization does not round-trip")
    return full_ids, len(prompt_ids)


def encode_example(
    tokenizer,
    completed_turns: list[tuple[str, str]],
    user_text: str,
    answer_text: str,
    max_sequence_tokens: int,
    eos_id: int = 0,
) -> EncodedExample:
    prompt_text = build_prompt_text(completed_turns, user_text)
    answer_text = clean_message(answer_text)
    if not answer_text:
        raise SerializationError("empty answer")
    full_ids, answer_start = encode_at_boundary(tokenizer, prompt_text, answer_text)
    ids = full_ids + [eos_id]
    if len(ids) > max_sequence_tokens:
        raise SerializationError("sequence exceeds the configured maximum")
    if ids.count(eos_id) != 1 or ids[-1] != eos_id:
        raise SerializationError("exactly one trailing EOS is required")
    return EncodedExample(ids, answer_start, prompt_text, " " + answer_text)


def encode_completion_prompt(tokenizer, completed_turns: list[tuple[str, str]], user_text: str) -> list[int]:
    prompt_text = build_prompt_text(completed_turns, user_text)
    return tokenizer.encode(prompt_text).ids


def decode_answer(tokenizer, token_ids: list[int]) -> str:
    """Decode generated answer tokens; the leading space is preserved."""
    return tokenizer.decode([int(t) for t in token_ids])


def example_from_turns(
    tokenizer,
    turns: list[tuple[str, str]],
    max_sequence_tokens: int,
    history_max_turns: int,
    eos_id: int = 0,
) -> list[EncodedExample]:
    """Expand one conversation into one supervised example per assistant turn.

    Every completed prior turn is canonical text; no EOS marker is embedded in
    history.  Only the target assistant turn is supervised.
    """
    cleaned: list[tuple[str, str]] = []
    for role, text in turns:
        text = clean_message(text)
        if text:
            cleaned.append((role, text))
    out: list[EncodedExample] = []
    for index, (role, text) in enumerate(cleaned):
        if role != ROLE_ASSISTANT:
            continue
        if index == 0:
            continue
        previous = cleaned[:index]
        user_index = None
        for j in range(len(previous) - 1, -1, -1):
            if previous[j][0] == ROLE_USER:
                user_index = j
                break
        if user_index is None:
            continue
        user_text = previous[user_index][1]
        history = previous[:user_index]
        if history_max_turns > 0:
            history = history[-history_max_turns:]
        try:
            out.append(encode_example(
                tokenizer, history, user_text, text, max_sequence_tokens, eos_id
            ))
        except SerializationError:
            continue
    return out
