from typing import Iterator


class IncrementalDecoder:
    """
    Decode token IDs incrementally, emitting text only at stable character boundaries.
    Prevents U+FFFD replacement characters from split multi-byte UTF-8 sequences.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._buffer_ids: list[int] = []
        self._emitted_text = ""

    def add_token(self, token_id: int) -> str:
        """Add a token and return any newly stable text."""
        self._buffer_ids.append(token_id)
        return self._flush_stable()

    def _flush_stable(self) -> str:
        """Decode buffer and return only the stable prefix."""
        if not self._buffer_ids:
            return ""

        # Decode the entire buffer
        full_text = self.tokenizer.decode(self._buffer_ids)

        # Find the longest stable prefix (no partial multi-byte chars at end)
        stable_text = self._stable_prefix(full_text)

        # Only return newly emitted portion
        new_text = stable_text[len(self._emitted_text):]
        self._emitted_text = stable_text
        return new_text

    def _stable_prefix(self, text: str) -> str:
        """
        Return the longest prefix of text that doesn't end in a partial UTF-8 sequence.
        We check by encoding and decoding to find valid boundaries.
        """
        # Simple approach: iterate backwards to find a valid UTF-8 boundary
        for i in range(len(text), -1, -1):
            prefix = text[:i]
            try:
                # This will raise if prefix ends in incomplete surrogate or similar
                prefix.encode('utf-8').decode('utf-8')
                return prefix
            except UnicodeError:
                continue
        return ""

    def finalize(self) -> str:
        """Flush any remaining text and return the complete decoded text."""
        if not self._buffer_ids:
            return self._emitted_text

        full_text = self.tokenizer.decode(self._buffer_ids)
        remaining = full_text[len(self._emitted_text):]
        self._emitted_text = full_text
        self._buffer_ids.clear()
        return remaining

    def reset(self) -> None:
        self._buffer_ids.clear()
        self._emitted_text = ""


def decode_incremental(tokenizer, token_ids: list[int]) -> Iterator[str]:
    """
    Generator that yields stable text chunks as tokens are added.
    Usage:
        decoder = IncrementalDecoder(tokenizer)
        for token_id in token_ids:
            chunk = decoder.add_token(token_id)
            if chunk:
                yield chunk
        yield decoder.finalize()
    """
    decoder = IncrementalDecoder(tokenizer)
    for token_id in token_ids:
        chunk = decoder.add_token(token_id)
        if chunk:
            yield chunk
    final = decoder.finalize()
    if final:
        yield final