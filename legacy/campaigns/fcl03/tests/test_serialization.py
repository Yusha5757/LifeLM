import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tokenizers import Tokenizer  # noqa: E402
from fcl03.serialization import (  # noqa: E402
    SerializationError, build_prompt_text, decode_answer, encode_at_boundary, encode_example,
    render_turn,
)


class SerializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file(str(ROOT / "prepared_data/tokenizer.json"))

    def test_canonical_example_roundtrip_and_boundary(self):
        history = [("user", "What is overfitting?"),
                   ("assistant", "It means memorizing training data.")]
        encoded = encode_example(self.tokenizer, history, "How do I avoid it?", "Use more data.", 256)
        self.assertEqual(encoded.input_ids[-1], 0)
        self.assertEqual(encoded.input_ids.count(0), 1)
        self.assertEqual(self.tokenizer.decode(encoded.input_ids[:-1]), encoded.prompt_text + " " + "Use more data.")
        self.assertEqual(encoded.answer_start, len(self.tokenizer.encode(encoded.prompt_text).ids))
        self.assertTrue(encoded.answer_ids[0] != 0)

    def test_prompt_is_exact_token_prefix(self):
        prompt = build_prompt_text([], "Say hello.")
        full, boundary = encode_at_boundary(self.tokenizer, prompt, "Hello there.")
        self.assertEqual(full[:boundary], self.tokenizer.encode(prompt).ids)
        self.assertEqual(self.tokenizer.decode(full), prompt + " Hello there.")

    def test_prompt_must_end_with_assistant(self):
        with self.assertRaises(SerializationError):
            encode_at_boundary(self.tokenizer, "User: hi", "hello")

    def test_single_eos_enforced(self):
        with self.assertRaises(SerializationError):
            encode_example(self.tokenizer, [], "hi", "hello", 4)

    def test_history_mask_never_includes_prompt(self):
        history = [("user", "A"), ("assistant", "B")]
        encoded = encode_example(self.tokenizer, history, "C", "D", 128)
        prompt_len = len(encoded.prompt_ids)
        self.assertEqual(encoded.answer_start, prompt_len)
        self.assertTrue(all(t != 0 for t in encoded.answer_ids[:-1]))
        self.assertEqual(encoded.answer_ids[-1], self.tokenizer.encode(" D").ids[-1])


if __name__ == "__main__":
    unittest.main()
