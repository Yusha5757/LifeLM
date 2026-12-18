import sys
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from lifelm_v02_week_3.transformer import PreallocatedKVCache
from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_v02_week_3.train_config import MODEL_CONFIG

from lifelm_v02_week_3.transformer import (
    build_rope_tables,
    apply_precomputed_rope,
    apply_rope
)

from unittest.mock import patch

from lifelm_v02_week_3.inference.rag import (
    prepare_rag_prompt
)

from lifelm_v02_week_3.inference.context import encode_prompt
from tokenizers import Tokenizer

from lifelm_v02_week_3.inference.retrieval import (
    retrieve_bm25
)
from lifelm_v02_week_3.inference.prompting import (
    format_prompt,
    adapt_prompt
)
import torch

from lifelm_v02_week_3.inference.stopping import (
    detect_short_repetition,
    detect_sentence_boundary,
    detect_generation_stop
)

from unittest.mock import patch
from lifelm_v02_week_3.inference.sampling import (
    sample_next,
    apply_min_p,
    apply_eta,
    apply_typical,
    apply_frequency_penalty,
    apply_presence_penalty,
    resolve_dynamic_temperature,
    
)

from lifelm_v02_week_3.inference.candidates import (
    generate_candidates,
    vote_integer_answers,
    extract_integer_answer,
    select_best_candidate
)

from lifelm_v02_week_3.inference.stopping import detect_stop_sequence
from lifelm_v02_week_3.inference.load_model import (
    verify_sha256,
    TOKENIZER_SHA256,
    resolve_tokenizer_path
)
from lifelm_v02_week_3.inference.engine import (
    generate_ids,
    generate_text
)

from lifelm_v02_week_3.inference.documents import (
    chunk_text,
    load_documents
)

from lifelm_v02_week_3.inference.quantization import (
    quantize_weights_per_channel,
    dequantize_weights_per_channel,
    quantize_linear_dynamic
)

from lifelm_v02_week_3.inference.quantization import (
    quantize_weights_per_channel,
    dequantize_weights_per_channel,
    quantize_linear_dynamic,
    quantize_model_dynamic,
    save_quantized_model,
    load_quantized_model
)

from pathlib import Path
from tempfile import TemporaryDirectory

from lifelm_v02_week_3.inference.cpu_runtime import (
    measure_generation
)

class TestInference(unittest.TestCase):

    def test_existing_sampler(self):

        subprocess.run(
            [
                sys.executable,
                "-m",
                "lifelm_v02_week_3.inference.sampling"
            ],
            check=True
        )

    def test_existing_engine(self):

        subprocess.run(
            [
                sys.executable,
                "-m",
                "lifelm_v02_week_3.inference.engine"
            ],
            check=True
        )

    def test_invalid_logits(self):

        rng = torch.Generator().manual_seed(42)

        invalid_logits = [
            torch.tensor([float("nan"), 1.0]),
            torch.tensor([float("inf"), 1.0]),
            torch.tensor([float("-inf"), float("-inf")])
        ]

        for logits in invalid_logits:

            with self.assertRaises(ValueError):
                sample_next(logits, rng)

    def test_seed_reproducibility(self):

        logits = torch.tensor([1.0, 2.0, 3.0])

        rng_a = torch.Generator().manual_seed(42)
        rng_b = torch.Generator().manual_seed(42)

        sequence_a = [
            sample_next(logits, rng_a)
            for _ in range(20)
        ]

        sequence_b = [
            sample_next(logits, rng_b)
            for _ in range(20)
        ]

        self.assertEqual(sequence_a, sequence_b)

    def test_earliest_stop(self):

        text = "Answer.\nUser: Hello\nQuestion: Why?"

        cleaned, matched = detect_stop_sequence(
            text,
            ["\nQuestion:", "\nUser:"]
        )

        self.assertEqual(cleaned, "Answer.")
        self.assertEqual(matched, "\nUser:")

    def test_overlapping_stops(self):

        cleaned, matched = detect_stop_sequence(
            "Answer. STOP!",
            ["TOP", "STOP"]
        )

        self.assertEqual(cleaned, "Answer. ")
        self.assertEqual(matched, "STOP")

    def test_tokenizer_roundtrip(self):

        tokenizer_path = resolve_tokenizer_path()

        verify_sha256(tokenizer_path, TOKENIZER_SHA256)

        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        examples = [
            "Machine Learning",
            "Hello, world!",
            "Hello\n\nWorld",
            "你好",
            "Hello 🌍"
        ]

        for text in examples:

            ids = tokenizer.encode(text).ids
            decoded = tokenizer.decode(ids)

            self.assertEqual(decoded, text)

        eos_ids = tokenizer.encode("<|endoftext|>").ids

        self.assertEqual(eos_ids, [0])

    def test_min_p_distribution(self):

        probabilities = torch.tensor(
            [0.50, 0.30, 0.15, 0.05]
        )

        result = apply_min_p(probabilities, 0.4)

        expected = torch.tensor(
            [0.625, 0.375, 0.0, 0.0]
        )

        torch.testing.assert_close(result, expected)


    def test_min_p_sampling(self):

        rng = torch.Generator().manual_seed(42)

        logits = torch.log(
            torch.tensor([0.05, 0.50, 0.30, 0.15])
        )

        for _ in range(100):

            token_id = sample_next(
                logits,
                rng,
                temperature=1.0,
                top_p=1.0,
                min_p=0.4
            )

            self.assertIn(token_id, [1, 2])


    def test_min_p_engine(self):

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids.tolist())

            return torch.log(
                torch.tensor([[[0.05, 0.50, 0.30, 0.15]]])
            )

        with self.assertRaises(ValueError):

            generate_ids(
                fake_model,
                prompt_ids=[1],
                max_new_tokens=0,
                min_p=1.5
            )

        self.assertEqual(len(calls), 0)

        result, reason = generate_ids(
            fake_model,
            prompt_ids=[1],
            max_new_tokens=1,
            temperature=1.0,
            top_p=1.0,
            min_p=1.0,
            vocab_size=4
        )

        self.assertEqual(result, [1])
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 1)

    def test_eta_distribution(self):

        probabilities = torch.tensor(
            [0.50, 0.30, 0.15, 0.05]
        )

        result = apply_eta(probabilities, 0.2)

        expected = torch.tensor(
            [0.50, 0.30, 0.15, 0.0]
        ) / 0.95

        torch.testing.assert_close(result, expected)


    def test_eta_peaked_distribution(self):

        probabilities = torch.tensor(
            [0.90, 0.05, 0.03, 0.02]
        )

        result = apply_eta(probabilities, 0.2)

        expected = torch.tensor(
            [1.0, 0.0, 0.0, 0.0]
        )

        torch.testing.assert_close(result, expected)


    def test_eta_engine(self):

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids.tolist())

            return torch.log(
                torch.tensor([[[0.05, 0.90, 0.03, 0.02]]])
            )

        with self.assertRaises(ValueError):

            generate_ids(
                fake_model,
                prompt_ids=[1],
                max_new_tokens=0,
                eta=1.5
            )

        self.assertEqual(len(calls), 0)

        result, reason = generate_ids(
            fake_model,
            prompt_ids=[1],
            max_new_tokens=1,
            temperature=1.0,
            top_p=1.0,
            eta=0.2,
            vocab_size=4
        )

        self.assertEqual(result, [1])
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 1)

    def test_typical_distribution(self):

        probabilities = torch.tensor(
            [0.60, 0.25, 0.10, 0.05]
        )

        result = apply_typical(probabilities, 0.5)

        expected = torch.tensor(
            [0.60, 0.25, 0.0, 0.0]
        ) / 0.85

        torch.testing.assert_close(result, expected)


    def test_typical_masked_tokens(self):

        probabilities = torch.tensor(
            [0.0, 0.60, 0.25, 0.10, 0.05]
        )

        result = apply_typical(probabilities, 0.2)

        expected = torch.tensor(
            [0.0, 0.0, 1.0, 0.0, 0.0]
        )

        torch.testing.assert_close(result, expected)


    def test_typical_engine(self):

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids.tolist())

            return torch.log(
                torch.tensor([[[0.60, 0.25, 0.10, 0.05]]])
            )

        with self.assertRaises(ValueError):

            generate_ids(
                fake_model,
                prompt_ids=[1],
                max_new_tokens=0,
                typical_p=1.5
            )

        self.assertEqual(len(calls), 0)

        result, reason = generate_ids(
            fake_model,
            prompt_ids=[1],
            max_new_tokens=1,
            temperature=1.0,
            top_p=1.0,
            typical_p=0.2,
            vocab_size=4
        )

        self.assertEqual(result, [1])
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 1)

    def test_frequency_penalty_scores(self):

        scores = torch.tensor(
            [0.0, 3.0, 2.5, 1.0]
        )

        result = apply_frequency_penalty(
            scores,
            recent_ids=[1, 1, 1, 2],
            frequency_penalty=0.5
        )

        expected = torch.tensor(
            [0.0, 1.5, 2.0, 1.0]
        )

        torch.testing.assert_close(result, expected)


    def test_frequency_penalty_safety(self):

        scores = torch.tensor(
            [2.0, 3.0, float("-inf")]
        )

        result = apply_frequency_penalty(
            scores,
            recent_ids=[0, 1, 1, 2],
            frequency_penalty=0.5
        )

        expected = torch.tensor(
            [2.0, 2.0, float("-inf")]
        )

        torch.testing.assert_close(result, expected)

        with self.assertRaises(ValueError):

            sample_next(
                torch.tensor([0.0, -1e38]),
                torch.Generator().manual_seed(42),
                recent_ids=[1, 1],
                frequency_penalty=3e38
            )


    def test_frequency_penalty_engine(self):

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids.tolist())

            return torch.tensor(
                [[[0.0, 3.0, 2.5, 1.0]]]
            )

        with self.assertRaises(ValueError):

            generate_ids(
                fake_model,
                prompt_ids=[3],
                max_new_tokens=0,
                frequency_penalty=-1.0
            )

        self.assertEqual(len(calls), 0)

        result, reason = generate_ids(
            fake_model,
            prompt_ids=[3],
            max_new_tokens=2,
            temperature=0,
            frequency_penalty=1.0,
            vocab_size=4
        )

        self.assertEqual(result, [1, 2])
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 2)

    def test_presence_penalty_scores(self):

        scores = torch.tensor(
            [0.0, 3.0, 2.5, 1.0]
        )

        result = apply_presence_penalty(
            scores,
            recent_ids=[1, 1, 1, 2],
            presence_penalty=0.5
        )

        expected = torch.tensor(
            [0.0, 2.5, 2.0, 1.0]
        )

        torch.testing.assert_close(result, expected)


    def test_presence_penalty_safety(self):

        scores = torch.tensor(
            [2.0, 3.0, float("-inf")]
        )

        result = apply_presence_penalty(
            scores,
            recent_ids=[0, 1, 1, 2],
            presence_penalty=0.5
        )

        expected = torch.tensor(
            [2.0, 2.5, float("-inf")]
        )

        torch.testing.assert_close(result, expected)

        with self.assertRaises(ValueError):

            sample_next(
                torch.tensor([0.0, -2e38]),
                torch.Generator().manual_seed(42),
                recent_ids=[1],
                presence_penalty=3e38
            )


    def test_presence_penalty_engine(self):

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids.tolist())

            return torch.tensor(
                [[[0.0, 3.0, 2.5, 1.0]]]
            )

        with self.assertRaises(ValueError):

            generate_ids(
                fake_model,
                prompt_ids=[3],
                max_new_tokens=0,
                presence_penalty=-1.0
            )

        self.assertEqual(len(calls), 0)

        result, reason = generate_ids(
            fake_model,
            prompt_ids=[3],
            max_new_tokens=4,
            temperature=0,
            presence_penalty=1.0,
            vocab_size=4
        )

        self.assertEqual(result, [1, 2, 1, 1])
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 4)

    def test_dynamic_temperature_uniform(self):

        scores = torch.tensor([1.0, 1.0, 1.0, 1.0])

        result = resolve_dynamic_temperature(
            scores,
            temperature=1.0,
            dynamic_temperature_min=0.5
        )

        self.assertAlmostEqual(result, 1.0, places=6)


    def test_dynamic_temperature_concentrated(self):

        scores = torch.log(
            torch.tensor([0.0, 0.90, 0.10])
        )

        result = resolve_dynamic_temperature(
            scores,
            temperature=1.0,
            dynamic_temperature_min=0.5
        )

        self.assertAlmostEqual(
            result, 0.7344978, places=6
        )

        result = resolve_dynamic_temperature(
            torch.tensor([float("-inf"), 3.0]),
            temperature=1.0,
            dynamic_temperature_min=0.5
        )

        self.assertEqual(result, 0.5)


    def test_dynamic_temperature_engine(self):

        calls = []

        logits = torch.log(
            torch.tensor([0.0, 0.90, 0.10])
        )

        def fake_model(input_ids):

            calls.append(input_ids.tolist())

            return logits.view(1, 1, 3)

        with self.assertRaises(ValueError):

            generate_ids(
                fake_model,
                prompt_ids=[1],
                max_new_tokens=0,
                temperature=1.0,
                dynamic_temperature_min=1.5
            )

        self.assertEqual(len(calls), 0)

        with patch.object(
            torch,
            "multinomial",
            wraps=torch.multinomial
        ) as draw:

            result, reason = generate_ids(
                fake_model,
                prompt_ids=[1],
                max_new_tokens=1,
                temperature=1.0,
                top_p=1.0,
                dynamic_temperature_min=0.5,
                vocab_size=3
            )

            actual = draw.call_args.args[0]

            expected = torch.softmax(
                logits / 0.7344978,
                dim=0
            )

            torch.testing.assert_close(actual, expected)

        self.assertIn(result[0], [1, 2])
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 1)

    def test_self_consistency_majority(self):

        candidates = [
            {"text": "Final answer: 48", "reason": "eos"},
            {"text": "Final answer: 46", "reason": "eos"},
            {"text": "Final answer: 48", "reason": "eos"}
        ]

        winner, counts = vote_integer_answers(candidates)

        self.assertEqual(winner, 48)
        self.assertEqual(counts, {48: 2, 46: 1})


    def test_self_consistency_no_majority(self):

        candidates = [
            {"text": "Final answer: 48", "reason": "eos"},
            {"text": "Final answer: 46", "reason": "eos"},
            {"text": "Final answer: 48", "reason": "max_tokens"}
        ]

        winner, counts = vote_integer_answers(candidates)

        self.assertIsNone(winner)
        self.assertEqual(counts, {48: 1, 46: 1})


    def test_candidate_generation(self):

        with patch(
            "lifelm_v02_week_3.inference.candidates.generate_text"
        ) as generate:

            generate.side_effect = [
                ("Final answer: 48", [1], "eos"),
                ("Final answer: 46", [2], "eos"),
                ("Final answer: 48", [1], "eos")
            ]

            candidates = generate_candidates(
                model=None,
                prompt_ids=[1],
                tokenizer=None,
                num_candidates=3,
                seed=42
            )

            self.assertEqual(generate.call_count, 3)

            seeds = [
                call.kwargs["seed"]
                for call in generate.call_args_list
            ]

            self.assertEqual(seeds, [42, 43, 44])

        winner, counts = vote_integer_answers(candidates)

        self.assertEqual(winner, 48)
        self.assertEqual(counts, {48: 2, 46: 1})

    def test_integer_answer_extraction(self):

        candidate = {
            "text": "Some reasoning.\nFinal answer: -48",
            "reason": "eos"
        }

        self.assertEqual(
            extract_integer_answer(candidate),
            -48
        )


    def test_best_of_n_wrong_majority(self):

        candidates = [
            {"text": "Final answer: 46", "reason": "eos"},
            {"text": "Final answer: 46", "reason": "eos"},
            {"text": "Final answer: 48", "reason": "eos"}
        ]

        def verifier(answer):
            return answer == 12 * 4

        winner, counts = vote_integer_answers(candidates)

        self.assertEqual(winner, 46)

        result = select_best_candidate(
            candidates,
            verifier
        )

        self.assertEqual(result, candidates[2])


    def test_best_of_n_abstention(self):

        candidates = [
            {"text": "Final answer: 46", "reason": "eos"},
            {"text": "Final answer: 48", "reason": "max_tokens"},
            {"text": "Unknown answer", "reason": "eos"}
        ]

        def verifier(answer):
            return answer == 12 * 4

        result = select_best_candidate(
            candidates,
            verifier
        )

        self.assertIsNone(result)


    def test_combined_sampling_filters(self):

        logits = torch.log(
            torch.tensor(
                [0.0, 0.50, 0.25, 0.15, 0.07, 0.03]
            )
        )

        rng = torch.Generator().manual_seed(42)

        with patch.object(
            torch,
            "multinomial",
            wraps=torch.multinomial
        ) as draw:

            token_id = sample_next(
                logits,
                rng,
                temperature=1.0,
                eta=0.05,
                min_p=0.2,
                typical_p=0.8,
                top_k=2,
                top_p=0.8
            )

            actual = draw.call_args.args[0]

            expected = torch.tensor(
                [2 / 3, 1 / 3]
            )

            torch.testing.assert_close(actual, expected)

        self.assertIn(token_id, [1, 2])

    def test_candidate_engine_integration(self):

        def fake_model(input_ids):

            if input_ids.shape[1] == 1:
                return torch.tensor(
                    [[[0.0, 3.0, 1.0]]]
                )

            return torch.tensor(
                [[[3.0, 0.0, 0.0]]]
            )

        class FakeTokenizer:

            def decode(self, ids, **kwargs):

                return "".join(
                    "Final answer: 48"
                    for token_id in ids
                    if token_id == 1
                )

        candidates = generate_candidates(
            model=fake_model,
            prompt_ids=[2],
            tokenizer=FakeTokenizer(),
            num_candidates=3,
            seed=42,
            max_new_tokens=2,
            temperature=0,
            vocab_size=3
        )

        self.assertEqual(len(candidates), 3)

        for candidate in candidates:

            self.assertEqual(candidate["ids"], [1])
            self.assertEqual(candidate["reason"], "eos")

        winner, counts = vote_integer_answers(candidates)

        self.assertEqual(winner, 48)
        self.assertEqual(counts, {48: 3})

        selected = select_best_candidate(
            candidates,
            lambda answer: answer == 48
        )

        self.assertEqual(selected, candidates[0])

    def test_definition_prompt(self):

        result = format_prompt(
            "  Gradient descent  ",
            mode="definition"
        )

        self.assertEqual(
            result,
            "Gradient descent is"
        )


    def test_definition_prompt_encoding(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        prompt, ids = encode_prompt(
            "Gradient descent",
            tokenizer,
            context_length=64,
            max_new_tokens=8,
            mode="definition"
        )

        self.assertEqual(
            prompt,
            "Gradient descent is"
        )

        self.assertEqual(
            ids,
            tokenizer.encode(
                "Gradient descent is"
            ).ids
        )

    def test_worked_solution_prompt(self):

        result = format_prompt(
            "  Calculate 12 * 4.  ",
            mode="worked_solution"
        )

        expected = (
            "Problem: Calculate 12 * 4."
            "\n\nSolution:"
        )

        self.assertEqual(result, expected)


    def test_worked_solution_encoding(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        prompt, ids = encode_prompt(
            "Calculate 12 * 4.",
            tokenizer,
            context_length=64,
            max_new_tokens=8,
            mode="worked_solution"
        )

        expected = (
            "Problem: Calculate 12 * 4."
            "\n\nSolution:"
        )

        self.assertEqual(prompt, expected)

        self.assertEqual(
            ids,
            tokenizer.encode(expected).ids
        )

    def test_few_shot_prompt(self):

        examples = [
            ("What is 2 * 3?", "6"),
            ("What is 5 * 3?", "15")
        ]

        result = format_prompt(
            "What is 7 * 4?",
            mode="few_shot",
            examples=examples
        )

        expected = (
            "Question: What is 2 * 3?\n"
            "Answer: 6\n\n"
            "Question: What is 5 * 3?\n"
            "Answer: 15\n\n"
            "Question: What is 7 * 4?\n"
            "Answer:"
        )

        self.assertEqual(result, expected)


    def test_few_shot_validation(self):

        with self.assertRaises(ValueError):

            format_prompt(
                "What is 7 * 4?",
                mode="few_shot",
                examples=[]
            )

        with self.assertRaises(ValueError):

            format_prompt(
                "What is 7 * 4?",
                mode="few_shot",
                examples=[("Question", "")]
            )


    def test_few_shot_encoding(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        examples = [
            ("What is 2 * 3?", "6"),
            ("What is 5 * 3?", "15")
        ]

        prompt, ids = encode_prompt(
            "What is 7 * 4?",
            tokenizer,
            context_length=128,
            max_new_tokens=8,
            mode="few_shot",
            examples=examples
        )

        self.assertEqual(
            ids,
            tokenizer.encode(prompt).ids
        )

        self.assertTrue(
            prompt.endswith("Question: What is 7 * 4?\nAnswer:")
        )

        with self.assertRaises(ValueError):

            encode_prompt(
                "What is 7 * 4?",
                tokenizer,
                context_length=len(ids) + 7,
                max_new_tokens=8,
                mode="few_shot",
                examples=examples
            )

    def test_prompt_adapter_definition(self):

        text, mode = adapt_prompt(
            "What is gradient descent?"
        )

        self.assertEqual(text, "gradient descent")
        self.assertEqual(mode, "definition")


    def test_prompt_adapter_routing(self):

        text, mode = adapt_prompt(
            "Calculate 12 * 4."
        )

        self.assertEqual(text, "Calculate 12 * 4.")
        self.assertEqual(mode, "worked_solution")

        question = (
            "What is the difference between gradient "
            "descent and gradient ascent?"
        )

        text, mode = adapt_prompt(question)

        self.assertEqual(text, question)
        self.assertEqual(mode, "qa")

        with self.assertRaises(ValueError):

            adapt_prompt("   ")


    def test_prompt_adapter_encoding(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        text, mode = adapt_prompt(
            "What is gradient descent?"
        )

        prompt, ids = encode_prompt(
            text,
            tokenizer,
            context_length=64,
            max_new_tokens=8,
            mode=mode
        )

        self.assertEqual(prompt, "gradient descent is")

        self.assertEqual(
            ids,
            tokenizer.encode(prompt).ids
        )

    def test_grounded_prompt(self):

        evidence = [
            "RMSNorm normalizes activations.",
            "RMSNorm does not subtract the mean."
        ]

        result = format_prompt(
            "What is RMSNorm?",
            mode="grounded",
            evidence=evidence
        )

        expected = (
            "Evidence:\n"
            "[1] RMSNorm normalizes activations.\n\n"
            "[2] RMSNorm does not subtract the mean.\n\n"
            "Question: What is RMSNorm?\n"
            "Answer:"
        )

        self.assertEqual(result, expected)


    def test_grounded_validation(self):

        with self.assertRaises(ValueError):

            format_prompt(
                "What is RMSNorm?",
                mode="grounded",
                evidence=[]
            )

        with self.assertRaises(ValueError):

            format_prompt(
                "What is RMSNorm?",
                mode="grounded",
                evidence=["   "]
            )

        with self.assertRaises(ValueError):

            format_prompt(
                "What is RMSNorm?",
                mode="grounded",
                evidence=[123]
            )


    def test_grounded_encoding(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        evidence = [
            "RMSNorm normalizes activations."
        ]

        prompt, ids = encode_prompt(
            "What is RMSNorm?",
            tokenizer,
            context_length=128,
            max_new_tokens=16,
            mode="grounded",
            evidence=evidence
        )

        self.assertEqual(
            ids,
            tokenizer.encode(prompt).ids
        )

        self.assertIn(evidence[0], prompt)

        self.assertTrue(
            prompt.endswith(
                "Question: What is RMSNorm?\nAnswer:"
            )
        )

        with self.assertRaises(ValueError):

            encode_prompt(
                "What is RMSNorm?",
                tokenizer,
                context_length=len(ids) + 15,
                max_new_tokens=16,
                mode="grounded",
                evidence=evidence
            )

    def test_bm25_ranking(self):

        documents = [
            "gradient descent minimizes loss",
            "gradient gradient updates weights",
            "attention mixes token representations"
        ]

        results = retrieve_bm25(
            "Gradient descent",
            documents,
            top_k=2
        )

        self.assertEqual(
            [result["index"] for result in results],
            [0, 1]
        )

        self.assertAlmostEqual(
            results[0]["score"],
            1.450833,
            places=5
        )

        self.assertAlmostEqual(
            results[1]["score"],
            0.646255,
            places=5
        )


    def test_bm25_length_normalization(self):

        documents = [
            "gradient",
            "gradient updates model weights"
        ]

        results = retrieve_bm25(
            "gradient",
            documents,
            top_k=2
        )

        self.assertEqual(results[0]["index"], 0)

        self.assertGreater(
            results[0]["score"],
            results[1]["score"]
        )


    def test_bm25_safety(self):

        documents = [
            "gradient descent",
            "gradient descent"
        ]

        self.assertEqual(
            retrieve_bm25("banana", documents),
            []
        )

        results = retrieve_bm25(
            "gradient",
            documents,
            top_k=1
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["index"], 0)

        with self.assertRaises(ValueError):
            retrieve_bm25("   ", documents)

        with self.assertRaises(ValueError):
            retrieve_bm25("gradient", documents, top_k=0)

    def test_document_chunk_overlap(self):

        text = (
            "gradient descent minimizes loss "
            "by updating model weights"
        )

        chunks = chunk_text(
            text,
            source="ml.md",
            chunk_size=4,
            overlap=2
        )

        self.assertEqual(
            [chunk["text"] for chunk in chunks],
            [
                "gradient descent minimizes loss",
                "minimizes loss by updating",
                "by updating model weights"
            ]
        )

        self.assertEqual(
            [chunk["start_word"] for chunk in chunks],
            [0, 2, 4]
        )

        self.assertEqual(
            [chunk["end_word"] for chunk in chunks],
            [4, 6, 8]
        )


    def test_document_chunk_formatting(self):

        chunks = chunk_text(
            "gradient descent\nminimizes loss",
            source="ml.md",
            chunk_size=8,
            overlap=2
        )

        self.assertEqual(len(chunks), 1)

        self.assertEqual(
            chunks[0]["text"],
            "gradient descent\nminimizes loss"
        )

        self.assertEqual(
            chunks[0]["source"],
            "ml.md"
        )

        self.assertEqual(
            chunks[0]["chunk_index"],
            0
        )


    def test_document_chunk_validation(self):

        with self.assertRaises(ValueError):

            chunk_text(
                "gradient descent",
                source="ml.md",
                chunk_size=4,
                overlap=4
            )

        with self.assertRaises(ValueError):

            chunk_text(
                "gradient descent",
                source="ml.md",
                chunk_size=0,
                overlap=0
            )

        self.assertEqual(
            chunk_text("   ", source="ml.md"),
            []
        )

        self.assertEqual(
            chunk_text("!!!", source="ml.md"),
            []
        )


    def test_load_local_documents(self):

        with TemporaryDirectory() as directory:

            first = Path(directory) / "ml.md"
            second = Path(directory) / "attention.txt"

            first.write_text(
                "gradient descent minimizes loss",
                encoding="utf-8"
            )

            second.write_text(
                "attention mixes token representations",
                encoding="utf-8"
            )

            chunks = load_documents(
                [first, second],
                chunk_size=8,
                overlap=2
            )

            self.assertEqual(len(chunks), 2)

            self.assertEqual(
                [chunk["source"] for chunk in chunks],
                [str(first), str(second)]
            )

            self.assertEqual(
                [chunk["text"] for chunk in chunks],
                [
                    "gradient descent minimizes loss",
                    "attention mixes token representations"
                ]
            )

    def test_rag_integration(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        with TemporaryDirectory() as directory:

            first = Path(directory) / "ml.md"
            second = Path(directory) / "attention.txt"

            first.write_text(
                "gradient descent minimizes loss",
                encoding="utf-8"
            )

            second.write_text(
                "attention mixes token representations",
                encoding="utf-8"
            )

            chunks = load_documents([first, second])

            result = prepare_rag_prompt(
                "gradient descent",
                chunks,
                tokenizer,
                context_length=128,
                max_new_tokens=16,
                top_k=1
            )

            self.assertEqual(
                result["mode"],
                "grounded"
            )

            self.assertEqual(
                result["used"][0]["source"],
                str(first)
            )

            self.assertIn(
                "gradient descent minimizes loss",
                result["prompt"]
            )

            self.assertNotIn(
                "attention mixes token representations",
                result["prompt"]
            )

            self.assertEqual(
                result["ids"],
                tokenizer.encode(result["prompt"]).ids
            )

            self.assertNotIn("score", chunks[0])

    def test_rag_no_matches(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        chunks = chunk_text(
            "gradient descent minimizes loss",
            source="ml.md"
        )

        result = prepare_rag_prompt(
            "banana",
            chunks,
            tokenizer,
            context_length=64,
            max_new_tokens=8
        )

        self.assertEqual(result["retrieved"], [])

        self.assertEqual(result["used"], [])

        self.assertEqual(result["mode"], "qa")

        self.assertEqual(
            result["prompt"],
            "Question: banana\nAnswer:"
        )

    def test_rag_context_budget(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        long_chunks = chunk_text(
            " ".join(["gradient"] * 64),
            source="long.md"
        )

        short_chunks = chunk_text(
            "gradient",
            source="short.md"
        )

        chunks = long_chunks + short_chunks

        _, expected_ids = encode_prompt(
            "gradient",
            tokenizer,
            context_length=128,
            max_new_tokens=8,
            mode="grounded",
            evidence=["gradient"]
        )

        context_length = len(expected_ids) + 8

        result = prepare_rag_prompt(
            "gradient",
            chunks,
            tokenizer,
            context_length=context_length,
            max_new_tokens=8,
            top_k=2
        )

        self.assertEqual(
            [chunk["source"] for chunk in result["retrieved"]],
            ["long.md", "short.md"]
        )

        self.assertEqual(
            [chunk["source"] for chunk in result["used"]],
            ["short.md"]
        )

        self.assertEqual(result["mode"], "grounded")

        self.assertEqual(result["ids"], expected_ids)

        self.assertEqual(
            len(result["ids"]) + 8,
            context_length
        )

    def test_rag_evidence_does_not_fit(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        chunks = chunk_text(
            " ".join(["gradient"] * 64),
            source="long.md"
        )

        _, qa_ids = encode_prompt(
            "gradient",
            tokenizer,
            context_length=128,
            max_new_tokens=8,
            mode="qa"
        )

        result = prepare_rag_prompt(
            "gradient",
            chunks,
            tokenizer,
            context_length=len(qa_ids) + 8,
            max_new_tokens=8
        )

        self.assertEqual(len(result["retrieved"]), 1)

        self.assertEqual(result["used"], [])

        self.assertEqual(result["mode"], "qa")

        self.assertEqual(result["ids"], qa_ids)

    def test_rag_multiple_evidence_packing(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        first = chunk_text(
            "gradient descent minimizes loss",
            source="ml.md"
        )

        second = chunk_text(
            " ".join(["gradient"] * 64),
            source="long.md"
        )

        third = chunk_text(
            "gradient updates weights",
            source="updates.md"
        )

        chunks = first + second + third

        expected_prompt, expected_ids = encode_prompt(
            "gradient descent",
            tokenizer,
            context_length=128,
            max_new_tokens=8,
            mode="grounded",
            evidence=[
                "gradient descent minimizes loss",
                "gradient updates weights"
            ]
        )

        result = prepare_rag_prompt(
            "gradient descent",
            chunks,
            tokenizer,
            context_length=len(expected_ids) + 8,
            max_new_tokens=8,
            top_k=3
        )

        self.assertEqual(
            [chunk["source"] for chunk in result["retrieved"]],
            ["ml.md", "long.md", "updates.md"]
        )

        self.assertEqual(
            [chunk["source"] for chunk in result["used"]],
            ["ml.md", "updates.md"]
        )

        self.assertEqual(result["mode"], "grounded")

        self.assertEqual(result["prompt"], expected_prompt)

        self.assertEqual(result["ids"], expected_ids)

    def test_rag_empty_collection(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        result = prepare_rag_prompt(
            "gradient descent",
            [],
            tokenizer,
            context_length=64,
            max_new_tokens=8
        )

        self.assertEqual(result["retrieved"], [])

        self.assertEqual(result["used"], [])

        self.assertEqual(result["mode"], "qa")

        self.assertEqual(
            result["prompt"],
            "Question: gradient descent\nAnswer:"
        )

        self.assertEqual(
            result["ids"],
            tokenizer.encode(result["prompt"]).ids
        )

    def test_legacy_prompting_regression(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        user_text = "What is a tensor?"

        expected_prompts = {
            "raw": "What is a tensor?",
            "qa": "Question: What is a tensor?\nAnswer:",
            "chat": "User: What is a tensor?\nAssistant:"
        }

        for mode, expected in expected_prompts.items():

            with self.subTest(mode=mode):

                prompt, ids = encode_prompt(
                    user_text,
                    tokenizer,
                    context_length=64,
                    max_new_tokens=8,
                    mode=mode
                )

                self.assertEqual(prompt, expected)

                self.assertEqual(
                    ids,
                    tokenizer.encode(expected).ids
                )

    def test_short_repetition_single_token(self):

        self.assertTrue(
            detect_short_repetition([12, 45, 45, 45, 45, 45])
        )

        self.assertFalse(
            detect_short_repetition([12, 45, 45, 45, 45])
        )


    def test_short_repetition_multiple_tokens(self):

        for span in range(2, 8):

            with self.subTest(span=span):

                pattern = list(range(1, span + 1))

                self.assertTrue(
                    detect_short_repetition(pattern * 4)
                )

                self.assertFalse(
                    detect_short_repetition(pattern * 3)
                )


    def test_short_repetition_normal_text(self):

        self.assertFalse(
            detect_short_repetition(list(range(32)))
        )

        self.assertFalse(
            detect_short_repetition([])
        )

        self.assertFalse(
            detect_short_repetition(
                [7, 9] * 4 + [12]
            )
        )


    def test_short_repetition_engine(self):

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids[0].tolist())

            return torch.tensor([
                [[0.0, 3.0, 1.0]]
            ])

        ids, reason = generate_ids(
            model=fake_model,
            prompt_ids=[2],
            context_length=32,
            max_new_tokens=6,
            temperature=0,
            vocab_size=3,
            short_cycle_detection=True
        )

        self.assertEqual(ids, [1] * 5)
        self.assertEqual(reason, "repetition")
        self.assertEqual(len(calls), 5)

        calls.clear()

        ids, reason = generate_ids(
            model=fake_model,
            prompt_ids=[2],
            context_length=32,
            max_new_tokens=6,
            temperature=0,
            vocab_size=3,
            short_cycle_detection=False
        )

        self.assertEqual(ids, [1] * 6)
        self.assertEqual(reason, "max_tokens")
        self.assertEqual(len(calls), 6)


    def test_short_repetition_invalid_setting(self):

        with self.assertRaises(ValueError):

            generate_ids(
                model=None,
                prompt_ids=[2],
                context_length=32,
                max_new_tokens=6,
                vocab_size=3,
                short_cycle_detection="yes"
            )

    def test_eos_suppression_sampler(self):

        logits = torch.tensor([4.0, 3.0, 1.0])

        rng = torch.Generator().manual_seed(42)

        normal_id = sample_next(
            logits,
            rng,
            temperature=0
        )

        suppressed_id = sample_next(
            logits,
            rng,
            temperature=0,
            suppress_eos=True
        )

        self.assertEqual(normal_id, 0)

        self.assertEqual(suppressed_id, 1)

        self.assertEqual(
            logits.tolist(),
            [4.0, 3.0, 1.0]
        )

    def test_eos_suppression_stochastic(self):

        logits = torch.tensor([4.0, 3.0, 1.0])

        rng = torch.Generator().manual_seed(42)

        selected = sample_next(
            logits,
            rng,
            temperature=1.0,
            top_k=1,
            suppress_eos=True
        )

        self.assertEqual(selected, 1)

    def test_eos_suppression_safety(self):

        rng = torch.Generator().manual_seed(42)

        logits = torch.tensor([
            4.0,
            -float("inf"),
            -float("inf")
        ])

        selected = sample_next(
            logits,
            rng,
            temperature=0,
            suppress_eos=True
        )

        self.assertEqual(selected, 0)

        with self.assertRaises(ValueError):

            sample_next(
                torch.tensor([
                    float("inf"), 3.0, 1.0
                ]),
                rng,
                temperature=0,
                suppress_eos=True
            )

    def test_initial_eos_suppression_engine(self):

        calls = []

        class FakeTokenizer:

            def decode(self, ids):

                return "".join(
                    {0: "", 1: "\n", 2: "Gradient"}[i]
                    for i in ids
                )

        def fake_model(input_ids):

            calls.append(input_ids[0].tolist())

            return torch.tensor([
                [[5.0, 4.0, 1.0]]
            ])

        ids, reason = generate_ids(
            model=fake_model,
            prompt_ids=[2],
            context_length=32,
            max_new_tokens=6,
            temperature=0,
            vocab_size=3,
            tokenizer=FakeTokenizer(),
            initial_eos_suppression=True
        )

        self.assertEqual(ids, [1, 1])

        self.assertEqual(reason, "eos")

        self.assertEqual(len(calls), 3)

    def test_initial_eos_suppression_release(self):

        class FakeTokenizer:

            def decode(self, ids):

                return "".join(
                    {0: "", 1: "Gradient", 2: "Learning"}[i]
                    for i in ids
                )

        def fake_model(input_ids):

            return torch.tensor([
                [[5.0, 4.0, 1.0]]
            ])

        for enabled, expected_ids in [
            (True, [1]),
            (False, [])
        ]:

            with self.subTest(enabled=enabled):

                ids, reason = generate_ids(
                    model=fake_model,
                    prompt_ids=[2],
                    context_length=32,
                    max_new_tokens=6,
                    temperature=0,
                    vocab_size=3,
                    tokenizer=FakeTokenizer(),
                    initial_eos_suppression=enabled
                )

                self.assertEqual(ids, expected_ids)

                self.assertEqual(reason, "eos")

    def test_initial_eos_suppression_validation(self):

        with self.assertRaises(ValueError):

            generate_ids(
                model=None,
                prompt_ids=[2],
                context_length=32,
                max_new_tokens=6,
                vocab_size=3,
                initial_eos_suppression="yes"
            )

        with self.assertRaises(ValueError):

            generate_ids(
                model=None,
                prompt_ids=[2],
                context_length=32,
                max_new_tokens=6,
                vocab_size=3,
                initial_eos_suppression=True
            )

    def test_sentence_boundary_detection(self):

        for text in [
            "Gradient descent.",
            "What is attention?",
            "The answer is 48!",
            "Loss decreases. \n"
        ]:

            with self.subTest(text=text):

                self.assertTrue(
                    detect_sentence_boundary(text)
                )

        for text in [
            "",
            "   ",
            "...",
            "!",
            "Gradient descent"
        ]:

            with self.subTest(text=text):

                self.assertFalse(
                    detect_sentence_boundary(text)
                )

    def test_soft_sentence_stopping_engine(self):

        class FakeTokenizer:

            def decode(self, ids):

                vocabulary = {
                    0: "",
                    1: "First.",
                    2: " Second",
                    3: " sentence",
                    4: "."
                }

                return "".join(
                    vocabulary[i] for i in ids
                )

        predictions = [1, 2, 3, 4, 0]

        cases = [
            (3, 6, [1, 2, 3, 4], "sentence_boundary", 4),
            (4, 6, [1, 2, 3, 4], "sentence_boundary", 4),
            (None, 6, [1, 2, 3, 4], "eos", 5),
            (2, 3, [1, 2, 3], "max_tokens", 3),
            (2, 4, [1, 2, 3, 4], "max_tokens", 4)
        ]

        for (
            soft_limit,
            hard_limit,
            expected_ids,
            expected_reason,
            expected_calls
        ) in cases:

            with self.subTest(
                soft_limit=soft_limit,
                hard_limit=hard_limit
            ):

                calls = []

                def fake_model(input_ids):

                    next_id = predictions[len(calls)]

                    calls.append(input_ids[0].tolist())

                    logits = torch.zeros(1, 1, 5)

                    logits[0, 0, next_id] = 10.0

                    return logits

                ids, reason = generate_ids(
                    model=fake_model,
                    prompt_ids=[2],
                    context_length=32,
                    max_new_tokens=hard_limit,
                    temperature=0,
                    vocab_size=5,
                    tokenizer=FakeTokenizer(),
                    soft_stop_tokens=soft_limit
                )

                self.assertEqual(ids, expected_ids)

                self.assertEqual(reason, expected_reason)

                self.assertEqual(len(calls), expected_calls)

    def test_soft_sentence_context_limit(self):

        class FakeTokenizer:

            def decode(self, ids):

                return "Loss." * len(ids)

        calls = []

        def fake_model(input_ids):

            calls.append(input_ids[0].tolist())

            return torch.tensor([
                [[0.0, 5.0, 1.0]]
            ])

        ids, reason = generate_ids(
            model=fake_model,
            prompt_ids=[2, 2, 2],
            context_length=4,
            max_new_tokens=3,
            temperature=0,
            vocab_size=3,
            tokenizer=FakeTokenizer(),
            soft_stop_tokens=1
        )

        self.assertEqual(ids, [1])

        self.assertEqual(reason, "context_limit")

        self.assertEqual(len(calls), 1)

    def test_soft_sentence_stopping_validation(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        for invalid_limit in [0, -1, 6, 7, 2.5, True]:

            with self.subTest(limit=invalid_limit):

                with self.assertRaisesRegex(
                    ValueError,
                    "Invalid soft stopping limit"
                ):

                    generate_ids(
                        model=None,
                        prompt_ids=[2],
                        context_length=32,
                        max_new_tokens=6,
                        vocab_size=3,
                        tokenizer=tokenizer,
                        soft_stop_tokens=invalid_limit
                    )

        with self.assertRaisesRegex(
            ValueError,
            "Soft stopping requires a tokenizer"
        ):

            generate_ids(
                model=None,
                prompt_ids=[2],
                context_length=32,
                max_new_tokens=6,
                vocab_size=3,
                soft_stop_tokens=2
            )

    def test_role_stopping_detection(self):

        for marker in [
            "\nUser:",
            "\nuser:",
            "\n  USER:",
            "\n\tAssistant:",
            "\r\nQuestion:"
        ]:

            with self.subTest(marker=marker):

                text = "Loss decreases." + marker + " More text"

                trimmed, matched = detect_generation_stop(
                    text,
                    role_stopping=True
                )

                self.assertEqual(trimmed, "Loss decreases.")

                self.assertEqual(matched, marker)

        trimmed, matched = detect_generation_stop(
            "Assistant: Hello",
            role_stopping=True
        )

        self.assertEqual(trimmed, "")

        self.assertEqual(matched, "Assistant:")

    def test_role_stopping_false_positives(self):

        for text in [
            "The User: field contains information.",
            "Loss decreases.\nUs",
            "Loss decreases.\nAssistant",
            "Loss decreases.\nUsername:",
            ""
        ]:

            with self.subTest(text=text):

                trimmed, matched = detect_generation_stop(
                    text,
                    role_stopping=True
                )

                self.assertEqual(trimmed, text)

                self.assertIsNone(matched)

        text = "Loss decreases.\nUser: Hello"

        trimmed, matched = detect_generation_stop(
            text,
            role_stopping=False
        )

        self.assertEqual(trimmed, text)

        self.assertIsNone(matched)

    def test_role_stopping_precedence(self):

        cases = [
            (
                "Loss decreases.END\nUser: Hello",
                True,
                "Loss decreases.",
                "END"
            ),
            (
                "Loss decreases.\nUser: Hello END",
                True,
                "Loss decreases.",
                "\nUser:"
            ),
            (
                "Loss decreases.END\nUser: Hello",
                False,
                "Loss decreases.",
                "END"
            )
        ]

        for text, enabled, expected_text, expected_stop in cases:

            with self.subTest(text=text, enabled=enabled):

                trimmed, matched = detect_generation_stop(
                    text,
                    stop_sequences=("END",),
                    role_stopping=enabled
                )

                self.assertEqual(trimmed, expected_text)

                self.assertEqual(matched, expected_stop)

    def test_role_stopping_engine(self):

        class FakeTokenizer:

            def decode(self, ids):

                vocabulary = {
                    0: "",
                    1: "Loss decreases.",
                    2: "\n  us",
                    3: "er: More.",
                    4: "Prompt"
                }

                return "".join(
                    vocabulary[i] for i in ids
                )

        predictions = [1, 2, 3, 0]

        cases = [
            (
                True,
                (),
                2,
                "Loss decreases.",
                [1, 2, 3],
                "stop_sequence",
                3
            ),
            (
                False,
                (),
                None,
                "Loss decreases.\n  user: More.",
                [1, 2, 3],
                "eos",
                4
            ),
            (
                True,
                ("\n  us",),
                None,
                "Loss decreases.",
                [1, 2],
                "stop_sequence",
                2
            )
        ]

        for (
            enabled,
            explicit_stops,
            soft_limit,
            expected_text,
            expected_ids,
            expected_reason,
            expected_calls
        ) in cases:

            with self.subTest(
                enabled=enabled,
                explicit_stops=explicit_stops
            ):

                calls = []

                def fake_model(input_ids):

                    next_id = predictions[len(calls)]

                    calls.append(input_ids[0].tolist())

                    logits = torch.zeros(1, 1, 5)

                    logits[0, 0, next_id] = 10.0

                    return logits

                text, ids, reason = generate_text(
                    model=fake_model,
                    prompt_ids=[4],
                    tokenizer=FakeTokenizer(),
                    context_length=32,
                    max_new_tokens=6,
                    temperature=0,
                    vocab_size=5,
                    role_stopping=enabled,
                    stop_sequences=explicit_stops,
                    soft_stop_tokens=soft_limit
                )

                self.assertEqual(text, expected_text)

                self.assertEqual(ids, expected_ids)

                self.assertEqual(reason, expected_reason)

                self.assertEqual(len(calls), expected_calls)

    def test_role_stopping_validation(self):

        with self.assertRaisesRegex(
            ValueError,
            "Invalid role stopping setting"
        ):

            generate_ids(
                model=None,
                prompt_ids=[2],
                context_length=32,
                max_new_tokens=6,
                vocab_size=3,
                role_stopping="yes"
            )

        with self.assertRaisesRegex(
            ValueError,
            "Role stopping requires a tokenizer"
        ):

            generate_ids(
                model=None,
                prompt_ids=[2],
                context_length=32,
                max_new_tokens=6,
                vocab_size=3,
                role_stopping=True
            )

    def test_combined_stopping_precedence(self):

        class FakeTokenizer:

            def decode(self, ids):

                return "".join(
                    f"{i}." for i in ids
                )

        cases = [
            (
                [1] * 5,
                True,
                ("1." * 5,),
                5,
                "stop_sequence"
            ),
            (
                [1] * 5,
                True,
                (),
                5,
                "repetition"
            ),
            (
                [1] * 5,
                False,
                (),
                5,
                "sentence_boundary"
            ),
            (
                list(range(1, 9)) * 3,
                True,
                (),
                24,
                "repetition"
            )
        ]

        for (
            predictions,
            short_enabled,
            explicit_stops,
            soft_limit,
            expected_reason
        ) in cases:

            with self.subTest(
                expected_reason=expected_reason,
                soft_limit=soft_limit
            ):

                calls = []

                def fake_model(input_ids):

                    next_id = predictions[len(calls)]

                    calls.append(input_ids[0].tolist())

                    logits = torch.zeros(1, 1, 10)

                    logits[0, 0, next_id] = 10.0

                    return logits

                ids, reason = generate_ids(
                    model=fake_model,
                    prompt_ids=[9],
                    tokenizer=FakeTokenizer(),
                    context_length=64,
                    max_new_tokens=30,
                    temperature=0,
                    vocab_size=10,
                    stop_sequences=explicit_stops,
                    short_cycle_detection=short_enabled,
                    soft_stop_tokens=soft_limit
                )

                self.assertEqual(ids, predictions)

                self.assertEqual(reason, expected_reason)

                self.assertEqual(
                    len(calls),
                    len(predictions)
                )

    def test_role_stopping_real_tokenizer(self):

        tokenizer = Tokenizer.from_file(
            str(resolve_tokenizer_path())
        )

        raw_text = "Loss decreases — café.\nUser: More."

        predictions = tokenizer.encode(
            raw_text,
            add_special_tokens=False
        ).ids

        self.assertEqual(
            tokenizer.decode(predictions),
            raw_text
        )

        expected_count = next(
            i
            for i in range(1, len(predictions) + 1)
            if "\nUser:" in tokenizer.decode(predictions[:i])
        )

        expected_ids = predictions[:expected_count]

        vocab_size = tokenizer.get_vocab_size()

        calls = []

        def fake_model(input_ids):

            next_id = predictions[len(calls)]

            calls.append(input_ids[0].tolist())

            logits = torch.zeros(1, 1, vocab_size)

            logits[0, 0, next_id] = 10.0

            return logits

        text, ids, reason = generate_text(
            model=fake_model,
            prompt_ids=[1],
            tokenizer=tokenizer,
            context_length=128,
            max_new_tokens=64,
            temperature=0,
            vocab_size=vocab_size,
            role_stopping=True
        )

        self.assertEqual(text, "Loss decreases — café.")

        self.assertEqual(ids, expected_ids)

        self.assertEqual(reason, "stop_sequence")

        self.assertEqual(len(calls), expected_count)

    def test_last_token_only_logits(self):

        config = dict(
            MODEL_CONFIG,
            vocab_size=16,
            d_model=16,
            num_heads=2,
            transformer_blocks=2,
            context_length=8
        )

        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(42)

            model = LifeLMGPT(config)
            model.eval()

        input_ids = torch.tensor([
            [1, 2, 3],
            [4, 5, 6]
        ], dtype=torch.long)

        with torch.inference_mode():

            full_logits = model(input_ids)

            last_logits = model(
                input_ids,
                last_token_only=True
            )

        self.assertEqual(
            full_logits.shape,
            (2, 3, 16)
        )

        self.assertEqual(
            last_logits.shape,
            (2, 1, 16)
        )

        torch.testing.assert_close(
            last_logits,
            full_logits[:, -1:, :],
            atol=1e-4,
            rtol=1e-4
        )


    def test_precomputed_rope_tables(self):

        cos_table, sin_table = build_rope_tables(
            context_length=2048,
            head_dim=64
        )

        self.assertEqual(
            cos_table.shape,
            (2048, 32)
        )

        self.assertEqual(
            sin_table.shape,
            (2048, 32)
        )

        self.assertEqual(cos_table.dtype, torch.float32)

        self.assertEqual(sin_table.dtype, torch.float32)

        torch.testing.assert_close(
            cos_table[0],
            torch.ones(32)
        )

        torch.testing.assert_close(
            sin_table[0],
            torch.zeros(32)
        )

        torch.testing.assert_close(
            cos_table[1, 0],
            torch.cos(torch.tensor(1.0))
        )

        torch.testing.assert_close(
            sin_table[1, 0],
            torch.sin(torch.tensor(1.0))
        )

        torch.testing.assert_close(
            cos_table.square() + sin_table.square(),
            torch.ones_like(cos_table),
            atol=1e-6,
            rtol=1e-6
        )

    def test_precomputed_rope_equivalence(self):

        rope_tables = build_rope_tables(
            context_length=8,
            head_dim=64
        )

        x = torch.arange(
            2 * 10 * 3 * 64,
            dtype=torch.float32
        ).reshape(2, 10, 3, 64) / 1000

        original = apply_rope(x)

        optimized = apply_rope(
            x,
            rope_tables=rope_tables
        )

        self.assertEqual(
            optimized.shape,
            x.shape
        )

        torch.testing.assert_close(
            optimized,
            original,
            atol=1e-5,
            rtol=1e-5
        )

        torch.testing.assert_close(
            optimized[:, :, 0, :],
            x[:, :, 0, :],
            atol=1e-6,
            rtol=1e-6
        )

        torch.testing.assert_close(
            optimized.norm(dim=-1),
            x.norm(dim=-1),
            atol=1e-5,
            rtol=1e-5
        )

    def test_precomputed_rope_position_offset(self):

        rope_tables = build_rope_tables(
            context_length=8,
            head_dim=4
        )

        x = torch.arange(
            8 * 4,
            dtype=torch.float32
        ).reshape(1, 1, 8, 4)

        original = apply_rope(x)

        partial_x = x[:, :, 5:7, :]

        optimized = apply_precomputed_rope(
            partial_x,
            rope_tables,
            position_offset=5
        )

        expected = original[:, :, 5:7, :]

        self.assertEqual(
            optimized.shape,
            (1, 1, 2, 4)
        )

        torch.testing.assert_close(
            optimized,
            expected,
            atol=1e-5,
            rtol=1e-5
        )

        final_position = apply_precomputed_rope(
            x[:, :, 7:8, :],
            rope_tables,
            position_offset=7
        )

        torch.testing.assert_close(
            final_position,
            original[:, :, 7:8, :],
            atol=1e-5,
            rtol=1e-5
        )

        with self.assertRaisesRegex(
            ValueError,
            "RoPE position exceeds table capacity"
        ):

            apply_precomputed_rope(
                partial_x,
                rope_tables,
                position_offset=7
            )

        with self.assertRaisesRegex(
            ValueError,
            "RoPE position exceeds table capacity"
        ):

            apply_precomputed_rope(
                partial_x,
                rope_tables,
                position_offset=-1
            )

    def test_precomputed_rope_model_integration(self):

        config = dict(
            MODEL_CONFIG,
            vocab_size=16,
            d_model=16,
            num_heads=2,
            transformer_blocks=2,
            context_length=8
        )

        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(42)

            model = LifeLMGPT(config)

            model.eval()

        self.assertEqual(
            model.rope_cos.shape,
            (8, 4)
        )

        self.assertEqual(
            model.rope_sin.shape,
            (8, 4)
        )

        buffers = dict(model.named_buffers())

        self.assertIn("rope_cos", buffers)

        self.assertIn("rope_sin", buffers)

        self.assertFalse(model.rope_cos.requires_grad)

        self.assertFalse(model.rope_sin.requires_grad)

        state_dict = model.state_dict()

        self.assertNotIn("rope_cos", state_dict)

        self.assertNotIn("rope_sin", state_dict)

        input_ids = torch.tensor([
            [1, 2, 3],
            [4, 5, 6]
        ], dtype=torch.long)

        with torch.inference_mode():

            original_logits = model(input_ids)

            with patch(
                "lifelm_v02_week_3.transformer.build_rope_tables"
            ) as table_builder:

                with patch(
                    "lifelm_v02_week_3.transformer.apply_precomputed_rope",
                    wraps=apply_precomputed_rope
                ) as rotation_function:

                    optimized_logits = model(
                        input_ids,
                        use_precomputed_rope=True
                    )

                    optimized_last_logits = model(
                        input_ids,
                        last_token_only=True,
                        use_precomputed_rope=True
                    )

                    self.assertEqual(
                        rotation_function.call_count,
                        8
                    )

                table_builder.assert_not_called()

        self.assertEqual(
            optimized_logits.shape,
            (2, 3, 16)
        )

        self.assertEqual(
            optimized_last_logits.shape,
            (2, 1, 16)
        )

        torch.testing.assert_close(
            optimized_logits,
            original_logits,
            atol=1e-4,
            rtol=1e-4
        )

        torch.testing.assert_close(
            optimized_last_logits,
            original_logits[:, -1:, :],
            atol=1e-4,
            rtol=1e-4
        )

    def make_kv_test_model(self):

        config = dict(
            MODEL_CONFIG,
            vocab_size=16,
            d_model=16,
            num_heads=2,
            transformer_blocks=2,
            context_length=8
        )

        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(42)

            model = LifeLMGPT(config)

            model.eval()

        return model

    def test_kv_cache_prefill(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        with torch.inference_mode():

            original_logits = model(input_ids)

            cached_logits, kv_cache = model(
                input_ids,
                use_cache=True
            )

        self.assertEqual(
            cached_logits.shape,
            (1, 3, 16)
        )

        self.assertEqual(len(kv_cache), 2)

        for k, v in kv_cache:

            self.assertEqual(
                k.shape,
                (1, 2, 3, 8)
            )

            self.assertEqual(
                v.shape,
                (1, 2, 3, 8)
            )

            self.assertEqual(k.dtype, torch.float32)

            self.assertEqual(v.dtype, torch.float32)

            self.assertFalse(k.requires_grad)

            self.assertFalse(v.requires_grad)

        torch.testing.assert_close(
            cached_logits,
            original_logits,
            atol=1e-4,
            rtol=1e-4
        )

    def test_kv_cache_sequential_decoding(self):

        model = self.make_kv_test_model()

        full_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        with torch.inference_mode():

            logits, kv_cache = model(
                full_ids,
                use_cache=True,
                last_token_only=True
            )

            for token_id in [4, 5, 6]:

                new_token = torch.tensor(
                    [[token_id]],
                    dtype=torch.long
                )

                previous_cache = kv_cache

                previous_length = full_ids.shape[1]

                full_ids = torch.cat(
                    (full_ids, new_token),
                    dim=1
                )

                reference_logits = model(
                    full_ids,
                    last_token_only=True
                )

                cached_logits, kv_cache = model(
                    new_token,
                    use_cache=True,
                    last_token_only=True,
                    kv_cache=previous_cache
                )

                self.assertEqual(
                    cached_logits.shape,
                    (1, 1, 16)
                )

                self.assertEqual(len(kv_cache), 2)

                torch.testing.assert_close(
                    cached_logits,
                    reference_logits,
                    atol=1e-4,
                    rtol=1e-4
                )

                for layer_index in range(2):

                    old_k, old_v = previous_cache[layer_index]

                    new_k, new_v = kv_cache[layer_index]

                    self.assertEqual(
                        old_k.shape,
                        (1, 2, previous_length, 8)
                    )

                    self.assertEqual(
                        old_v.shape,
                        (1, 2, previous_length, 8)
                    )

                    self.assertEqual(
                        new_k.shape,
                        (1, 2, previous_length + 1, 8)
                    )

                    self.assertEqual(
                        new_v.shape,
                        (1, 2, previous_length + 1, 8)
                    )

                    torch.testing.assert_close(
                        new_k[:, :, :previous_length, :],
                        old_k,
                        atol=0,
                        rtol=0
                    )

                    torch.testing.assert_close(
                        new_v[:, :, :previous_length, :],
                        old_v,
                        atol=0,
                        rtol=0
                    )

    def test_kv_cache_context_boundary(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7]],
            dtype=torch.long
        )

        new_token = torch.tensor(
            [[8]],
            dtype=torch.long
        )

        with torch.inference_mode():

            logits, kv_cache = model(
                input_ids,
                use_cache=True
            )

            logits, kv_cache = model(
                new_token,
                use_cache=True,
                kv_cache=kv_cache
            )

            for k, v in kv_cache:

                self.assertEqual(
                    k.shape,
                    (1, 2, 8, 8)
                )

                self.assertEqual(
                    v.shape,
                    (1, 2, 8, 8)
                )

            with self.assertRaisesRegex(
                ValueError,
                "Input exceeds Maximum Context Length"
            ):

                model(
                    new_token,
                    use_cache=True,
                    kv_cache=kv_cache
                )

    def test_kv_cache_invalid_settings(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        new_token = torch.tensor(
            [[4]],
            dtype=torch.long
        )

        with torch.inference_mode():

            logits, kv_cache = model(
                input_ids,
                use_cache=True
            )

            with self.assertRaisesRegex(
                ValueError,
                "Providing a KV cache requires use_cache=True"
            ):

                model(
                    new_token,
                    kv_cache=kv_cache
                )

            with self.assertRaisesRegex(
                ValueError,
                "Cached decoding requires one new token"
            ):

                model(
                    input_ids,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            with self.assertRaisesRegex(
                ValueError,
                "use_cache must be a boolean"
            ):

                model(
                    input_ids,
                    use_cache="yes"
                )

            model.train()

            with self.assertRaisesRegex(
                ValueError,
                "KV caching requires evaluation mode"
            ):

                model(
                    input_ids,
                    use_cache=True
                )

            model.eval()

    def test_kv_cache_invalid_structure(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        new_token = torch.tensor(
            [[4]],
            dtype=torch.long
        )

        with torch.inference_mode():

            logits, kv_cache = model(
                input_ids,
                use_cache=True
            )

            k0, v0 = kv_cache[0]

            k1, v1 = kv_cache[1]

            invalid_cases = [

                (
                    "invalid",
                    "KV cache must be a list or tuple"
                ),

                (
                    [kv_cache[0]],
                    "Incorrect number of KV cache layers"
                ),

                (
                    [(k0,), (k1, v1)],
                    "Layer cache must contain K and V"
                ),

                (
                    [(k0, v0[:, :, :2, :]), (k1, v1)],
                    "Cached K and V shapes must match"
                ),

                (
                    [
                        (k0[:, :1, :, :], v0[:, :1, :, :]),
                        (k1, v1)
                    ],
                    "Incorrect KV cache dimensions"
                ),

                (
                    [
                        (k0.double(), v0.double()),
                        (k1, v1)
                    ],
                    "KV cache dtype mismatch"
                ),

                (
                    [
                        (k0[:, :, :0, :], v0[:, :, :0, :]),
                        (k1, v1)
                    ],
                    "KV cache cannot contain zero positions"
                ),

                (
                    [
                        (k0[:, :, :2, :], v0[:, :, :2, :]),
                        (k1, v1)
                    ],
                    "KV cache layers have different sequence lengths"
                )
            ]

            for invalid_cache, expected_error in invalid_cases:

                with self.subTest(error=expected_error):

                    with self.assertRaisesRegex(
                        ValueError,
                        expected_error
                    ):

                        model(
                            new_token,
                            use_cache=True,
                            kv_cache=invalid_cache
                        )

    def test_preallocated_cache_creation(self):

        model = self.make_kv_test_model()

        with torch.inference_mode():

            kv_cache = PreallocatedKVCache(model)

            self.assertIs(kv_cache.model, model)

            self.assertEqual(kv_cache.capacity, 8)

            self.assertEqual(kv_cache.length, 0)

            self.assertTrue(kv_cache.valid)

            self.assertEqual(len(kv_cache.layers), 2)

            for k_buffer, v_buffer in kv_cache.layers:

                self.assertEqual(
                    k_buffer.shape,
                    (1, 2, 8, 8)
                )

                self.assertEqual(
                    v_buffer.shape,
                    (1, 2, 8, 8)
                )

                self.assertEqual(k_buffer.dtype, torch.float32)

                self.assertEqual(v_buffer.dtype, torch.float32)

                self.assertFalse(k_buffer.requires_grad)

                self.assertFalse(v_buffer.requires_grad)

                self.assertNotEqual(
                    k_buffer.data_ptr(),
                    v_buffer.data_ptr()
                )

    def test_preallocated_cache_prefill(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        with torch.inference_mode():

            kv_cache = PreallocatedKVCache(model)

            for k_buffer, v_buffer in kv_cache.layers:

                k_buffer.fill_(float("nan"))

                v_buffer.fill_(float("nan"))

            reference_logits = model(input_ids)

            dynamic_logits, dynamic_cache = model(
                input_ids,
                use_cache=True
            )

            cached_logits, returned_cache = model(
                input_ids,
                use_cache=True,
                kv_cache=kv_cache
            )

            self.assertIs(returned_cache, kv_cache)

            self.assertEqual(kv_cache.length, 3)

            self.assertTrue(kv_cache.valid)

            self.assertEqual(
                cached_logits.shape,
                (1, 3, 16)
            )

            torch.testing.assert_close(
                cached_logits,
                reference_logits,
                atol=1e-4,
                rtol=1e-4
            )

            torch.testing.assert_close(
                cached_logits,
                dynamic_logits,
                atol=1e-4,
                rtol=1e-4
            )

            for layer_index in range(2):

                k_buffer, v_buffer = kv_cache.layers[layer_index]

                dynamic_k, dynamic_v = dynamic_cache[layer_index]

                torch.testing.assert_close(
                    k_buffer[:, :, :3, :],
                    dynamic_k,
                    atol=1e-4,
                    rtol=1e-4
                )

                torch.testing.assert_close(
                    v_buffer[:, :, :3, :],
                    dynamic_v,
                    atol=1e-4,
                    rtol=1e-4
                )

                self.assertTrue(
                    torch.isnan(k_buffer[:, :, 3:, :]).all().item()
                )

                self.assertTrue(
                    torch.isnan(v_buffer[:, :, 3:, :]).all().item()
                )

    def test_preallocated_cache_sequential_decoding(self):

        model = self.make_kv_test_model()

        full_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        with torch.inference_mode():

            kv_cache = PreallocatedKVCache(model)

            original_buffers = list(kv_cache.layers)

            original_addresses = [
                (k.data_ptr(), v.data_ptr())
                for k, v in kv_cache.layers
            ]

            logits, kv_cache = model(
                full_ids,
                use_cache=True,
                last_token_only=True,
                kv_cache=kv_cache
            )

            logits, dynamic_cache = model(
                full_ids,
                use_cache=True,
                last_token_only=True
            )

            for token_id in [4, 5, 6]:

                previous_length = kv_cache.length

                previous_values = [

                    (
                        k[:, :, :previous_length, :].clone(),
                        v[:, :, :previous_length, :].clone()
                    )

                    for k, v in kv_cache.layers
                ]

                new_token = torch.tensor(
                    [[token_id]],
                    dtype=torch.long
                )

                full_ids = torch.cat(
                    (full_ids, new_token),
                    dim=1
                )

                reference_logits = model(
                    full_ids,
                    last_token_only=True
                )

                dynamic_logits, dynamic_cache = model(
                    new_token,
                    use_cache=True,
                    last_token_only=True,
                    kv_cache=dynamic_cache
                )

                cached_logits, returned_cache = model(
                    new_token,
                    use_cache=True,
                    last_token_only=True,
                    kv_cache=kv_cache
                )

                self.assertIs(returned_cache, kv_cache)

                self.assertEqual(
                    kv_cache.length,
                    previous_length + 1
                )

                self.assertTrue(kv_cache.valid)

                torch.testing.assert_close(
                    cached_logits,
                    reference_logits,
                    atol=1e-4,
                    rtol=1e-4
                )

                torch.testing.assert_close(
                    cached_logits,
                    dynamic_logits,
                    atol=1e-4,
                    rtol=1e-4
                )

                for layer_index in range(2):

                    k_buffer, v_buffer = kv_cache.layers[layer_index]

                    original_k, original_v = original_buffers[layer_index]

                    old_k, old_v = previous_values[layer_index]

                    dynamic_k, dynamic_v = dynamic_cache[layer_index]

                    self.assertIs(k_buffer, original_k)

                    self.assertIs(v_buffer, original_v)

                    self.assertEqual(
                        (k_buffer.data_ptr(), v_buffer.data_ptr()),
                        original_addresses[layer_index]
                    )

                    self.assertEqual(
                        k_buffer.shape,
                        (1, 2, 8, 8)
                    )

                    self.assertEqual(
                        v_buffer.shape,
                        (1, 2, 8, 8)
                    )

                    torch.testing.assert_close(
                        k_buffer[:, :, :previous_length, :],
                        old_k,
                        atol=0,
                        rtol=0
                    )

                    torch.testing.assert_close(
                        v_buffer[:, :, :previous_length, :],
                        old_v,
                        atol=0,
                        rtol=0
                    )

                    torch.testing.assert_close(
                        k_buffer[:, :, :kv_cache.length, :],
                        dynamic_k,
                        atol=1e-4,
                        rtol=1e-4
                    )

                    torch.testing.assert_close(
                        v_buffer[:, :, :kv_cache.length, :],
                        dynamic_v,
                        atol=1e-4,
                        rtol=1e-4
                    )

    def test_preallocated_cache_capacity_boundary(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        new_token = torch.tensor(
            [[4]],
            dtype=torch.long
        )

        with torch.inference_mode():

            kv_cache = PreallocatedKVCache(
                model,
                capacity=4
            )

            logits, kv_cache = model(
                input_ids,
                use_cache=True,
                kv_cache=kv_cache
            )

            self.assertEqual(kv_cache.length, 3)

            logits, kv_cache = model(
                new_token,
                use_cache=True,
                kv_cache=kv_cache
            )

            self.assertEqual(kv_cache.length, 4)

            self.assertTrue(kv_cache.valid)

            with self.assertRaisesRegex(
                ValueError,
                "Input exceeds KV cache capacity"
            ):

                model(
                    new_token,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            self.assertEqual(kv_cache.length, 4)

            self.assertTrue(kv_cache.valid)

    def test_preallocated_cache_invalid_settings(self):

        model = self.make_kv_test_model()

        other_model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        new_token = torch.tensor(
            [[4]],
            dtype=torch.long
        )

        with self.assertRaisesRegex(
            ValueError,
            "Preallocated cache requires inference mode"
        ):

            PreallocatedKVCache(model)

        with torch.inference_mode():

            for capacity in [0, -1, 9, 2.5, True]:

                with self.subTest(capacity=capacity):

                    with self.assertRaisesRegex(
                        ValueError,
                        "Invalid cache capacity"
                    ):

                        PreallocatedKVCache(
                            model,
                            capacity=capacity
                        )

            with self.assertRaisesRegex(
                ValueError,
                "Invalid cache batch size"
            ):

                PreallocatedKVCache(
                    model,
                    batch_size=0
                )

            kv_cache = PreallocatedKVCache(model)

            with self.assertRaisesRegex(
                ValueError,
                "Preallocated cache belongs to another model"
            ):

                other_model(
                    input_ids,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            logits, kv_cache = model(
                input_ids,
                use_cache=True,
                kv_cache=kv_cache
            )

            with self.assertRaisesRegex(
                ValueError,
                "Cached decoding requires one new token"
            ):

                model(
                    input_ids,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            self.assertEqual(kv_cache.length, 3)

            self.assertTrue(kv_cache.valid)

            kv_cache.length = 9

            with self.assertRaisesRegex(
                ValueError,
                "Invalid preallocated cache length"
            ):

                model(
                    new_token,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            kv_cache.length = 3

            kv_cache.capacity = 7

            with self.assertRaisesRegex(
                ValueError,
                "Preallocated cache capacity mismatch"
            ):

                model(
                    new_token,
                    use_cache=True,
                    kv_cache=kv_cache
                )

            kv_cache.capacity = 8

        with self.assertRaisesRegex(
            ValueError,
            "Preallocated cache requires inference mode"
        ):

            model(
                new_token,
                use_cache=True,
                kv_cache=kv_cache
            )

    def test_preallocated_cache_failed_update(self):

        model = self.make_kv_test_model()

        input_ids = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long
        )

        new_token = torch.tensor(
            [[4]],
            dtype=torch.long
        )

        with torch.inference_mode():

            kv_cache = PreallocatedKVCache(model)

            for k_buffer, v_buffer in kv_cache.layers:

                k_buffer.fill_(float("nan"))

                v_buffer.fill_(float("nan"))

            logits, kv_cache = model(
                input_ids,
                use_cache=True,
                kv_cache=kv_cache
            )

            self.assertEqual(kv_cache.length, 3)

            self.assertTrue(kv_cache.valid)

            with patch.object(
                model.blocks[1],
                "forward",
                side_effect=RuntimeError(
                    "Simulated block failure"
                )
            ):

                with self.assertRaisesRegex(
                    RuntimeError,
                    "Simulated block failure"
                ):

                    model(
                        new_token,
                        use_cache=True,
                        kv_cache=kv_cache
                    )

            self.assertFalse(kv_cache.valid)

            self.assertEqual(kv_cache.length, 3)

            first_k, first_v = kv_cache.layers[0]

            second_k, second_v = kv_cache.layers[1]

            self.assertTrue(
                torch.isfinite(first_k[:, :, 3, :]).all().item()
            )

            self.assertTrue(
                torch.isfinite(first_v[:, :, 3, :]).all().item()
            )

            self.assertTrue(
                torch.isnan(second_k[:, :, 3, :]).all().item()
            )

            self.assertTrue(
                torch.isnan(second_v[:, :, 3, :]).all().item()
            )

            with self.assertRaisesRegex(
                ValueError,
                "Preallocated cache is no longer valid"
            ):

                model(
                    new_token,
                    use_cache=True,
                    kv_cache=kv_cache
                )

    def test_optimized_generation(self):

        model = self.make_kv_test_model()

        with patch(
            "lifelm_v02_week_3.inference.engine.sample_next",
            side_effect=[4, 5, 6]
        ):

            with patch.object(
                model,
                "forward",
                wraps=model.forward
            ) as forward:

                generated_ids, reason = generate_ids(
                    model=model,
                    prompt_ids=[1, 2, 3],
                    context_length=8,
                    max_new_tokens=3,
                    use_optimized=True
                )

                self.assertEqual(generated_ids, [4, 5, 6])

                self.assertEqual(reason, "max_tokens")

                self.assertEqual(forward.call_count, 3)

                self.assertEqual(
                    forward.call_args_list[0].args[0].shape,
                    (1, 3)
                )

                self.assertEqual(
                    forward.call_args_list[1].args[0].shape,
                    (1, 1)
                )

                self.assertEqual(
                    forward.call_args_list[2].args[0].shape,
                    (1, 1)
                )

    def test_optimized_generation_equivalence(self):

        model = self.make_kv_test_model()

        original_ids, original_reason = generate_ids(
            model=model,
            prompt_ids=[1, 2, 3],
            context_length=8,
            max_new_tokens=3,
            temperature=0,
            use_optimized=False
        )

        optimized_ids, optimized_reason = generate_ids(
            model=model,
            prompt_ids=[1, 2, 3],
            context_length=8,
            max_new_tokens=3,
            temperature=0,
            use_optimized=True
        )

        self.assertEqual(original_ids, optimized_ids)

        self.assertEqual(original_reason, optimized_reason)

    def test_manual_quantization(self):

        weights = torch.tensor([
            [-0.80, -0.20, 0.40, 0.60],
            [-0.08,  0.02, 0.04, 0.06],
            [ 0.00,  0.00, 0.00, 0.00]
        ])

        quantized, scales = quantize_weights_per_channel(
            weights
        )

        reconstructed = dequantize_weights_per_channel(
            quantized,
            scales
        )

        self.assertEqual(quantized.dtype, torch.int8)
        self.assertEqual(scales.shape, (3, 1))

        error = (weights - reconstructed).abs()

        self.assertTrue(
            torch.all(error <= scales / 2 + 1e-7)
        )

        self.assertTrue(
            torch.equal(reconstructed[2], weights[2])
        )

    def test_dynamic_quantized_linear(self):

        linear = torch.nn.Linear(2, 2, bias=False)

        with torch.no_grad():
            linear.weight.copy_(torch.tensor([
                [0.40, 0.80],
                [-0.08, 0.04]
            ]))

        linear.eval()

        quantized_linear = quantize_linear_dynamic(linear)

        x = torch.tensor([[0.5, 1.0]])

        with torch.inference_mode():
            original_output = linear(x)
            quantized_output = quantized_linear(x)

        self.assertEqual(
            quantized_linear.weight().dtype,
            torch.qint8
        )

        self.assertEqual(linear.weight.dtype, torch.float32)
        self.assertEqual(quantized_output.dtype, torch.float32)

        torch.testing.assert_close(
            original_output,
            quantized_output,
            atol=0.02,
            rtol=0
        )

        print("\nBackend:", torch.backends.quantized.engine)
        print("FP32 output:", original_output)
        print("INT8 output:", quantized_output)

    def test_dynamic_quantized_model(self):

        model = self.make_kv_test_model()

        quantized_model = quantize_model_dynamic(model)

        quantized_layers = [
            module
            for module in quantized_model.blocks.modules()
            if isinstance(
                module,
                torch.ao.nn.quantized.dynamic.Linear
            )
        ]

        self.assertEqual(
            len(quantized_layers),
            len(model.blocks) * 7
        )

        self.assertIsInstance(
            quantized_model.lm_head,
            torch.nn.Linear
        )

        input_ids = torch.tensor([[1, 2, 3]])

        with torch.inference_mode():
            original_logits = model(input_ids)
            quantized_logits = quantized_model(input_ids)

        self.assertEqual(
            original_logits.shape,
            quantized_logits.shape
        )

        self.assertEqual(
            quantized_logits.dtype,
            torch.float32
        )

        self.assertTrue(
            torch.isfinite(quantized_logits).all()
        )

    def test_quantized_model_cache(self):

        model = self.make_kv_test_model()

        quantized_model = quantize_model_dynamic(model)

        with torch.inference_mode():

            cache = PreallocatedKVCache(
                quantized_model,
                batch_size=1,
                capacity=8
            )

            logits, cache = quantized_model(
                torch.tensor([[1, 2, 3]]),
                last_token_only=True,
                use_cache=True,
                kv_cache=cache
            )

            self.assertEqual(cache.length, 3)

            logits, cache = quantized_model(
                torch.tensor([[4]]),
                last_token_only=True,
                use_cache=True,
                kv_cache=cache
            )

            self.assertEqual(cache.length, 4)

            self.assertEqual(
                logits.shape,
                (1, 1, 16)
            )

            self.assertTrue(
                torch.isfinite(logits).all()
            )

    def test_quantized_checkpoint_roundtrip(self):

        model = self.make_kv_test_model()

        quantized_model = quantize_model_dynamic(model)

        with TemporaryDirectory() as directory:

            path = Path(directory) / "model_int8.pt"

            save_quantized_model(
                quantized_model,
                path,
                source_sha256="a" * 64,
                tokenizer_sha256="b" * 64
            )

            loaded_model = load_quantized_model(
                path,
                model_factory=type(model)
            )

            input_ids = torch.tensor([[1, 2, 3]])

            with torch.inference_mode():

                original_logits = quantized_model(input_ids)

                loaded_logits = loaded_model(input_ids)

            torch.testing.assert_close(
                original_logits,
                loaded_logits,
                atol=0,
                rtol=0
            )

    def test_quantized_lm_head(self):

        model = self.make_kv_test_model()

        quantized_model = quantize_model_dynamic(
            model,
            quantize_lm_head=True
        )

        self.assertIsInstance(
            quantized_model.lm_head,
            torch.ao.nn.quantized.dynamic.Linear
        )

        self.assertIsInstance(
            model.lm_head,
            torch.nn.Linear
        )

        input_ids = torch.tensor([[1, 2, 3]])

        with torch.inference_mode():

            logits = quantized_model(input_ids)

        self.assertEqual(logits.shape, (1, 3, 16))

        self.assertEqual(logits.dtype, torch.float32)

        self.assertTrue(torch.isfinite(logits).all())

        with TemporaryDirectory() as directory:

            path = Path(directory) / "model_int8_head.pt"

            save_quantized_model(
                quantized_model,
                path,
                source_sha256="a" * 64,
                tokenizer_sha256="b" * 64
            )

            loaded_model = load_quantized_model(
                path,
                model_factory=type(model)
            )

            with torch.inference_mode():

                loaded_logits = loaded_model(input_ids)

            torch.testing.assert_close(
                logits,
                loaded_logits,
                atol=0,
                rtol=0
            )

    def test_measure_generation(self):

        model = self.make_kv_test_model()

        with patch(
            "lifelm_v02_week_3.inference.engine.sample_next",
            side_effect=[4, 5, 6]
        ):

            ids, reason, metrics = measure_generation(
                model=model,
                prompt_ids=[1, 2, 3],
                context_length=8,
                max_new_tokens=3,
                use_optimized=True
            )

        self.assertEqual(ids, [4, 5, 6])
        self.assertEqual(reason, "max_tokens")

        self.assertEqual(metrics["generated_tokens"], 3)

        self.assertGreater(metrics["prefill_seconds"], 0)

        self.assertGreaterEqual(
            metrics["ttft_seconds"],
            metrics["prefill_seconds"]
        )

        self.assertGreaterEqual(
            metrics["total_seconds"],
            metrics["ttft_seconds"]
        )

        self.assertGreater(metrics["tokens_per_second"], 0)

        self.assertGreater(
            metrics["decode_tokens_per_second"], 0
        )

        self.assertAlmostEqual(
            metrics["total_seconds"],
            metrics["ttft_seconds"] + metrics["decode_seconds"]
        )

        self.assertGreater(metrics["peak_rss_mib"], 0)

    def test_measure_generation_zero_tokens(self):

        model = self.make_kv_test_model()

        ids, reason, metrics = measure_generation(
            model=model,
            prompt_ids=[1, 2, 3],
            context_length=8,
            max_new_tokens=0,
            use_optimized=True
        )

        self.assertEqual(ids, [])

        self.assertEqual(metrics["generated_tokens"], 0)

        self.assertIsNone(metrics["prefill_seconds"])
        self.assertIsNone(metrics["ttft_seconds"])
        self.assertIsNone(metrics["decode_seconds"])

        self.assertIsNone(
            metrics["decode_tokens_per_second"]
        )

        self.assertEqual(metrics["tokens_per_second"], 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
