"""Focused regressions for the December 2026 LifeLM backend campaign."""
from dataclasses import replace
from decimal import Decimal, getcontext
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lifelm_v02_week_3.inference import app, research
from lifelm_v02_week_3.inference.calculator import CalculatorConfig, Exactness, calculate
from lifelm_v02_week_3.inference.candidates import assess_candidate, rank_candidates, score_token_ids
from lifelm_v02_week_3.inference.config import config_from_json, config_to_json, get_preset, validate_config
from lifelm_v02_week_3.inference.context import ConversationConfig, ConversationHistory, TruncationBehavior, pack_chat_history
from lifelm_v02_week_3.inference.documents import chunk_text
from lifelm_v02_week_3.inference.engine import AdaptiveRepetition, generate_ids, generate_text
from lifelm_v02_week_3.inference.lookup import DocumentIndex, LookupConfig, lookup
from lifelm_v02_week_3.inference.math_tools import mathematical_tool
from lifelm_v02_week_3.inference.routing import RoutingConfig, route_input
from lifelm_v02_week_3.inference.sampling import ConstraintError, apply_no_repeat_ngram, sample_next
from lifelm_v02_week_3.transformer import LifeLMGPT


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i)

    def get_vocab_size(self):
        return 256


TOKENIZER = CharacterTokenizer()


class ScriptedModel:
    def __init__(self, tokens):
        self.tokens = iter(tokens)

    def __call__(self, input_ids):
        logits = torch.full((1, input_ids.shape[1], 256), -20.0)
        logits[0, -1, next(self.tokens)] = 12
        return logits


class FixedModel:
    def __call__(self, ids):
        logits = torch.zeros((1, ids.shape[1], 256))
        logits[0, -1, 65:68] = torch.tensor([7.0, 6.0, 5.0])
        return logits


def fake_assets(model):
    return (model, TOKENIZER, {"context_length": 2048}, 0, app.get_model_metadata("fcl03_final"))


def fixture_index(documents, **options):
    index = DocumentIndex(LookupConfig(**options))
    for source, content in documents.items():
        index.chunks.extend(chunk_text(content, source, index.config.chunk_size, index.config.chunk_overlap))
    index.document_texts = [chunk["text"] for chunk in index.chunks]
    index.source_paths = [chunk["source"] for chunk in index.chunks]
    return index


class ArithmeticRegression(unittest.TestCase):
    def test_exact_arithmetic(self):
        cases = {"2+3*4": 14, "(2+3)*4": 20, "-2^2": -4, "(-2)^2": 4, "2^3^2": 512,
                 "2^-3": Fraction(1, 8), "3^-1": Fraction(1, 3), "(-2)^-3": Fraction(-1, 8),
                 "0.1+0.2": Fraction(3, 10), "3/4+5/6": Fraction(19, 12),
                 "75% of 4200": 3150, "sqrt(81)": 9, "sqrt(1/4)": Fraction(1, 2),
                 "ln(1)": 0, "log10(1000)": 3, "exp(0)": 1, "(4/9)^(1/2)": Fraction(2, 3), "(-8)^(1/3)": -2, "(8/27)^(-1/3)": Fraction(3, 2)}
        for query, wanted in cases.items():
            with self.subTest(query=query):
                result = calculate(query)
                self.assertFalse(result.is_error(), result.error)
                self.assertEqual(result.value, wanted)
                self.assertNotEqual(result.exactness, Exactness.APPROXIMATE)

    def test_decimal_accuracy_and_rounding(self):
        before = (getcontext().prec, getcontext().rounding)
        for expression in ("sqrt(2)", "ln(2)", "log10(2)", "exp(1)"):
            low = calculate(expression, CalculatorConfig(decimal_precision=12))
            high = calculate(expression, CalculatorConfig(decimal_precision=48))
            self.assertEqual(low.exactness, Exactness.APPROXIMATE)
            self.assertEqual(len(low.value.as_tuple().digits), 12)
            self.assertEqual(len(high.value.as_tuple().digits), 48)
            self.assertNotEqual(low.value, high.value)
        self.assertEqual((getcontext().prec, getcontext().rounding), before)
        for mode, expected in (("ROUND_HALF_EVEN", "2"), ("ROUND_HALF_UP", "3"),
                               ("ROUND_DOWN", "2"), ("ROUND_UP", "3")):
            formatted = calculate("5/2", CalculatorConfig(decimal_places=0, rounding_mode=mode)).formatted_output
            self.assertIn(f"≈ {expected}", formatted)
        self.assertGreater(calculate("exp(1000)").value, Decimal("1e400"))
        self.assertIn("binary64", calculate("sin(1)").formatted_output)

    def test_domains_and_resource_bounds(self):
        cases = {"1/0": "DIVISION_BY_ZERO", "sqrt(-1)": "INVALID_SQRT_DOMAIN",
                 "ln(0)": "INVALID_LOG_DOMAIN", "0^-2": "INVALID_POWER", "2^1001": "EXPONENT_TOO_LARGE",
                 "2^2^20": "EXPONENT_TOO_LARGE", "(1/123456789)^1000*0": "RESULT_TOO_LARGE"}
        for expr, error in cases.items():
            self.assertEqual(calculate(expr).error_code, error)
        for expr in ("(" * 21 + "2" + ")" * 21, "1.2.3", "2+", "object.attr", "import os",
                     "2" * 51, "exp(1001)", "(-1)^0.3"):
            self.assertTrue(calculate(expr).is_error(), expr)

    def test_route_commands_and_natural_math(self):
        strict = RoutingConfig(native_only_mode=True)
        for query in ("/help", "  /RESET\t", "/quit", "/settings", "/config"):
            self.assertEqual(route_input(query, strict).route.value, "command")
        for query, code in (("/unknown", "UNKNOWN_COMMAND"), ("/calc", "EMPTY_EXPRESSION"),
                            ("/lookup ", "EMPTY_LOOKUP"), ("/calc2", "UNKNOWN_COMMAND"),
                            ("/reset 2", "INVALID_COMMAND_ARGUMENT")):
            self.assertEqual(route_input(query).error_code, code)
        self.assertEqual(route_input("/calc 2+3", strict).error_code, "TOOL_DISABLED")
        self.assertEqual(route_input("/lookup room", strict).error_code, "TOOL_DISABLED")
        self.assertEqual(route_input("/calc 2+3", RoutingConfig(calculator_enabled=False)).error_code, "CALCULATOR_DISABLED")
        self.assertEqual(route_input("/calc 2+3", RoutingConfig(explicit_calculator_command=False)).error_code, "CALCULATOR_DISABLED")
        self.assertEqual(route_input("/lookup room", RoutingConfig(lookup_enabled=False)).error_code, "LOOKUP_DISABLED")
        for query in ("calculate the gradient", "Explain the loss function", "a 2×3 matrix"):
            self.assertEqual(route_input(query).route.value, "native")
        for query, expected in (("What is 15 percent of 600?", 90), ("Divide 25 by 5", 5),
                                ("Multiply 12 by 7", 84), ("Subtract 7 from 19", 12),
                                ("Calculate the square root of 81", 9), (" /CALC\t3×4−1 ", 11)):
            decision = route_input(query)
            self.assertEqual(decision.route.value, "calculator")
            self.assertEqual(calculate(decision.normalized_input).value, expected)
        self.assertEqual(route_input("/calc 1/0").route.value, "calculator")
        for opts in ({"auto_routing_enabled": False}, {"auto_calculator_detection": False}):
            self.assertEqual(route_input("2+3", RoutingConfig(**opts)).route.value, "native")
        self.assertEqual(route_input("x", RoutingConfig(explicit_route_override="lookup")).route.value, "lookup")

    def test_advanced_algebra(self):
        for equation, status, roots in (
            ("2x+3=11", "unique", ["4"]), ("x²-5x+6=0", "two_roots", ["2", "3"]),
            ("x^2-2x+1=0", "repeated_root", ["1"]), ("x^2+1=0", "no_real_roots", []),
            ("x=x+1", "no_solution", []), ("x=x", "infinite_solutions", []),
        ):
            result = mathematical_tool(json.dumps({"op": "solve", "equation": equation}))
            self.assertEqual(result["value"]["status"], status)
            self.assertEqual(result["value"]["roots"], roots)
        self.assertEqual(mathematical_tool('{"op":"evaluate_polynomial","polynomial":"2x^2+1","x":"2"}')["value"]["value"], "9")
        self.assertEqual(mathematical_tool('{"op":"differentiate","polynomial":"2x^2+1"}')["value"]["coefficients_ascending"], ["0", "4"])
        for equation in ("x^3=0", "x*y=1", "x++1=2", "x^500=0"):
            self.assertFalse(mathematical_tool(json.dumps({"op": "solve", "equation": equation}))["success"])

    def test_statistics_conversions_vectors_and_matrices(self):
        def run(op, **fields):
            return mathematical_tool(json.dumps({"op": op, **fields}))

        stats = run("statistics", values=[-1, -1, 1, 1])["value"]
        self.assertEqual((stats["count"], stats["mean"], stats["modes"], stats["population_variance"], stats["sample_variance"]),
                         (4, "0", ["-1", "1"], "1", "4/3"))
        self.assertIsNone(run("statistics", values=[7])["value"]["sample_variance"])
        self.assertFalse(run("statistics", values=[])["success"])
        self.assertFalse(run("statistics", values=[1.1])["success"])
        for value, src, dst, expected in ((32, "F", "C", "0"), (100, "C", "F", "212"), (1, "MiB", "B", "1048576"),
                                          (1, "MB", "B", "1000000"), (1, "m", "cm", "100"), (1, "kg", "g", "1000"),
                                          (1, "h", "s", "3600"), (1, "ha", "m2", "10000"), (1, "L", "mL", "1000")):
            self.assertEqual(run("convert", value=value, **{"from": src, "to": dst})["value"], expected)
        self.assertFalse(run("convert", value=1, **{"from": "m", "to": "kg"})["success"])
        self.assertEqual(run("dot", a=[1, 2], b=[3, 4])["value"], "11")
        self.assertEqual(run("vector_add", a=[1, 2], b=[3, 4])["value"], ["4", "6"])
        self.assertEqual(run("vector_subtract", a=[1, 2], b=[3, 4])["value"], ["-2", "-2"])
        self.assertEqual(run("magnitude", a=[3, 4])["value"], 5)
        self.assertEqual(run("cosine", a=[3, 0], b=[4, 0])["value"], "1")
        self.assertFalse(run("cosine", a=[0, 0], b=[1, 2])["success"])
        self.assertFalse(run("matrix_add", a=[[1, 2]], b=[[1], [2]])["success"])
        self.assertEqual(run("matrix_subtract", a=[[4, 3]], b=[[1, 2]])["value"], [["3", "1"]])
        self.assertEqual(run("matrix_add", a=[[4, 3]], b=[[1, 2]])["value"], [["5", "5"]])
        self.assertEqual(run("matrix_multiply", a=[[1, 2]], b=[[1], [2]])["value"], [["5"]])
        self.assertEqual(run("transpose", a=[[1, 2]])["value"], [["1"], ["2"]])
        self.assertEqual(run("determinant", a=[[1, 2], [2, 4]])["value"], "0")
        self.assertEqual(run("determinant", a=[[0, 2], [3, 4]])["value"], "-6")
        self.assertFalse(run("determinant", a=[[1] * 7] * 7)["success"])


class RetrievalAndHistoryRegression(unittest.TestCase):
    def test_property_verification(self):
        for document, expected in (
            ("Fenlow and Ospen share a room. The room is called North Annex.", "related"),
            ("The room fee for Fenlow and Ospen is $150.", "supported"),
            ("The room fee for Fenlow and Ospen is not $150.", "related"),
            ("The room fee for Fenlow and Ospen is $150 or $200.", "related"),
            ("The room fee for Fenlow and Ospen is $150. The room fee for Fenlow and Ospen is $200.", "conflicting"),
            ("The room fee for Fenlow and Ospenian is $150.", "related"),
            ("The room fee for Ansfield is $150. Fenlow and Ospen share a room.", "related"),
            ("Fenlow and Ospen brought 300 dollars for the room fee.", "related"),
        ):
            index = fixture_index({"x.md": document})
            result = lookup("What is the room fee for Fenlow and Ospen?", index=index)
            self.assertEqual(result.status.value, expected)
            self.assertEqual(bool(result.answer), expected == "supported")
        conflict = fixture_index({"a.md": "The fee for Fenlow is $20.", "b.md": "The fee for Fenlow is $40."})
        self.assertEqual(lookup("What is the fee for Fenlow?", index=conflict).status.value, "conflicting")
        self.assertEqual(lookup("What do Fenlow and Ospen have?", index=index).status.value, "related")
        self.assertEqual(lookup("Zzyzx", index=index).status.value, "no_sources")
        self.assertEqual(lookup("What is the fee?", index=fixture_index({})).status.value, "no_sources")

    def test_source_allowlist_offsets_and_search_components(self):
        content = "Gradient descent is a method.\n\nGradient descent reduces a differentiable objective."
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.md").write_text(content)
            (root / "link.md").symlink_to(root / "a.md")
            meta = {"sha256": sha256(content.encode()).hexdigest(), "title": "Gradient descent", "id": "gradient", "topic": "ml"}
            index = DocumentIndex(LookupConfig(phrase_weight=1, title_weight=1, coverage_weight=1,
                                              synonyms=True, max_evidence_tokens=5, categories=("ml",)), root,
                                  {"a.md": meta, "link.md": meta})
            index.add_documents([Path("a.md")])
            for path in (root / "a.md", Path("../a.md"), Path("unknown.md"), Path("link.md")):
                with self.assertRaises(ValueError):
                    index.add_documents([path])
            match = lookup("gradient descent", index=index).excerpts[0]
            self.assertEqual(match.source_id, "gradient#0")
            self.assertEqual(match.text, content[match.start_char:match.end_char])
            self.assertEqual((match.start_word, match.end_word), (0, 5))
            self.assertTrue(all(match.components[key] > 0 for key in ("phrase", "coverage", "title")))
            self.assertTrue(index.search("GD"))
            index.config = replace(index.config, synonyms=False)
            self.assertFalse(index.search("GD"))
            index.config = replace(index.config, categories=("math",))
            self.assertFalse(index.search("gradient descent"))

    def test_bm25_and_display_settings(self):
        docs = {"a.md": "gradient gradient gradient math", "b.md": "gradient " + "other " * 20}
        one = fixture_index(docs, bm25_k1=0, bm25_b=0)
        two = fixture_index(docs, bm25_k1=2, bm25_b=1)
        self.assertNotEqual(one.search("gradient")[0]["score"], two.search("gradient")[0]["score"])
        self.assertFalse(lookup("gradient", index=fixture_index(docs, min_relevance_threshold=90)).excerpts)
        self.assertFalse(lookup("gradient", index=fixture_index(docs, related_excerpt_mode=False)).excerpts)
        self.assertEqual(len(lookup("gradient", index=fixture_index(docs, max_quoted_passages=1)).excerpts), 1)

    def test_hard_history_budget_and_reservation(self):
        for conf in (ConversationConfig(max_previous_turns=0), ConversationConfig(history_token_budget=0),
                     ConversationConfig(history_token_budget=2), ConversationConfig(enabled=False)):
            turns = ConversationHistory(conf)
            turns.add_turn("a long message", "response")
            text, ids, _ = pack_chat_history("current", turns, TOKENIZER, 128, 100)
            self.assertEqual(text, "User: current\nAssistant:")
            self.assertLessEqual(len(ids) + 100, 128)
        history = ConversationHistory(ConversationConfig(history_token_budget=100))
        history.add_turn("one", "first")
        history.add_turn("two", "second")
        text, ids, drop = pack_chat_history("three", history, TOKENIZER, 256, 128)
        self.assertIn("first", text)
        self.assertIn("second", text)
        self.assertEqual(drop, 0)
        text, ids, drop = pack_chat_history("long " * 16, history, TOKENIZER, 128, 16)
        self.assertEqual(drop, 2)
        self.assertLessEqual(len(ids) + 16, 128)
        self.assertNotIn("one", text)
        history.config = replace(history.config, history_token_budget=34, truncation_behavior=TruncationBehavior.DROP_NEWEST)
        self.assertIn("first", history.get_formatted_history(TOKENIZER)[0])
        history.config = replace(history.config, truncation_behavior=TruncationBehavior.ERROR)
        with self.assertRaises(ValueError):
            history.get_formatted_history(TOKENIZER)
        history.clear()
        self.assertEqual(len(history), 0)


class DecodingRegression(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(42)

    def test_config_validation_and_json(self):
        for bad in ({"top_k": True}, {"top_k": 2.5}, {"top_k": "3"}, {"temperature": None},
                    {"top_k": 16385}, {"temperature": float("nan")}, {"min_p": float("inf")},
                    {"bad_key": 1}, {"max_new_tokens": 128, "effective_context": 128},
                    {"output_reservation": 2048}, {"min_new_tokens": 200}, {"lookup_chunk_overlap": 128},
                    {"device": "gpu"}, {"context_length": 128}, {"effective_context": 2049},
                    {"precision": "fp32", "quantization": "dynamic_int8"}, {"prompt_mode": "madeup"},
                    {"allowed_tokens": []}, {"allowed_tokens": [1], "banned_tokens": [1]},
                    {"forced_token_ids": [16384]}, {"custom_stop_tokens": [True]},
                    {"forced_token_ids": [1], "forced_first_token": 2}, {"forced_token_ids": [0]},
                    {"logit_bias": {"2": 1000}}, {"logit_bias": {True: 2}}, {"custom_stop_strings": [1]},
                    {"quality_retry": True, "candidate_count": 2}, {"candidate_count": 4, "max_new_tokens": 160},
                    {"diagnostic_steps": 17}, {"collect_top_k": 33}, {"sampling_mode": "stochastic"},
                    {"adaptive_repetition": {"base": 1.8, "maximum": 1.4}}, {"soft_stop_tokens": 96}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_config(bad)
        source = {"banned_tokens": [4], "logit_bias": {"6": 1}}
        config = validate_config(source)
        config["banned_tokens"].append(5)
        self.assertEqual(source["banned_tokens"], [4])
        self.assertEqual(source["logit_bias"], {"6": 1})
        self.assertEqual(config_from_json(config_to_json(source))["logit_bias"], {6: 1})
        self.assertEqual(validate_config({})["banned_tokens"], [])
        self.assertEqual(get_preset("experimental_int8")["quantization"], "dynamic_int8")

    def test_logit_masks_and_biases(self):
        logits = torch.tensor([0., 3., 2., 1.])
        def greedy(**options):
            return sample_next(logits, self.rng, temperature=0, **options)
        self.assertEqual(greedy(), 1)
        self.assertEqual(greedy(banned_tokens=[1]), 2)
        self.assertEqual(greedy(allowed_tokens=[3]), 3)
        self.assertEqual(greedy(logit_bias={3: 3}), 3)
        self.assertEqual(greedy(eos_logit_bias=5), 0)
        self.assertEqual(greedy(eos_logit_bias=5, suppress_eos=True), 1)
        self.assertEqual(greedy(no_repeat_ngram_size=1, recent_ids=[1, 2]), 3)
        with self.assertRaises(ConstraintError):
            greedy(banned_tokens=[0, 1, 2, 3])
        with self.assertRaises(ConstraintError):
            greedy(allowed_tokens=[1], forced_id=2)
        with self.assertRaises(ConstraintError):
            greedy(allowed_tokens=[0], suppress_eos=True, strict_eos_mask=True)
        self.assertTrue(torch.isneginf(apply_no_repeat_ngram(logits, [2, 1, 2], 2)[1]))
        self.assertEqual(greedy(repetition_penalty=2, recent_ids=[1]), 2)
        self.assertEqual(greedy(repetition_penalty=2, repetition_window=1, recent_ids=[1, 3]), 1)
        self.assertEqual(greedy(frequency_penalty=0.75, recent_ids=[1, 1]), 2)
        self.assertEqual(greedy(presence_penalty=1.1, recent_ids=[1]), 2)
        self.assertEqual(sample_next(torch.tensor([-5., -1., -1.5]), self.rng, temperature=0,
                                     repetition_penalty=2, recent_ids=[1]), 2)

    def test_sampler_probabilities_and_filters(self):
        def distribution(logits=(0., 3., 2., 1.), temp=1, **options):
            diagnostic = {}
            sample_next(torch.tensor(logits), torch.Generator().manual_seed(42), temperature=temp, top_p=options.pop("top_p", 1),
                        diagnostics=diagnostic, **options)
            json.dumps(diagnostic, allow_nan=False)
            self.assertAlmostEqual(sum(v["probability"] for v in diagnostic["sampling"]["top"]), 1, places=6)
            return diagnostic
        base = distribution()
        self.assertLess(distribution(temp=0.5)["sampling"]["entropy_nats"], base["sampling"]["entropy_nats"])
        self.assertEqual(distribution(top_k=1)["sampling"]["support_size"], 1)
        for options in ({"top_p": .5}, {"min_p": .98}, {"epsilon": .98}, {"typical_p": .1}, {"eta": .98}):
            self.assertLess(distribution(**options)["sampling"]["support_size"], 4)
        self.assertNotEqual(distribution(dynamic_temperature_min=.2)["effective_temperature"], 1)
        self.assertEqual(distribution(logits=(1., 1., 1., 1.))["sampling"]["support_size"], 4)
        self.assertEqual(distribution(logits=(0., 1e30, -1e30, -1e30))["sampling"]["support_size"], 1)
        item = distribution(allowed_tokens=[3])["raw"]
        self.assertEqual(item["selected_rank"], 3)
        self.assertAlmostEqual(item["selected_log_probability"], torch.tensor([0., 3., 2., 1.]).log_softmax(0)[3].item())

    def test_stop_controls_and_forced_choices(self):
        model = FixedModel()
        options = dict(temperature=0, max_new_tokens=5, tokenizer=TOKENIZER, vocab_size=256)
        ids, reason = generate_ids(model, [65], **(options | {"answer_options": [(66, 67), (67, 68)]}))
        self.assertEqual((ids, reason), ([66, 67], "eos"))
        diag = {}
        ids, reason = generate_ids(model, [65], **(options | {"forced_ids": [67, 68], "stop_token_ids": [68], "diagnostics": diag}))
        self.assertEqual((ids, reason, diag["externally_selected"]), ([67, 68], "stop_token", [0, 1]))
        ids, reason = generate_ids(model, [65], **(options | {"repetition_penalty": 2, "repetition_scope": "full_context",
                                                            "max_new_tokens": 1}))
        self.assertEqual((ids, reason), ([66], "max_tokens"))
        self.assertEqual(generate_ids(model, [65, 65], context_length=3, **options)[1], "context_limit")
        self.assertEqual(generate_ids(model, [65], **(options | {"time_limit": 0}))[1], "time_limit")
        with self.assertRaises(ValueError):
            generate_ids(model, [65], **(options | {"answer_options": [(66, 67)], "max_new_tokens": 2}))
        with self.assertRaises(ConstraintError):
            generate_ids(model, [65], **(options | {"allowed_tokens": [0], "min_new_tokens": 1}))
        self.assertEqual(generate_ids(model, [65], **(options | {"allowed_tokens": [0], "eos_stopping": False})),
                         ([0] * 5, "max_tokens"))
        for include, expected in ((True, "AB"), (False, "A")):
            text, _, reason = generate_text(ScriptedModel([65, 66]), [65], TOKENIZER, temperature=0,
                                            max_new_tokens=3, stop_sequences=["B"], include_stop_text=include)
            self.assertEqual((text, reason), (expected, "stop_sequence"))

    def test_adaptive_and_quality_ranking(self):
        adaptive = AdaptiveRepetition(interval=2, base=1.1, maximum=1.2, increment=.08, relax=True)
        self.assertEqual(adaptive.adjust(1.1, list(range(7))), (1.1, None))
        up, rate = adaptive.adjust(1.1, [2, 3] * 4)
        self.assertGreater(rate, adaptive.threshold)
        self.assertAlmostEqual(up, 1.18)
        self.assertEqual(adaptive.adjust(up, [2, 3] * 5)[0], 1.2)
        self.assertAlmostEqual(adaptive.adjust(1.2, list(range(20)))[0], 1.12)
        bad = assess_candidate("Answer.\nUser: Again", list(range(8)), "max_tokens")
        good = assess_candidate("An answer.", list(range(8)), "eos")
        self.assertIn("role_continuation", bad["reasons"])
        self.assertEqual(rank_candidates([{"quality": bad}, {"quality": good}, {"quality": good}]), 1)
        self.assertIn("invalid_json_object", assess_candidate("[]", [1, 2], "eos", structure="json_object")["reasons"])


class ApplicationRegression(unittest.TestCase):
    def test_lazy_tools_command_and_session_references(self):
        with patch.object(app, "load_model", side_effect=AssertionError("unexpected model load")):
            first = app.create_app()
            second = app.create_app()
            self.assertEqual(first.process_input("/help")["route"], "command")
            self.assertTrue(first.process_input("/config")["success"])
            self.assertTrue(first.process_input("/lookup gradient descent")["result"]["excerpts"])
            self.assertTrue(first.process_input('/math {"op":"solve","equation":"2x+3=11"}')["success"])
            self.assertEqual(first.process_input("25×4")["result"]["value"], "100")
            self.assertEqual(first.process_input("Now divide that by 5")["result"]["value"], "20")
            self.assertEqual(second.process_input("Now divide that by 5")["error_code"], "MISSING_TOOL_REFERENCE")
            self.assertEqual(first.process_input("/calc 1/0")["result"]["error_code"], "DIVISION_BY_ZERO")
            self.assertEqual(first.process_input("Now divide that by 3")["result"]["value"], "20/3")
            first.process_input("/reset")
            self.assertEqual(first.process_input("Now divide that by 5")["error_code"], "MISSING_TOOL_REFERENCE")
            strict = app.create_app({"native_only_mode": True})
            self.assertEqual(strict.process_input("/calc 3+4")["error_code"], "TOOL_DISABLED")
            self.assertTrue(strict.process_input("/quit")["should_exit"])
            self.assertEqual(app.create_app(get_preset("deterministic_tools")).process_input("Hello")["error_code"], "NATIVE_DISABLED")

    def test_prompt_controls_and_boundaries(self):
        session = app.create_app({"user_prefix": "U ", "assistant_prefix_final": "A:", "turn_separator": "|",
                                  "answer_prefix": " Begin", "system_prefix": "SYS", "output_reservation": 12})
        self.assertEqual(session._pack_prompt("Question", TOKENIZER, ())[0], "SYS|U Question|A: Begin")
        session.conversation.add_turn("Old", "Prior")
        session.update_config({"assistant_prefix": "Earlier: "})
        self.assertIn("Earlier: Prior|", session._pack_prompt("Question", TOKENIZER, ())[0])
        self.assertTrue(session.process_input("/mode qa")["success"])
        self.assertIn("Question: Question\nAnswer:", session._pack_prompt("Question", TOKENIZER, ())[0])
        session.update_config({"prompt_mode": "few_shot", "few_shot_examples": [["1+1", "2"]]})
        self.assertIn("Question: 1+1\nAnswer: 2", session._pack_prompt("Question", TOKENIZER, ())[0])
        session.update_config({"prompt_mode": "grounded"})
        self.assertIn("[1] relevant passage", session._pack_prompt("Question", TOKENIZER, ("relevant passage",))[0])
        session.update_config({"raw_continuation": True, "input_truncation": "left", "effective_context": 128})
        self.assertEqual(session._pack_prompt("raw input", TOKENIZER, ())[0], "raw input")
        prompt, ids, _, truncated = session._pack_prompt("A" * 200 + "B", TOKENIZER, ())
        self.assertTrue(truncated)
        self.assertTrue(prompt.endswith("B"))
        self.assertEqual(len(ids), 32)
        session.update_config({"input_truncation": "right", "max_new_tokens": 8, "output_reservation": 16})
        prompt, ids, _, _ = session._pack_prompt("A" + "B" * 200, TOKENIZER, ())
        self.assertTrue(prompt.startswith("A"))
        self.assertEqual(len(ids), 112)

    def test_tools_in_history_and_independent_session_mutation(self):
        first = app.create_app({"include_calculator_results": True, "include_retrieved_evidence": True})
        second = app.create_app({"seed": 123})
        first.process_input("/calc 3+4")
        first.process_input("/lookup gradient descent")
        first.update_config({"history_token_budget": 2048, "include_user_messages": False, "include_assistant_messages": False})
        prompt = first._pack_prompt("test", TOKENIZER, ())[0]
        self.assertIn("Calculator:", prompt)
        self.assertIn("Evidence:", prompt)
        self.assertNotIn("/calc 3+4", prompt)
        self.assertEqual(len(second.conversation), 0)
        self.assertEqual(second.config["seed"], 123)
        snapshot = first.process_input("/settings")["result"]["config"]
        snapshot["seed"] = 999
        self.assertEqual(first.config["seed"], 42)
        first.update_config({"conversation_enabled": False})
        self.assertEqual(len(first.conversation), 0)

    def test_application_sampler_wiring_and_replay(self):
        session = app.create_app({"optimized_inference": False, "kv_cache_enabled": False, "max_new_tokens": 3,
                                  "collect_token_ids": True, "collect_probabilities": True, "collect_entropy": True,
                                  "collect_top_k": 3, "diagnostic_steps": 1, "no_repeat_ngram_size": 1,
                                  "allowed_tokens": [65, 66, 67], "logit_bias": {67: 8}, "show_routing_decision": False})
        with patch.object(app, "_assets", return_value=fake_assets(FixedModel())):
            result = session.process_input("Hello")
            self.assertEqual(result["generated_ids"], [67, 65, 66])
            self.assertNotIn("decision", result)
            step, = result["diagnostics"]["steps"]
            self.assertIn("entropy_nats", step["raw"])
            self.assertEqual(len(step["raw"]["top"]), 3)
            self.assertEqual(step["sampling"]["selected_probability"], 1)
            self.assertTrue(session.replay(result["record"], result["settings"])["token_parity"])
            session.update_config({"allowed_tokens": [65], "logit_bias": {}})
            length = len(session.conversation)
            failure = session.process_input("Hello")
            self.assertEqual(failure["error_code"], "UNSATISFIABLE_CONSTRAINT")
            self.assertEqual(len(session.conversation), length)

    def test_streaming_stop_trimming_and_cancel(self):
        options = {"optimized_inference": False, "kv_cache_enabled": False, "max_new_tokens": 8,
                   "custom_stop_strings": ["BC"]}
        session = app.create_app(options)
        with patch.object(app, "_assets", return_value=fake_assets(ScriptedModel([65, 66, 67]))):
            text = ""
            token_ids = []
            for event in session.stream_input("Hi"):
                if event["event"] == "final":
                    self.assertEqual(text, event["result"]["text"])
                    self.assertEqual(event["result"]["reason"], "stop_sequence")
                else:
                    text = text[:event["replace_from"]] + event["text"]
                    if event["event"] == "token":
                        token_ids.append(event["token_id"])
            self.assertEqual((text, token_ids), ("A", [65, 66, 67]))
        before = len(session.conversation)
        with patch.object(app, "_assets", return_value=fake_assets(FixedModel())):
            result = session.process_input("Hi", on_event=lambda _: session.cancel_generation())
            self.assertEqual(result["reason"], "cancelled")
            self.assertFalse(result["success"])
            self.assertEqual(len(session.conversation), before)
            self.assertFalse(session.cancel_generation())

    def test_retry_and_seed_and_request_lock(self):
        session = app.create_app({"quality_retry": True, "max_new_tokens": 5, "randomize_seed": True,
                                  "optimized_inference": False, "kv_cache_enabled": False})
        with patch.object(app, "secrets") as random, patch.object(app, "_assets",
                return_value=fake_assets(ScriptedModel([0, 65, 46, 0]))):
            random.randbits.return_value = 9
            result = session.process_input("Hello")
        self.assertEqual(result["reason"], "eos")
        self.assertEqual(result["text"], "A.")
        self.assertEqual(result["selection"]["retry_reason"], ["empty"])
        self.assertEqual(result["record"]["seed"], 10)
        self.assertEqual(result["selection"]["model_steps"], 4)
        self.assertEqual(result["settings"]["attempt_index"], 1)
        survivor = app.create_app({"quality_retry": True, "no_repeat_ngram_size": 3, "repetition_penalty": 1.0,
                                   "collect_token_ids": True, "max_new_tokens": 5,
                                   "optimized_inference": False, "kv_cache_enabled": False})
        with patch.object(app, "_assets", return_value=fake_assets(ScriptedModel([65, 46, 0, 65, 46, 0]))):
            original = survivor.process_input("Hello")
            self.assertEqual(original["settings"]["attempt_index"], 0)
            self.assertTrue(survivor.replay(original["record"], original["settings"])["token_parity"])
        with session._request_lock:
            self.assertEqual(session.process_input("/help")["error_code"], "SESSION_BUSY")
        with app.MODEL_SLOT:
            other = app.create_app()
            self.assertEqual(other.process_input("Hello")["error_code"], "MODEL_BUSY")
            self.assertTrue(other.process_input("/help")["success"])


class ResearchRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = torch.random.get_rng_state()
        torch.manual_seed(29)
        cls.model = LifeLMGPT({"vocab_size": 16, "d_model": 12, "num_heads": 3,
                              "transformer_blocks": 2, "context_length": 16}).eval()
        torch.random.set_rng_state(rng)

    def test_attention_and_lens_mathematics(self):
        ids = [2, 4, 6, 7]
        with torch.inference_mode():
            normal = self.model(torch.tensor([ids]))[0, -1]
            block = self.model.blocks[0]
            x = block.norm1(self.model.token_embedding(torch.tensor([ids])))
        inspected = research.inspect_transformer(self.model, ids, layers=[0], heads=[1], positions=[0, 2],
                                                 lens_layers=[0, 1], top_k=8)
        self.assertEqual(inspected["attention"][0]["probabilities"], [1, 0, 0, 0])
        row = inspected["attention"][1]["probabilities"]
        self.assertAlmostEqual(sum(row), 1, places=6)
        self.assertEqual(row[-1], 0)
        for item in inspected["top"]:
            self.assertAlmostEqual(item["logit"], float(normal[item["id"]]), places=6)
        self.assertEqual(inspected["logit_lens"][-1]["top"], inspected["top"])
        self.assertEqual(list(x.shape), [1, 4, 12])

    def test_request_local_mask_ablation_cancellation_and_exception(self):
        ids = [1, 8, 4]
        baseline = research.inspect_transformer(self.model, ids)
        self.assertNotEqual(research.inspect_transformer(self.model, ids, masked_heads=[(0, 1)])["top"], baseline["top"])
        self.assertNotEqual(research.inspect_transformer(self.model, ids, skip_blocks=[1])["top"], baseline["top"])
        for options in ({"masked_heads": [(0, 3)]}, {"skip_blocks": [2]}, {"layers": [1], "skip_blocks": [1], "heads": [0],
                                                                                "positions": [0]}):
            with self.assertRaises(ValueError):
                research.inspect_transformer(self.model, ids, **options)
        cancel = Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            research.inspect_transformer(self.model, ids, cancellation=cancel, masked_heads=[(0, 0)])
        self.assertEqual(research.inspect_transformer(self.model, ids), baseline)

    def test_teacher_forcing_alignment(self):
        class Synthetic:
            config = {"context_length": 8, "vocab_size": 3}
            def __call__(self, ids):
                return torch.tensor([[[.2, .3, .5], [.4, .4, .2], [.1, .3, .6]]])[:, :ids.shape[1]].log()
        result = score_token_ids(Synthetic(), [0], [2, 1])
        self.assertEqual(result["target_positions"], [1, 2])
        self.assertAlmostEqual(result["total_log_probability"], float(torch.tensor(.5 * .4).log()), places=6)
        loss = research.per_token_loss(Synthetic(), [0, 2, 1])
        self.assertEqual(loss["target_ids"], [2, 1])
        self.assertAlmostEqual(loss["perplexity"], (1 / (.5 * .4))**.5, places=6)

    def test_tokenizer_manual_and_parameter_stats(self):
        lab = research.open_tokenizer_lab()
        encoded = lab.encode("A small model.")
        self.assertEqual(lab.decode(encoded["ids"])["text"], "A small model.")
        self.assertEqual(encoded["count"], len(encoded["offsets"]))
        self.assertEqual(lab.special_tokens()[0]["id"], 0)
        self.assertTrue(lab.merges(0, 3)["available"])
        self.assertEqual(len(lab.vocabulary(limit=2, search="a")["tokens"]), 2)
        self.assertNotEqual(lab.compare(["cat", " cat"])[0]["ids"], lab.compare(["cat", " cat"])[1]["ids"])
        branch = research.ManualTokens((2, 4)).append(3, 16)
        self.assertEqual(branch.inspect(self.model)["externally_selected"], [3])
        self.assertEqual(branch.reset().selected_ids, ())
        with self.assertRaises(ValueError):
            branch.append(20, 16)
        stats = research.parameter_statistics(self.model, names=["token_embedding.weight"], bins=4)
        first = stats["tensors"][0]
        self.assertEqual(sum(first["histogram"]), 16 * 12)
        self.assertEqual(stats["parameter_count"], sum(p.numel() for p in self.model.parameters()))


class ConfigurationEffects(unittest.TestCase):
    def test_calculator_display_and_operator_controls(self):
        session = app.create_app({"show_exact_rational": False, "show_decimal_approximation": True,
                                  "decimal_places": 3, "use_scientific_notation": True,
                                  "show_parsed_expression": False, "show_approximation_indicator": False,
                                  "angle_unit": "degrees", "calculator_decimal_precision": 45,
                                  "calculator_rounding_mode": "ROUND_HALF_UP"})
        rational = session.process_input("/calc 1/8")["text"]
        self.assertIn("1.250E-1", rational)
        self.assertNotIn("Exact", rational)
        self.assertNotIn("Expression", rational)
        result = session.process_input("/calc sin(90)")
        self.assertEqual(Decimal(result["result"]["value"]), 1)
        self.assertNotIn("[approximate]", result["text"])
        session.update_config({"show_decimal_approximation": False, "show_exact_rational": True,
                               "use_scientific_notation": False, "angle_unit": "radians"})
        self.assertIn("Exact: 1/8", session.process_input("/calc 1/8")["text"])
        self.assertNotIn("≈", session.process_input("/calc 1/8")["text"])
        self.assertNotEqual(Decimal(session.process_input("/calc sin(90)")["result"]["value"]), 1)
        with patch.object(app, "configure_cpu_threads") as configure, patch.object(app.torch, "get_num_interop_threads", return_value=1):
            app._operator_threads(3, 2)
            configure.assert_called_once_with(3, 2)

    def test_specific_termination_modes_and_eos_suppression(self):
        kwargs = dict(prompt_ids=[65], tokenizer=TOKENIZER, temperature=0, max_new_tokens=32)
        ids, stop = generate_ids(ScriptedModel(list(b"Hi. Other")), **kwargs, soft_stop_tokens=2)
        self.assertEqual((TOKENIZER.decode(ids), stop), ("Hi.", "sentence_boundary"))
        ids, stop = generate_ids(ScriptedModel(list(b"Hi.\nUser: Other")), **kwargs, role_stopping=True)
        self.assertEqual((TOKENIZER.decode(ids), stop), ("Hi.\nUser:", "stop_sequence"))
        ids, stop = generate_ids(ScriptedModel([0, 0, 0]), **(kwargs | {"max_new_tokens": 3}), initial_eos_suppression=True)
        self.assertEqual((len(ids), stop), (1, "eos"))
        ids, stop = generate_ids(ScriptedModel([65] * 32), **kwargs, short_cycle_detection=True)
        self.assertEqual((len(ids), stop), (5, "repetition"))
        ids, stop = generate_ids(ScriptedModel([65] * 32), **kwargs, short_cycle_detection=True, repetition_guard=False)
        self.assertEqual((len(ids), stop), (32, "max_tokens"))
        ids, stop = generate_ids(ScriptedModel(list(b"ABCDEFGH" * 4)), **kwargs, repetition_threshold=2)
        self.assertEqual((len(ids), stop), (16, "repetition"))
        ids, stop = generate_ids(ScriptedModel(list(b"Red green blue. Red green blue.")), **kwargs,
                                 sentence_repetition_threshold=2)
        self.assertEqual(stop, "repetition")
        info = {}
        generate_ids(ScriptedModel([65, 66] * 8), **(kwargs | {"max_new_tokens": 16}),
                     adaptive=AdaptiveRepetition(interval=2), diagnostics=info)
        self.assertGreater(len(info["adjustments"]), 0)

    def test_application_enumeration_and_forced_prefix(self):
        session = app.create_app({"optimized_inference": False, "kv_cache_enabled": False, "max_new_tokens": 4,
                                  "answer_options": ["BC", "CD"]})
        with patch.object(app, "_assets", return_value=fake_assets(FixedModel())):
            result = session.process_input("Hello")
            self.assertEqual((result["text"], result["reason"]), ("BC", "eos"))
            session.update_config({"answer_options": [], "forced_first_token": 68, "custom_stop_tokens": [68]})
            result = session.process_input("Hello")
            self.assertEqual((result["text"], result["generated_ids"], result["reason"]), ("", [68], "stop_token"))
            self.assertEqual(result["diagnostics"]["externally_selected"], [0])
            session.update_config({"forced_first_token": None, "forced_answer_prefix": "BC", "custom_stop_tokens": [67],
                                   "stop_string_display": "include"})
            self.assertEqual(session.process_input("Hello")["text"], "BC")
            session.update_config({"required_structure": "json_object"})
            self.assertIn("invalid_json_object", session.process_input("Hello")["quality"]["reasons"])

    def test_retrieval_application_settings_and_source_verification(self):
        session = app.create_app({"lookup_chunk_size": 40, "lookup_chunk_overlap": 4,
                                  "lookup_top_k": 1, "show_citations": False,
                                  "show_source_offsets": False, "show_scores": False})
        self.assertGreater(len(session.lookup_index.chunks), 5)
        before = len(session.lookup_index.chunks)
        result = session.process_input("/lookup gradient descent")
        self.assertEqual(len(result["result"]["excerpts"]), 1)
        for line in ("Source: ", "Words: ", "Score: "):
            self.assertNotIn(line, result["text"])
        session.update_config({"lookup_chunk_overlap": 35, "show_citations": True,
                               "show_source_offsets": True, "show_scores": True})
        self.assertGreater(len(session.lookup_index.chunks), before)
        result = session.process_input("/lookup gradient descent")
        for line in ("Source: ", "Words: ", "Score: "):
            self.assertIn(line, result["text"])
        fixture = fixture_index({"one.md": "The fee for Fenlow is 20.", "two.md": "The fee for Fenlow is 25."},
                                top_k=1)
        self.assertEqual(lookup("What is the fee for Fenlow?", index=fixture).status.value, "conflicting")
        fixture.clear()
        fixture = fixture_index({"one.md": "The fee for Fenlow is 20."}, evidence_only_mode=True)
        self.assertEqual(lookup("What is the fee for Fenlow?", index=fixture).status.value, "related")
        fixture.config = replace(fixture.config, evidence_only_mode=False)
        session.lookup_index = fixture
        self.assertEqual(session.verify_answer("source", "What is the fee for Fenlow?", "20")["status"], "verified")
        self.assertEqual(session.verify_answer("source", "What is the fee for Fenlow?", "21")["status"], "unsupported")
        self.assertEqual(session.verify_answer("json_object", "", "{}")["status"], "verified_structure")

    def test_history_selection_and_cli_stream(self):
        for selection in ("token_budget", "all"):
            turns = ConversationHistory(ConversationConfig(history_selection=type(ConversationConfig().history_selection)(selection),
                                                            max_previous_turns=1, include_assistant_messages=False))
            for i in range(12):
                turns.add_turn(str(i), "assistant")
            self.assertEqual(len(turns), 10)
            self.assertNotIn("assistant", turns.get_formatted_history(TOKENIZER)[0])
        session = app.create_app({"stream_tokens": True, "tool_references": False})
        with patch.object(session, "stream_input", return_value=iter([{"event": "final", "result": {
            "text": "Goodbye!", "should_exit": True, "route": "command"
        }}])) as streamed, patch("builtins.input", return_value="/quit"), patch("builtins.print"):
            session.run_cli()
        streamed.assert_called_once_with("/quit")
        session.process_input("/calc 1+1")
        session.update_config({"tools_only_mode": True})
        self.assertEqual(session.process_input("Now divide that by 2")["error_code"], "NATIVE_DISABLED")

    def test_comparison_budget_seed_and_runtime_routes(self):
        session = app.create_app({"output_reservation": 8, "max_new_tokens": 2,
                                  "optimized_inference": False, "kv_cache_enabled": False})
        with patch.object(app, "_assets", return_value=fake_assets(FixedModel())):
            outcome = session.compare_configurations("Hello", [{"seed": 11}, {"seed": 22, "temperature": 0.7}])
        self.assertEqual([x["record"]["seed"] for x in outcome], [11, 22])
        self.assertEqual(session.config["seed"], 42)
        with self.assertRaises(ValueError):
            session.compare_configurations("Hello", [{"candidate_count": 2, "max_new_tokens": 200},
                                                       {"candidate_count": 2, "max_new_tokens": 200}])
        torch.manual_seed(42)
        tiny = LifeLMGPT({"vocab_size": 16, "d_model": 12, "num_heads": 3,
                          "transformer_blocks": 2, "context_length": 16}).eval()
        options = dict(temperature=0, context_length=16, vocab_size=16, max_new_tokens=6)
        variants = [generate_ids(tiny, [2, 3], **options, use_optimized=optimized, kv_cache_enabled=cached)
                    for optimized, cached in ((True, True), (False, False), (False, True), (True, False))]
        self.assertTrue(all(result == variants[0] for result in variants))
