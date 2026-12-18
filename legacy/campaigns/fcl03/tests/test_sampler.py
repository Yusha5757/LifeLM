import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from fcl03.config import load_config  # noqa: E402
from fcl03.runtime_data import ExhaustedError, SftSampler  # noqa: E402


class DummyPack:
    def __init__(self, per_capability=40, answer_tokens=20):
        caps = ["conversational", "everyday_knowledge", "ml_explanation",
                "contextual_comprehension", "semantic_inference"]
        sources = ["HuggingFaceTB/smol-smoltalk",
                   "HuggingFaceTB/everyday-conversations-llama3.1-2k",
                   "databricks/databricks-dolly-15k",
                   "win-wang/Machine_Learning_QA_Collection",
                   "stanfordnlp/coqa",
                   "rajpurkar/squad",
                   "OpenAssistant/oasst1",
                   "allenai/soda"]
        self.capabilities = caps
        self.sources = sources
        self.capability = np.repeat(np.arange(len(caps)), per_capability)
        # Round-robin sources, respecting each capability's declared mixture.
        mapping = {
            0: [0, 1, 6, 7],
            1: [0, 1, 2, 6],
            2: [3, 0],
            3: [4, 5, 2],
            4: [2, 0, 6],
        }
        chosen = []
        for cap in range(len(caps)):
            options = mapping[cap]
            for i in range(per_capability):
                chosen.append(options[i % len(options)])
        self.source = np.asarray(chosen)
        self.answer_tokens = np.full(len(self.capability), answer_tokens, dtype=np.int64)


class SamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/fcl03_config.json")
        cls.pack = DummyPack()

    def test_deterministic_for_same_seed(self):
        a = SftSampler(self.pack, self.config, seed=3)
        b = SftSampler(self.pack, self.config, seed=3)
        for update in range(5):
            self.assertEqual(a.select_update(32, update), b.select_update(32, update))

    def test_per_example_and_source_caps(self):
        sampler = SftSampler(self.pack, self.config, seed=4)
        for update in range(40):
            try:
                sampler.select_update(64, update)
            except Exception:
                break
        self.assertLessEqual(int(sampler.per_example.max()), 4)
        for source, spent in sampler.source_tokens.items():
            cap = float(self.config["data.per_source_reuse_caps"].get(source, 0)) * sampler.unique_source[source]
            self.assertLessEqual(spent, cap)

    def test_state_roundtrip_preserves_next_selection(self):
        a = SftSampler(self.pack, self.config, seed=6)
        for update in range(3):
            a.select_update(32, update)
        state = a.state()
        b = SftSampler(self.pack, self.config, seed=999)
        b.load_state(state)
        self.assertEqual(a.select_update(32, 3), b.select_update(32, 3))

    def test_rollback_keeps_exposure(self):
        sampler = SftSampler(self.pack, self.config, seed=8)
        sampler.select_update(16, 0)
        spent = sampler.spent_tokens
        sampler.preserve_exposure_on_rollback()
        self.assertEqual(sampler.spent_tokens, spent)
        self.assertGreaterEqual(sampler.rolled_back_tokens, 0)

    def test_ml_only_redistribution_recovers_across_skip_and_rollback(self):
        pack = DummyPack(per_capability=150)
        use = (pack.capability != 2) | (np.arange(len(pack.capability)) % 150 < 5)
        for name in ("capability", "source", "answer_tokens"):
            setattr(pack, name, getattr(pack, name)[use])
        config = copy.deepcopy(self.config)
        early_source = "win-wang/Machine_Learning_QA_Collection"
        config.raw["data"]["source_mixture"]["ml_explanation"] = {early_source: 1.0}
        config.raw["data"]["per_source_reuse_caps"][early_source] = 1 / 3
        sampler = SftSampler(pack, config, seed=13)
        first = sampler.select_update(32, 0, require_complete=True)
        self.assertEqual(set(pack.capability[first]), set(range(5)))
        ml_sources = [pack.sources[pack.source[i]] for i in first if pack.capability[i] == 2]
        self.assertEqual(ml_sources[0], early_source)
        observed_other_ml = any(name != early_source for name in ml_sources[1:])
        for attempt in range(1, 30):
            previously_capped = not sampler.source_available(early_source)
            indices = sampler.select_update(32, attempt, require_complete=True, elapsed_minutes=75.0)
            if previously_capped and any(pack.capability[i] == 2 for i in indices):
                observed_other_ml = True
            sampler.mark_skipped(sum(int(pack.answer_tokens[i]) for i in indices))
            if sampler.ml_transition:
                break
        self.assertTrue(observed_other_ml)
        switch = sampler.ml_transition
        self.assertEqual(switch["elapsed_minutes"], 75.0)
        self.assertLessEqual(sampler.capability_tokens["ml_explanation"], 3 * sampler.unique_capability["ml_explanation"])
        expected = {"conversational": 5 / 12, "everyday_knowledge": 1 / 3, "ml_explanation": 0,
                    "contextual_comprehension": .15, "semantic_inference": .10}
        for name, weight in expected.items():
            self.assertAlmostEqual(switch["target_weights"][name], weight)
        restored = SftSampler(pack, config, seed=99)
        restored.load_state(sampler.state())
        sampler.preserve_exposure_on_rollback()
        self.assertEqual(sampler.ml_transition, restored.ml_transition)
        self.assertEqual(sampler.select_update(32, attempt + 1, require_complete=True),
                         restored.select_update(32, attempt + 1, require_complete=True))
        self.assertEqual(sampler.last_batch["answer_content"]["ml_explanation"], 0)
        self.assertEqual(sampler.last_batch["mean_draw_probability"]["ml_explanation"], 0)

    def test_other_exhaustion_rejects_batch_without_charging_or_advancing(self):
        pack = DummyPack(per_capability=150)
        use = (pack.capability != 4) | (np.arange(len(pack.capability)) % 150 < 2)
        for name in ("capability", "source", "answer_tokens"):
            setattr(pack, name, getattr(pack, name)[use])
        sampler = SftSampler(pack, self.config, seed=3)
        for attempt in range(30):
            before = sampler.state()
            try:
                sampler.select_update(32, attempt, require_complete=True)
            except ExhaustedError as exc:
                self.assertIn("semantic_inference", str(exc))
                self.assertEqual(before, sampler.state())
                break
        else:
            self.fail("The semantic bottleneck was silently redistributed")


if __name__ == "__main__":
    unittest.main()
