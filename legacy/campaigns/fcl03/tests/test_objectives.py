import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from fcl03.modeling import TrainingLifeLM  # noqa: E402
from fcl03.objectives import build_sft_plan, sft_loss  # noqa: E402

TINY = {"vocab_size": 64, "d_model": 32, "num_heads": 2,
        "transformer_blocks": 2, "context_length": 128}


def make_model(seed=0):
    torch.manual_seed(seed)
    model = TrainingLifeLM(TINY)
    return model


def random_example(rng, prompt_len, answer_len):
    # prompt tokens 1..63, EOS 0, exactly one trailing EOS
    prompt = rng.integers(1, 64, size=prompt_len).tolist()
    answer = rng.integers(1, 64, size=answer_len).tolist()
    return prompt + answer + [0], prompt_len


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.rng = np.random.default_rng(3)

    def test_plan_masks_history_and_supervises_eos(self):
        sequences = [[5, 6, 7, 8, 0], [9, 10, 11, 0]]
        starts = [3, 2]
        plan = build_sft_plan(sequences, starts, [0, 1])
        self.assertEqual(plan.valid_content, 1 + 1)
        self.assertEqual(plan.valid_eos, 2)
        self.assertEqual(plan.target_indices.tolist(), [2, 3, 17, 18])
        self.assertEqual(plan.position_mask.shape[1], 16)
        self.assertEqual(int(plan.is_eos[:3].sum()), 1)

    def test_global_normalization_matches_full_batch(self):
        model = make_model()
        sequences, starts, caps = [], [], []
        for _ in range(4):
            seq, start = random_example(self.rng, 5, 3)
            sequences.append(seq)
            starts.append(start)
            caps.append(0)
        full = build_sft_plan(sequences, starts, caps)
        model.zero_grad(set_to_none=True)
        loss, _ = sft_loss(model, full, 1, torch.device("cpu"))
        reference = (loss / (full.valid_content + full.valid_eos))
        reference.backward()
        reference_grads = [p.grad.detach().clone() for p in model.parameters()]

        model.zero_grad(set_to_none=True)
        for half in (slice(0, 2), slice(2, 4)):
            part = build_sft_plan(sequences[half], starts[half], caps[half])
            part_loss, _ = sft_loss(model, part, 1, torch.device("cpu"))
            (part_loss / (full.valid_content + full.valid_eos)).backward()
        for expected, actual in zip(reference_grads, model.parameters()):
            self.assertTrue(torch.allclose(expected, actual.grad, atol=1e-6))

    def test_world_size_factor_cancels_under_gradient_average(self):
        # Two "ranks" with disjoint shares.  Reference is the global mean.
        model = make_model()
        sequences, starts = [], []
        for _ in range(4):
            seq, start = random_example(self.rng, 4, 3)
            sequences.append(seq)
            starts.append(start)
        caps = [0] * 4
        full = build_sft_plan(sequences, starts, caps)
        global_count = full.valid_content + full.valid_eos

        model.zero_grad(set_to_none=True)
        reference_loss, _ = sft_loss(model, full, 1, torch.device("cpu"))
        (reference_loss / global_count).backward()
        reference = [p.grad.detach().clone() for p in model.parameters()]

        model.zero_grad(set_to_none=True)
        rank_grads = []
        for half in (slice(0, 2), slice(2, 4)):
            part = build_sft_plan(sequences[half], starts[half], caps[half])
            part_loss, _ = sft_loss(model, part, 1, torch.device("cpu"))
            (2.0 * part_loss / global_count).backward()
            rank_grads.append([p.grad.detach().clone() for p in model.parameters()])
            model.zero_grad(set_to_none=True)
        averaged = [0.5 * (a + b) for a, b in zip(*rank_grads)]
        for expected, actual in zip(reference, averaged):
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_padding_positions_are_ignored(self):
        model = make_model()
        # Two rows, second shorter; padding must not create targets.
        sequences = [[5, 6, 7, 8, 0], [8, 9, 10, 11, 0]]
        starts = [3, 3]
        plan = build_sft_plan(sequences, starts, [0, 0])
        self.assertEqual(plan.valid_content, 1 + 1)
        loss, metrics = sft_loss(model, plan, 1, torch.device("cpu"))
        self.assertEqual(metrics["answer_content"][1], 2)
        self.assertEqual(metrics["eos"][1], 2)


if __name__ == "__main__":
    unittest.main()
