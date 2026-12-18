import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from lifelm_v02_week_3.transformer import LifeLMGPT
from . import checkpoint
from .data import Example, epoch_batches, instruction_batch, replay_samples
from .objectives import TrainingModel, configure_updates, instruction_loss, native_state, replay_loss
from .trainer import Config, apply_update, plan, setup_optimizer

TINY = {"vocab_size": 97, "d_model": 32, "num_heads": 4, "transformer_blocks": 2, "context_length": 20}
CPU = torch.device("cpu")


def examples():
    return [Example((24, 8, 6, 4), (4, 0), {"id": "a"}),
            Example((31, 9, 16, 12, 17), (12, 17, 0), {"id": "b"}),
            Example((2, 11, 4, 9), (11, 4, 9, 0), {"id": "c"})]


class PostTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)

    def test_selected_head_matches_native_logits_and_gradients(self):
        model = TrainingModel(TINY)
        dense = LifeLMGPT(TINY)
        dense.load_state_dict(model.state_dict())
        batch = examples()
        x, positions, labels, weights = instruction_batch(batch, CPU, .5, .35)
        self.assertEqual(positions.tolist(), [2, 3, 7, 8, 9, 10, 11, 12, 13])
        self.assertEqual(labels.tolist(), [4, 0, 12, 17, 0, 11, 4, 9, 0])
        narrow = model.supervised_logits(x, positions)
        wide = dense(x).flatten(0, 1)[positions]
        torch.testing.assert_close(narrow, wide, atol=1e-6, rtol=1e-5)
        instruction_loss(narrow, labels, weights)[0].backward()
        (F.cross_entropy(wide, labels, reduction="none") * weights).sum().backward()
        for candidate, reference in zip(model.parameters(), dense.parameters(), strict=True):
            torch.testing.assert_close(candidate.grad, reference.grad, rtol=1e-4, atol=2e-6)

    def test_padding_and_eos_do_not_leak(self):
        model = TrainingModel(TINY)
        batch = examples()
        a, positions, labels, w = instruction_batch(batch, CPU, .5, .35)
        self.assertEqual([round(float(x), 6) for x in w[:2]], [round(x, 6) for x in (1., .5)])
        b = a.clone()
        b[0, -1] = 49
        b[2, -1] = 55
        torch.testing.assert_close(model.supervised_logits(a, positions), model.supervised_logits(b, positions))

    def test_replay_kl_known_distribution(self):
        p = torch.tensor([[.7, .3]]).log().requires_grad_(True)
        q = torch.tensor([[.4, .6]]).log()
        ce, kl = replay_loss(p, torch.tensor([0]), q)
        torch.testing.assert_close(ce, -p[0, 0])
        expected = (q.exp() * (q - p)).sum()
        torch.testing.assert_close(kl, expected)
        kl.backward()
        torch.testing.assert_close(p.grad, p.exp() - q.exp())
        _, zero = replay_loss(p, torch.tensor([0]), p.detach())
        self.assertAlmostEqual(float(zero), 0.)

    def test_gradient_accumulation_matches_single_batch_with_replay(self):
        a, b, teacher = (TrainingModel(TINY) for _ in range(3))
        b.load_state_dict(a.state_dict())
        teacher.eval().requires_grad_(False)
        config = Config(precision="fp32", eos_weight=.5, length_power=.35, replay_ce=.2, replay_kl=.4)
        sets = examples()
        replay = [(1, 2, 3, 4, 5), (5, 6, 7, 8, 9)]
        for model, chunks in ((a, [sets]), (b, [[one] for one in sets])):
            optimizer, _, scaler = setup_optimizer(model, config, 4, CPU)
            result = apply_update(model, teacher, chunks, replay, optimizer, scaler, CPU, config)
            self.assertTrue(result["applied"])
            self.assertEqual(result["answer_targets"], 6)
            self.assertEqual(result["replay_targets"], 8)
        for left, right in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_lora_native_merge_and_gradient_restriction(self):
        batch = torch.tensor([[2, 3, 4, 5]])
        model = TrainingModel(TINY)
        same = model(batch).detach()
        configure_updates(model, "lora", 4, 8.)
        torch.testing.assert_close(model(batch), same)
        model(batch).square().mean().backward()
        for name, param in model.named_parameters():
            self.assertEqual(param.grad is not None, name.endswith((".up", ".down")))
        for name, param in model.named_parameters():
            if name.endswith(".up"):
                with torch.no_grad():
                    param.normal_(std=.02)
        native = LifeLMGPT(TINY).eval()
        native.load_state_dict(native_state(model), strict=True)
        torch.testing.assert_close(native(batch), model(batch), atol=1e-6, rtol=1e-5)

    def test_sampler_is_deterministic_and_token_capped(self):
        eg = [Example(tuple(range(2, 4 + i % 6)), (3, 0), {"id": str(i)}) for i in range(25)]
        a = epoch_batches(eg, 19, 0, 4, 8, 16, 16)
        b = epoch_batches(eg, 19, 0, 4, 8, 16, 16)
        self.assertEqual(a, b)
        self.assertEqual({x.row["id"] for update in a for batch in update for x in batch}, {str(i) for i in range(25)})
        self.assertEqual(sum(len(batch) for batch in a[-1]), 1)
        self.assertTrue(all(len(batch) * max(len(ex.inputs) for ex in batch) <= 16
                            for update in a for batch in update))
        self.assertNotEqual(plan(eg, Config(precision="fp32", update_examples=8))[0],
                            plan(eg, Config(precision="fp32", update_examples=8, seed=0))[0])
        bands = {domain: [(i, i + 1) for i in range(50)] for domain in ("math", "ml", "english")}
        self.assertEqual(replay_samples(bands, 7, 2, 1), replay_samples(bands, 7, 2, 1))
        self.assertNotEqual(replay_samples(bands, 7, 2, 1), replay_samples(bands, 7, 3, 1))

    def test_recovery_rejects_drift_and_corruption(self):
        model = TrainingModel(TINY)
        config = Config(precision="fp32")
        optim, sched, scaler = setup_optimizer(model, config, 8, CPU)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for i in range(1, 4):
                checkpoint.save_recovery(directory, model, optim, sched, scaler, {"attempts": i}, {"config": 3}, CPU)
            self.assertEqual(len(list(directory.glob("resume-*.pt"))), 2)
            with self.assertRaises(ValueError):
                checkpoint.restore(directory, model, optim, sched, scaler, {"config": 4}, CPU)
            saved = checkpoint.restore(directory, model, optim, sched, scaler, {"config": 3}, CPU)
            self.assertEqual(saved, {"attempts": 3})
            latest = json.loads((directory / "latest.json").read_text())
            with (directory / latest["file"]).open("ab") as stream:
                stream.write(b"damaged")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                checkpoint.restore(directory, model, optim, sched, scaler, {"config": 3}, CPU)


if __name__ == "__main__":
    unittest.main()
