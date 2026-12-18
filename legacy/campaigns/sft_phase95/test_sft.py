"""Focused tests for the trainer using small, random-weight fixtures."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lifelm_v02_week_3.transformer import LifeLMGPT

from .__main__ import run_training
from .checkpoint import checkpoint_state, load_resume, plan_digest, save_checkpoint
from .data import (
    PILOT, Example, Update, collate, load_dataset, load_tokenizer, measure_plan, native_encoder,
    preparation, read_jsonl, update_plan,
)
from .evaluation import development_rows, generate_development, measure_retention, retention_inputs, score_gate
from .trainer import Progress, Settings, build_optimizer, evaluate_loss, loss_sums, train_update

CPU = torch.device("cpu")
FIXTURES = [
    Example("short", (1, 2, 3), (-100, 3, 0)),
    Example("long", (4, 5, 6, 7, 8, 9), (-100, -100, 7, 8, 9, 0)),
]
ACCUMULATED = Update(1, ((0,), (1,)), None)
COMBINED = Update(1, ((0, 1),), None)


def tiny_model():
    return LifeLMGPT({"vocab_size": 17, "d_model": 8, "num_heads": 2,
                       "transformer_blocks": 1, "context_length": 32})


class FixedLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.tensor([[0.0, 1.0, 2.0], [math.log(2), math.log(3), 0.0],
                                                 [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))

    def forward(self, inputs):
        return self.values.unsqueeze(0).expand(inputs.shape[0], -1, -1)


class TestTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(118)
        random.seed(118)

    def assert_nested_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(a, b)

    def test_padding_keeps_genuine_eos_supervised(self):
        batch = collate(FIXTURES)
        self.assertEqual(batch.input_ids[0].tolist(), [1, 2, 3, 0, 0, 0])
        self.assertEqual(batch.labels[0].tolist(), [-100, 3, 0, -100, -100, -100])
        self.assertEqual((batch.targets, batch.input_positions, batch.padded_positions), (6, 9, 3))
        self.assertEqual(int(batch.labels.eq(0).sum()), 2)

    def test_masked_cross_entropy_and_answer_eos_metrics_by_hand(self):
        model = FixedLogits()
        examples = [Example("fixture", (1, 1, 1, 1), (-100, 1, 0, -100))]
        batch = collate(examples)
        total, answer, eos = loss_sums(model, batch.input_ids, batch.labels, "dense")
        self.assertAlmostEqual(float(total.detach()), math.log(2) + math.log(3), places=6)
        self.assertAlmostEqual(float(answer), math.log(2), places=6)
        self.assertAlmostEqual(float(eos), math.log(3), places=6)
        (total / batch.targets).backward()
        torch.testing.assert_close(model.values.grad[0], torch.zeros(3))
        torch.testing.assert_close(model.values.grad[3], torch.zeros(3))
        settings = Settings(projection="dense")
        result = evaluate_loss(model, examples, CPU, settings)
        self.assertEqual(result["supervised_targets"], 2)
        self.assertAlmostEqual(result["supervised_loss"], (math.log(2) + math.log(3)) / 2, places=6)
        self.assertAlmostEqual(result["answer_loss"], math.log(2), places=6)
        self.assertAlmostEqual(result["eos_loss"], math.log(3), places=6)

    def test_dense_and_selected_match_loss_and_every_gradient(self):
        model = tiny_model()
        batch = collate(FIXTURES)
        expected = []
        gradients = []
        widths = []
        with model.lm_head.register_forward_hook(lambda _, args, __: widths.append(args[0].numel() // 8)):
            for projection in ("dense", "selected"):
                model.zero_grad(set_to_none=True)
                losses = loss_sums(model, batch.input_ids, batch.labels, projection)
                expected.append(torch.stack(losses).detach())
                (losses[0] / batch.targets).backward()
                gradients.append({name: p.grad.clone() for name, p in model.named_parameters()})
        self.assertEqual(widths, [12, 6])
        torch.testing.assert_close(*expected)
        for name in gradients[0]:
            self.assertTrue(bool(torch.isfinite(gradients[1][name]).all()), name)
            torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=2e-5, atol=2e-7)

    def test_right_padding_and_row_isolation_leave_real_logits_unchanged(self):
        model = tiny_model().eval()
        batch = collate(FIXTURES)
        altered = batch.input_ids.clone()
        altered[1] = torch.ones_like(altered[1])
        altered[0, 3:] = 13
        with torch.no_grad():
            alone = model(batch.input_ids[0:1, :3])
            mixed = model(batch.input_ids)
            mixed_altered = model(altered)
        torch.testing.assert_close(alone[0], mixed[0, :3], rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(mixed[0, :3], mixed_altered[0, :3], rtol=2e-5, atol=2e-7)

    def test_unequal_microbatches_match_one_update_and_manual_denominator(self):
        seed_model = tiny_model()
        results = []
        for update in (ACCUMULATED, COMBINED):
            model = deepcopy(seed_model)
            settings = Settings(clip_norm=100.0)
            optimizer, scheduler, scaler = build_optimizer(model, settings, 1)
            raw_gradients = []
            optimizer.register_step_pre_hook(
                lambda *_: raw_gradients.extend(p.grad.clone() for p in model.parameters())
            )
            progress = Progress()
            result = train_update(model, FIXTURES, update, optimizer, scheduler, scaler, CPU, settings, progress)
            self.assertTrue(result["applied"])
            self.assertEqual((progress.attempted_updates, progress.successful_updates,
                              progress.skipped_updates, progress.supervised_targets), (1, 1, 0, 6))
            results.append((model, raw_gradients, result))
        batch = collate(FIXTURES)
        (loss_sums(seed_model, batch.input_ids, batch.labels, "dense")[0] / 6).backward()
        for original, left, right, grad_a, grad_b in zip(
                seed_model.parameters(), results[0][0].parameters(), results[1][0].parameters(),
                results[0][1], results[1][1], strict=True):
            torch.testing.assert_close(grad_a, original.grad, rtol=2e-5, atol=2e-7)
            torch.testing.assert_close(grad_a, grad_b, rtol=2e-5, atol=2e-7)
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-7)
        self.assertFalse(torch.equal(next(seed_model.parameters()), next(results[0][0].parameters())))
        for key in ("supervised_loss", "answer_loss", "eos_loss"):
            self.assertAlmostEqual(results[0][2][key], results[1][2][key], places=6)

    def test_unscale_then_clip_then_optimizer_step(self):
        model = tiny_model()
        settings = Settings(clip_norm=0.05)
        optimizer, scheduler, _ = build_optimizer(model, settings, 1)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        steps = []
        unscale = scaler.unscale_
        clip = torch.nn.utils.clip_grads_with_norm_

        def tracked_unscale(optimizer):
            steps.append("unscale")
            scaled = next(model.parameters()).grad.clone()
            unscale(optimizer)
            torch.testing.assert_close(next(model.parameters()).grad * 8, scaled)

        def tracked_clip(*args):
            steps.append("clip")
            return clip(*args)

        def check_gradients(*_):
            steps.append("step")
            norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()])
            self.assertTrue(bool(torch.isfinite(norm)))
            self.assertLessEqual(float(norm), 0.050001)

        optimizer.register_step_pre_hook(check_gradients)
        with patch.object(scaler, "unscale_", tracked_unscale), patch.object(
                torch.nn.utils, "clip_grads_with_norm_", tracked_clip):
            result = train_update(model, FIXTURES, ACCUMULATED, optimizer, scheduler, scaler,
                                  CPU, settings, Progress())
        self.assertGreater(result["unclipped_grad_norm"], 0.05)
        self.assertEqual(steps, ["unscale", "clip", "step"])

    def test_amp_overflow_does_not_update_weights_or_schedule(self):
        model = tiny_model()
        settings = Settings()
        optimizer, scheduler, _ = build_optimizer(model, settings, 6)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        before = deepcopy(model.state_dict())
        progress = Progress()
        with next(model.parameters()).register_hook(lambda grad: torch.full_like(grad, math.inf)):
            result = train_update(model, FIXTURES, COMBINED, optimizer, scheduler, scaler,
                                  CPU, settings, progress)
        self.assertFalse(result["applied"])
        self.assertEqual((progress.attempted_updates, progress.successful_updates, progress.skipped_updates),
                         (1, 0, 1))
        self.assertEqual((scheduler.last_epoch, scaler.get_scale()), (0, 4))
        self.assert_nested_equal(before, model.state_dict())
        result = train_update(model, FIXTURES, COMBINED, optimizer, scheduler, scaler, CPU, settings, progress)
        self.assertTrue(result["applied"])
        self.assertEqual((scheduler.last_epoch, progress.attempted_updates, progress.skipped_updates), (1, 2, 1))

    def test_exact_resume_preserves_optimizer_scheduler_data_cursor_scaler_and_rng(self):
        examples = [Example(f"fixture-{i}", item.input_ids, item.labels, 1 + i // 2)
                    for i, item in enumerate(FIXTURES * 3)]
        settings = Settings(microbatch_size=1, gradient_accumulation=2)
        plan = update_plan(examples, settings.epochs, settings.microbatch_size,
                           settings.gradient_accumulation, settings.seed)
        identity = {"planned_attempts": len(plan), "order": plan_digest(examples, plan)}

        def components():
            model = tiny_model()
            model.final_norm.register_forward_hook(
                lambda layer, args, hidden: nn.functional.dropout(hidden, p=0.25, training=layer.training)
                * (0.5 + random.random())
            )
            optimizer, scheduler, _ = build_optimizer(model, settings, len(plan))
            return model, optimizer, scheduler, torch.amp.GradScaler("cpu", init_scale=8, growth_interval=2)

        original = components()
        model, optimizer, scheduler, scaler = original
        state = Progress()
        train_update(model, examples, plan[0], optimizer, scheduler, scaler, CPU, settings, state)
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "resume.pt"
            save_checkpoint(path, *original, state, identity, CPU)
            saved = path.read_bytes()
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, *original, state, identity, CPU)
            self.assertEqual(saved, path.read_bytes())
            self.assertEqual(list(Path(scratch).iterdir()), [path])
            for update in plan[state.attempted_updates:]:
                train_update(model, examples, update, optimizer, scheduler, scaler, CPU, settings, state)
            expected_rng = (torch.rand(3), random.random())

            other = components()
            with self.assertRaisesRegex(ValueError, "identical assets"):
                load_resume(path, *other, {**identity, "order": "different"}, CPU)
            restored = load_resume(path, *other, identity, CPU)
            self.assertEqual(restored.attempted_updates, 1)
            self.assertEqual(checkpoint_state(path)["progress"]["supervised_targets"], restored.supervised_targets)
            for update in plan[restored.attempted_updates:]:
                train_update(other[0], examples, update, *other[1:], CPU, settings, restored)
            self.assertEqual(restored, state)
            for left, right in zip(original, other, strict=True):
                self.assert_nested_equal(left.state_dict(), right.state_dict())
            self.assert_nested_equal(expected_rng, (torch.rand(3), random.random()))

    def test_schedule_and_weight_decay_groups(self):
        model = tiny_model()
        settings = Settings()
        optimizer, scheduler, _ = build_optimizer(model, settings, 32)
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.95))
        self.assertEqual(optimizer.defaults["eps"], 1e-8)
        self.assertEqual([group["weight_decay"] for group in optimizer.param_groups], [0.01, 0])
        self.assertTrue(all(p.ndim >= 2 for p in optimizer.param_groups[0]["params"]))
        self.assertTrue(all(p.ndim < 2 for p in optimizer.param_groups[1]["params"]))
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 2e-5 / 3)
        for completed in range(1, 33):
            optimizer.step()
            scheduler.step()
            if completed == 2:
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 2e-5)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0)

    def test_runner_pauses_and_resumes_in_distinct_directories(self):
        settings = Settings(epochs=1, microbatch_size=1, gradient_accumulation=1)
        model = tiny_model()
        frozen = {"base": {"config": model.config, "sha256": "synthetic-base"}}
        plan = update_plan(FIXTURES, 1, 1, 1, settings.seed)
        budget = measure_plan(FIXTURES, plan)
        payload = FIXTURES, FIXTURES, {"version": "synthetic-fixture"}, plan, budget
        with TemporaryDirectory() as scratch, patch(
                "lifelm_v02_week_3.sft.__main__.verified_base", return_value=model), patch(
                "lifelm_v02_week_3.sft.__main__.load_inputs", return_value=payload), redirect_stdout(StringIO()):
            first = Path(scratch) / "first"
            second = Path(scratch) / "second"
            args = {**settings.__dict__, "execute": True, "base": None, "device": "cpu", "threads": 2,
                    "checkpoint_every": 0}
            run_training(SimpleNamespace(**args, run_dir=first, resume=None, stop_after_attempt=1), frozen, None)
            resume = first / "attempt-000001.pt"
            saved = resume.read_bytes()
            run_training(SimpleNamespace(**args, run_dir=second, resume=resume, stop_after_attempt=None),
                         frozen, None)
            self.assertEqual(saved, resume.read_bytes())
            records = read_jsonl(second / "metrics.jsonl")
            self.assertEqual([row["kind"] for row in records], ["training", "checkpoint", "sft_validation"])
            self.assertEqual(records[0]["progress"]["attempted_updates"], 2)
            self.assertEqual(records[0]["progress"]["supervised_targets"], 6)


class TestFrozenIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.frozen = preparation()
        cls.tokenizer = load_tokenizer(cls.frozen["base"])
        cls.train, cls.validation, cls.identity = load_dataset(PILOT, None, cls.frozen, cls.tokenizer)

    def test_all_native_labels_start_at_final_prompt_token_and_end_at_eos(self):
        encode = native_encoder()
        total = 0
        for name, examples in (("train", self.train), ("sft_validation", self.validation)):
            for row, example in zip(read_jsonl(PILOT / f"{name}.jsonl"), examples, strict=True):
                planned = encode(row, self.tokenizer)
                prefix = row["tokenization"]["prompt_tokens"]
                self.assertEqual(example.input_ids, tuple(planned["input_ids"]))
                self.assertEqual(example.labels[:prefix - 1], (-100,) * (prefix - 1))
                self.assertEqual(example.labels[prefix - 1:], example.input_ids[prefix:] + (0,))
                self.assertNotIn(0, example.input_ids)
                total += 1
        self.assertEqual(total, 560)

    def test_progressive_shards_and_measured_pilot_budget(self):
        plan = update_plan(self.train, 2, 4, 8, 9513)
        budget = measure_plan(self.train, plan)
        self.assertEqual(plan, update_plan(self.train, 2, 4, 8, 9513))
        self.assertEqual(budget["totals"], {"examples": 1024, "input_positions": 84366,
                                             "padded_positions": 6886, "supervised_targets": 23212,
                                             "eos_targets": 1024})
        self.assertEqual([budget["milestones"][key]["attempt"] for key in
                          ("epoch-01-half", "epoch-01", "epoch-02")], [8, 16, 32])
        shard = update_plan(self.train, 1, 4, 8, 9513, 1)
        ids = [index for update in shard for batch in update.batches for index in batch]
        self.assertEqual(len(set(ids)), 128)
        self.assertEqual({self.train[index].shard for index in ids}, {1})

    def test_reject_unpinned_dataset(self):
        with self.assertRaisesRegex(ValueError, "approved manifest"):
            load_dataset(PILOT.parent, None, self.frozen, self.tokenizer)
        with self.assertRaisesRegex(ValueError, "fixed manifest"):
            load_dataset(PILOT, "0" * 64, self.frozen, self.tokenizer)

    def test_development_uses_frozen_ids_and_existing_settings(self):
        rows = development_rows(self.frozen, "interim")
        with patch("lifelm_v02_week_3.sft.evaluation.generate_text", return_value=("answer", [11], "eos")) as call:
            report = generate_development(tiny_model(), self.tokenizer, self.frozen, "interim")
        self.assertEqual(len(report["entries"]), 16)
        for (baseline, _), actual in zip(rows, call.call_args_list, strict=True):
            self.assertEqual(actual.args[1], baseline["prompt_ids"])
            self.assertEqual(actual.kwargs["max_new_tokens"], 40)
            self.assertEqual(actual.kwargs["temperature"], 0)
            self.assertTrue(actual.kwargs["use_optimized"])

    def test_both_frozen_retention_panels_read_and_verify(self):
        for panel in ("primary", "confirmation"):
            spec, domains = retention_inputs(self.frozen, panel)
            self.assertEqual(spec["sequence_length"], 512)
            for windows, tokens in domains.values():
                self.assertEqual(tuple(tokens.shape), (32, 513))
                self.assertTrue(all(r["panel"] == panel for r in windows))

    def test_retention_delta_on_uniform_fixture(self):
        model = tiny_model()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        windows = [{"id": "fixture", "offset_0": 5, "base_mean_nll": math.log(17) - 0.06}]
        domains = {d: (windows, torch.tensor([[1, 2, 3]])) for d in ("math", "ml", "english")}
        spec = {"compute": {"batch_size": 4}, "sequence_length": 2}
        with patch("lifelm_v02_week_3.sft.evaluation.retention_inputs", return_value=(spec, domains)):
            result = measure_retention(model, self.frozen, "primary")
        self.assertAlmostEqual(result["domains"]["math"]["mean_delta"], 0.06, places=6)

    def test_combined_gate_respects_generation_review_and_retention_thresholds(self):
        rows = development_rows(self.frozen, "full")
        generation = {"panel": "full", "checkpoint_sha256": "fixture",
                      "entries": [{"id": r["id"], "candidate": {"stop": "eos"}} for _, r in rows]}
        review = {"checkpoint_sha256": "fixture", "clear_regression": {"math": False, "ml": False, "rag": False},
                  "rows": [{"id": r["id"], "grade": 2, "base_format": False, "candidate_format": True}
                           for _, r in rows]}
        retention = {"panel": "primary", "checkpoint_sha256": "fixture",
                     "domains": {d: {"mean_delta": 0.05} for d in ("math", "ml", "english")}}
        self.assertEqual(score_gate(self.frozen, generation, retention, review)["decision"], "pass")
        retention["domains"]["math"]["mean_delta"] = 0.051
        self.assertEqual(score_gate(self.frozen, generation, retention, review)["decision"], "retention_provisional")
        review["clear_regression"]["rag"] = True
        self.assertEqual(score_gate(self.frozen, generation, retention, review)["decision"], "behavior_below_gate")
        with self.assertRaisesRegex(ValueError, "full generation panel"):
            score_gate(self.frozen, {**generation, "panel": "interim"}, retention, review)


if __name__ == "__main__":
    unittest.main()
