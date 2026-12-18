import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcl03.config import load_config  # noqa: E402
from fcl03.controller import Controller, ControllerConfig  # noqa: E402


def make_controller(*, historical=False):
    config = load_config(ROOT / "configs/fcl03_config.json")
    controls = ControllerConfig.from_config(config)
    if historical:
        controls.training_deadline_minute = 615
        controls.hard_deadline_minute = 660
    return Controller(controls)


def base_obs(minute, **extra):
    obs = {
        "minute": minute, "observed_minute": minute, "kind": "tier_b",
        "continuation_ce": 2.0, "retention_drift": {"math": 0.0, "ml": 0.0, "english": 0.0},
        "retention_ok": True, "health_ok": True,
        "health": {"repeat4": 0.0, "premature_eos": 0.0, "nonterminal_eos": 0.0},
        "safe_checkpoint": "safe.pt", "save_ok": True,
        "remaining_minutes": 500, "amp_consecutive_skips": 0,
        "reuse_epochs": 0.2, "train_ce_decreasing": True,
    }
    obs.update(extra)
    return obs


class ControllerTests(unittest.TestCase):
    def test_initial_coefficients_are_primary(self):
        controller = make_controller()
        self.assertEqual(controller.coefficients, {"sft": 0.70, "replay": 0.30, "prose": 0.0})

    def test_duplicate_and_backwards_observations_rejected(self):
        controller = make_controller()
        controller.observe(base_obs(80))
        actions = controller.observe(base_obs(80))
        self.assertEqual(actions[0]["type"], "reject_stale")
        actions = controller.observe(base_obs(70))
        self.assertEqual(actions[0]["type"], "reject_stale")

    def test_retention_protection_is_one_shot(self):
        controller = make_controller()
        controller.observe(base_obs(80, retention_drift={"math": 0.045, "ml": 0.0, "english": 0.0}))
        actions = controller.observe(base_obs(140, retention_drift={"math": 0.046, "ml": 0.0, "english": 0.0}))
        self.assertEqual(actions[0]["type"], "retention_protection")
        self.assertAlmostEqual(controller.coefficients["replay"], 0.40)
        actions = controller.observe(base_obs(145, retention_drift={"math": 0.047, "ml": 0.0, "english": 0.0}))
        self.assertNotIn(actions[0]["type"], {"retention_protection", "rollback"})

    def test_severe_drift_rolls_back_and_stops_at_second_breach(self):
        controller = make_controller()
        actions = controller.observe(base_obs(80, retention_drift={"math": 0.06, "ml": 0.0, "english": 0.0}))
        self.assertEqual([action["type"] for action in actions], ["rollback"])
        self.assertAlmostEqual(controller.lr_multiplier, 0.5)
        second = controller.observe(base_obs(90, retention_drift={"math": 0.061, "ml": 0.0, "english": 0.0}))
        self.assertEqual(second[0]["type"], "stop_training")

    def test_amp_skip_limit_stops_training(self):
        controller = make_controller()
        actions = controller.observe(base_obs(80, amp_consecutive_skips=6))
        self.assertEqual(actions[0]["type"], "stop_training")
        self.assertEqual(controller.mode, "STOPPED")

    def test_training_deadline_stops_before_new_work(self):
        controller = make_controller()
        actions = controller.observe(base_obs(615))
        self.assertEqual(actions[0]["type"], "stop_training")
        self.assertEqual(controller.mode, "FINAL_EVAL")

    def test_guard_fresh_fallback_then_severe_drift(self):
        controller = make_controller(historical=True)
        controller.observe(base_obs(135, continuation_ce=2.4, retention_drift={"math": 0.049}))
        controller.observe(base_obs(195, continuation_ce=2.4))
        shared = {
            "kind": "tier_c", "continuation_ce": 2.4, "continuation_base_ce": 2.45,
            "prose_available": True, "forced_prefix": {"fail_rate_at_4": 0.9},
            "health": {"repeat4": 0.5, "premature_eos": 0.1, "nonterminal_eos": 0.02,
                       "role_echo_rate": 0.8},
            "remaining_minutes": 240,
        }
        old = controller.observe(base_obs(195.1, scheduled_minute=195,
                                          applied_answer_targets=3_000_000, **shared))
        self.assertEqual(old[0]["type"], "noop")
        first = controller.observe(base_obs(255.1, scheduled_minute=255,
                                            applied_answer_targets=2_400_000, **shared))
        self.assertEqual(first[0]["type"], "noop")
        self.assertFalse(controller.state["fallback_evaluated"])
        controller.observe(base_obs(315, continuation_ce=2.4))
        result = controller.observe(base_obs(375.1, scheduled_minute=375,
                                             applied_answer_targets=2_600_000, **shared))
        self.assertEqual(result[0]["type"], "fallback")
        self.assertAlmostEqual(controller.coefficients["replay"], 0.40)
        self.assertAlmostEqual(controller.coefficients["prose"], 0.25)
        self.assertEqual(controller.state["prompt_loss"], 0.0)
        rollback = controller.observe(base_obs(435, retention_drift={"math": 0.06}))
        self.assertEqual([action["type"] for action in rollback], ["rollback"])
        self.assertEqual(controller.coefficients["prose"], 0.0)
        self.assertAlmostEqual(controller.lr_multiplier, 0.25)
        self.assertTrue(controller.state["fallback_evaluated"])

    def test_generation_rollback_requires_safe_regression(self):
        controller = make_controller(historical=True)
        health = {"repeat4": 0.45, "premature_eos": 0.17, "nonterminal_eos": 0.02}
        for minute in (135, 255):
            self.assertEqual(controller.observe(base_obs(minute, kind="tier_c", health=health))[0]["type"], "noop")
        safe = {"repeat4": 0.20, "premature_eos": 0.10, "nonterminal_eos": 0.01}
        first = controller.observe(base_obs(375, kind="tier_c", health=health, safe_health=safe))
        self.assertEqual(first[0]["type"], "noop")
        second = controller.observe(base_obs(495, kind="tier_c", health=health, safe_health=safe))
        self.assertEqual(second[0]["type"], "rollback")

    def test_consolidation_removes_prose(self):
        controller = make_controller(historical=True)
        controller.state["flags"]["fallback"] = True
        controller.state["state"] = "FALLBACK_INTERLEAVED"
        controller.state["coefficients"] = {"sft": 0.45, "replay": 0.30, "prose": 0.25}
        actions = controller.observe(base_obs(500))
        self.assertEqual(actions[0]["type"], "consolidation")
        self.assertEqual(controller.coefficients["prose"], 0.0)
        self.assertAlmostEqual(controller.coefficients["sft"] + controller.coefficients["replay"], 1.0)

    def test_capped_progress_fallback_still_requires_fresh_evidence_and_exposure(self):
        import math
        controller = make_controller(historical=True)
        planned = 7772
        def obs(ref, actual, **extra):
            attempt = math.ceil(planned * (ref - 15) / 600)
            return base_obs(actual, reference_minute=ref, scheduled_minute=ref,
                            schedule_policy="owner-capped-progress-v1", scheduled_attempt=attempt,
                            attempted=attempt, planned_attempts=planned, **extra)
        controller.observe(obs(135, 29, continuation_ce=2.4, retention_drift={"math": 0.049}))
        controller.observe(obs(195, 40, continuation_ce=2.4))
        shared = {"kind": "tier_c", "continuation_ce": 2.4, "continuation_base_ce": 2.45,
                  "prose_available": True, "forced_prefix": {"fail_rate_at_4": 0.9},
                  "health": {"repeat4": 0.5, "premature_eos": 0.1, "nonterminal_eos": 0.02},
                  "remaining_minutes": 500}
        invalid = obs(255, 51, applied_answer_targets=3_000_000, **shared)
        invalid["attempted"] -= 1
        self.assertEqual(controller.observe(invalid)[0]["type"], "reject_stale")
        first = controller.observe(obs(255, 52, applied_answer_targets=2_400_000, **shared))
        self.assertEqual(first[0]["type"], "noop")
        self.assertFalse(controller.state["fallback_evaluated"])
        controller.observe(obs(315, 63, continuation_ce=2.4))
        second = controller.observe(obs(375, 74, applied_answer_targets=2_600_000, **shared))
        self.assertEqual(second[0]["type"], "fallback")
        self.assertAlmostEqual(controller.coefficients["replay"], 0.40)
        self.assertAlmostEqual(controller.coefficients["prose"], 0.25)
        restored = Controller(controller.config, controller.state_dict())
        self.assertEqual(restored.observe(obs(495, 97))[0]["type"], "consolidation")
        self.assertEqual(restored.coefficients["prose"], 0.0)
        self.assertTrue(restored.state["fallback_evaluated"])
        # Real wall-clock safety is not replaced by the research phase label.
        self.assertEqual(restored.observe(obs(555, 615))[0]["type"], "stop_training")

    def test_early_attempt_ids_cannot_trigger_fallback(self):
        controller = make_controller()
        for minute in (135, 137):
            controller.observe(base_obs(minute, continuation_ce=2.4))
        for minute, attempt in ((140, 255), (145, 375)):
            actions = controller.observe(base_obs(
                minute, kind="tier_c", scheduled_attempt=attempt, scheduled_minute=None,
                applied_answer_targets=3_000_000, continuation_ce=2.4, continuation_base_ce=2.45,
                health={"repeat4": 0.5, "premature_eos": 0.1, "nonterminal_eos": 0.02},
                forced_prefix={"fail_rate_at_4": 0.9}, prose_available=True, remaining_minutes=60))
            self.assertEqual(actions[0]["type"], "noop")
        self.assertFalse(controller.state["fallback_evaluated"])
        self.assertEqual(controller.coefficients["prose"], 0)


if __name__ == "__main__":
    unittest.main()
