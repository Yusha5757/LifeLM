"""Orchestration simulation and evaluation-policy regressions. Requires no GPU."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import campaign, policy


def make_candidate(name, hits, families, drift, updates=125):
    arm = policy.Arm(name)
    return {"key": name, "arm": policy.asdict(arm), "updates": updates,
            "score": {"strict": hits, "gain": hits, "families": families, "relaxed": hits,
                      "max_proxy_delta": drift, "repeated_word_trigrams": 0}}


class PolicyTests(unittest.TestCase):
    def test_quota_uses_more_conservative_bound_and_leaves_finalization(self):
        self.assertEqual(policy.session_budget(11, 26.5, 2, 60), (38820, 39600))
        self.assertEqual(policy.session_budget(11, 10, 2, 90), (17190, 18000))
        with self.assertRaises(ValueError):
            policy.session_budget(11, 1, 2, 500)

    def test_proxies_distinguish_correctness_from_strict_output(self):
        self.assertEqual(policy.matches("The answer is 9.", "9", "integer"), (False, True))
        self.assertEqual(policy.matches("9 or 3", "9", "integer"), (False, False))
        self.assertEqual(policy.matches("[1, 2]", "[1,2]", "json"), (True, True))
        self.assertEqual(policy.matches('{"a":1,"a":1}', '{"a":1}', "json"), (False, False))
        self.assertEqual(policy.matches("Cannot be determined.", "unknown", "words"), (True, True))

    def test_report_is_paired_with_base_and_disjoint_family_count(self):
        task = {"q": {"answer": "1", "validator": "integer", "family_id": "f", "category": "math"}}
        common = {"replay_monitor_nll": {"math": 3., "ml": 2., "english": 2.},
                  "answer_nll": 2., "eos_nll": 2.}
        base = {**common, "generated": [{"id": "q", "response": "1", "stop": "max_tokens"}]}
        current = {**common, "generated": [{"id": "q", "response": "1", "stop": "eos"}]}
        score = policy.summarize(current, base, task)
        self.assertEqual((score["strict"], score["base_strict"], score["gain"], score["families"]), (1, 0, 1, 1))
        with self.assertRaises(ValueError):
            policy.summarize(current, {**base, "generated": []}, task)

    def test_pareto_and_promotion_require_breadth_and_retention_proxy(self):
        safe = make_candidate("safe", 4, 2, .01)
        drift = make_candidate("drift", 8, 4, .2)
        dominated = make_candidate("dominated", 3, 2, .08)
        candidates = [safe, drift, dominated]
        self.assertEqual({item["key"] for item in policy.pareto(candidates)}, {"safe", "drift"})
        arm = policy.followups(candidates, set(), 300)[0]
        self.assertEqual((arm.parent, arm.limit), ("safe", 300))
        self.assertEqual(policy.followups([drift], set(), 300)[0].name, "behavior-focus")
        no_gain = make_candidate("no-gain", 4, 2, .01)
        no_gain["score"]["gain"] = 0
        self.assertEqual(policy.followups([no_gain], set(), 300)[0].name, "behavior-focus")

    def test_plateau_and_forgetting_stop_conditions(self):
        s = {"strict": 2, "relaxed": 3, "answer_nll": 2., "max_proxy_delta": .01}
        self.assertIsNone(policy.early_stop([s, s, s]))
        self.assertIn("no meaningful", policy.early_stop([s, s, s, s]))
        self.assertIn("excessive", policy.early_stop([s, {**s, "max_proxy_delta": .15},
                                                     {**s, "max_proxy_delta": .18}]))


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args = SimpleNamespace(out=Path(tmp.name) / "campaign", hours=.75, quota_hours=5, charge_factor=2,
                               spent_seconds=0, plan=None)
        self.run = campaign.Campaign(args)
        self.run.devices = [0, 1]
        self.run.profile = {0: .5, 1: .5}
        self.run.check_monitor = Mock()
        self.run.backup_and_prune = Mock()
        self.run.note = Mock()

    def job(self, code, log="", stage="screen", gpu=0):
        arm = policy.Arm(f"test-{gpu}", stage=stage, microbatch=8)
        directory = self.run.runs / arm.name
        directory.mkdir()
        log_path = self.run.runs / (arm.name+".log")
        log_path.write_text(log)
        process = Mock()
        process.poll.return_value = code
        job = campaign.Job(arm, gpu, directory, directory/"config.json", log_path,
                           process, time.monotonic(), 8)
        self.run.active[gpu] = job
        return job

    def test_competing_arms_queue_behind_two_gpu_slots(self):
        staged = []
        self.run.manifest = {"files": {"screen.jsonl": {"rows": 8000}}}
        self.run.storage_available = Mock(return_value=16*campaign.GIB)
        current = self.run.active

        def launch(arm, gpu):
            self.assertNotIn(gpu, current)
            staged.append((arm.name, gpu, len(current) + 1))
            current[gpu] = SimpleNamespace(arm=arm)

        def tick(queue):
            if len(current) == 2 or (current and not queue):
                current.pop(next(iter(current)))

        self.run.launch = launch
        self.run.poll = tick
        with patch.object(campaign.time, "sleep"), patch.object(policy, "followups", return_value=[]):
            self.run.train()
        self.assertEqual(len(staged), 4)
        self.assertEqual(max(count for _, _, count in staged), 2)
        self.assertEqual({gpu for _, gpu, _ in staged}, {0, 1})

    def test_simulated_gpu_loss_keeps_other_arm_active(self):
        self.job(1, "RuntimeError: GPU has fallen off the bus")
        healthy = self.job(None, gpu=1)
        self.run.poll([])
        self.assertEqual(self.run.devices, [1])
        self.assertIn(1, self.run.active)
        healthy.process.terminate.assert_not_called()

    def test_simulated_oom_queues_one_smaller_fresh_layout(self):
        self.job(2, "RuntimeError: CUDA out of memory")
        queue = []
        self.run.poll(queue)
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue[0].microbatch, 4)
        self.assertIsNone(queue[0].parent)

    def test_simulated_approaching_deadline_or_disk_stops_cooperatively(self):
        job = self.job(None)
        self.run.time_left = Mock(return_value=100)
        self.run.poll([])
        self.assertEqual(job.stopping, "time ceiling")
        job.process.terminate.assert_called_once()
        job.stopping = None
        self.run.time_left = Mock(return_value=1000)
        self.run.storage_available = Mock(return_value=500_000_000)
        self.run.poll([])
        self.assertEqual(job.stopping, "storage pressure")

    def test_exact_recovery_requires_digest_and_awards_retry(self):
        job = self.job(1, "transient process crash")
        weights = job.directory / "resume-00000008.pt"
        weights.write_bytes(b"checkpoint fixture")
        receipt = {"file": weights.name, "sha256": campaign.file_sha256(weights)}
        (job.directory/"latest.json").write_text(json.dumps(receipt))
        self.assertEqual(campaign.recovery_pointer(job.directory), receipt)
        self.run.launch = Mock()
        self.run.storage_available = Mock(return_value=10*campaign.GIB)
        self.run.poll([])
        self.run.launch.assert_called_once()
        self.assertEqual(self.run.launch.call_args.kwargs["resume"], job.directory)
        weights.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            campaign.recovery_pointer(job.directory)

    def test_simulated_campaign_finalizes_success_and_partial(self):
        fake = Mock()
        fake.terminate = Mock()
        fake.wait = Mock(return_value=0)
        self.run.prepare = Mock()
        self.run.finish_evaluation = Mock()
        self.run.run_preflight = Mock(side_effect=lambda: self.run.preflight.update({0: {}, 1: {}}))
        snapshot = make_candidate("valid", 3, 2, .02)
        snapshot.update({"weights": "candidates/valid.pt", "sha256": "f"*64,
                         "score": {**snapshot["score"], "cases": 40}})
        self.run.train = Mock(side_effect=lambda: self.run.snapshots.append(snapshot))
        with patch.object(campaign.subprocess, "Popen", return_value=fake):
            self.assertEqual(self.run.run(), "SUCCESS")
            self.run.errors.append("one arm failed recoverably")
            self.assertEqual(self.run.run(), "PARTIAL")
        self.assertEqual(json.loads((self.run.out/"session_report.json").read_text())["status"], "PARTIAL")
        self.assertTrue((self.run.out/"SESSION_REPORT.md").is_file())

    def test_failed_required_preflight_never_runs_campaign_training(self):
        self.run.prepare = Mock()
        self.run.run_preflight = Mock(side_effect=RuntimeError("second GPU failed"))
        self.run.train = Mock()
        with patch.object(campaign.subprocess, "Popen", return_value=Mock()):
            self.assertEqual(self.run.run(), "FAILURE")
        self.run.train.assert_not_called()
        self.assertEqual(json.loads((self.run.out/"preflight_status.json").read_text())["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
