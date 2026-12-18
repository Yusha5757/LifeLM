import io
import sys
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcl03.engine import Trainer, log
from fcl03.visibility import CampaignConsole


class VisibilityTests(unittest.TestCase):
    def test_heartbeat_reports_inflight_phase_without_advancing_progress(self):
        seen = []
        wrote = threading.Event()

        def emit(line):
            seen.append(line)
            wrote.set()

        console = CampaignConsole(emit, interval_seconds=0.02)
        def await_phase(operation):
            with console.phase(operation):
                start = len(seen)
                for _ in range(5):
                    wrote.clear()
                    if any(operation in line for line in seen[start:]):
                        return
                    self.assertTrue(wrote.wait(2))
                self.fail(f"No heartbeat for {operation}")

        with console.active():
            console.set_progress("attempted=25/650 successful=24 skipped=1")
            await_phase("optimizer attempt 26 (in flight)")
            await_phase("checkpoint write")
        self.assertTrue(all(line.startswith("Heartbeat | still running:") for line in seen))
        self.assertTrue(all("last recorded: attempted=25/650 successful=24 skipped=1" in line for line in seen))

    def test_engine_stdout_flush_and_final_candidate_visibility(self):
        trainer = object.__new__(Trainer)
        trainer.is_main = True
        trainer._full_candidate = Mock(return_value={
            "retention_gate_pass": True, "ce_cont": 2.5, "repeat4": 0.12, "median_length": 18})
        stream = io.StringIO()
        stream.flush = Mock()
        with redirect_stdout(stream):
            log("progress")
            result = trainer._evaluate_final_candidate("final", 1, 0)
        self.assertEqual(stream.flush.call_count, 3)
        self.assertIn("Final candidate 1/4 final started", stream.getvalue())
        self.assertIn("completed | formal_retention_pass=True", stream.getvalue())
        self.assertTrue(result["retention_gate_pass"])


if __name__ == "__main__":
    unittest.main()
