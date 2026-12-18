import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from fcl03.checkpointing import (  # noqa: E402
    CheckpointManager, load_checkpoint, restore_training_state, weights_digest,
)
from fcl03.modeling import TrainingLifeLM  # noqa: E402

TINY = {"vocab_size": 64, "d_model": 32, "num_heads": 2,
        "transformer_blocks": 2, "context_length": 128}


class CheckpointTests(unittest.TestCase):
    def _setup(self, directory):
        torch.manual_seed(5)
        model = TrainingLifeLM(TINY)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        manager = CheckpointManager(directory, model, optimizer, {"minute": 1.0}, scaler,
                                    identity="test", rank=0, world=1,
                                    device=torch.device("cpu"))
        return model, optimizer, scaler, manager

    def test_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, optimizer, scaler, manager = self._setup(tmp)
            before = weights_digest(model.state_dict())
            receipt = manager.save("recovery", "u000001", progress={"update": 1})
            self.assertTrue(Path(receipt["path"]).exists())
            payload = load_checkpoint(Path(receipt["path"]))
            self.assertEqual(weights_digest(payload["model"]), before)
            with torch.no_grad():
                next(model.parameters()).add_(1.0)
            state = restore_training_state(payload, model, optimizer, scaler, torch.device("cpu"))
            self.assertEqual(state["progress"]["update"], 1)
            self.assertEqual(weights_digest(model.state_dict()), before)

            payload["weights_sha256"] = "0" * 64
            tampered = Path(tmp) / "tampered.pt"
            torch.save(payload, tampered)
            with self.assertRaises(ValueError):
                load_checkpoint(tampered)

    def test_optimizer_state_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, optimizer, scaler, manager = self._setup(tmp)
            loss = sum(p.pow(2).sum() for p in model.parameters())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            receipt = manager.save("durable", "u000002", progress={"update": 2})
            payload = load_checkpoint(Path(receipt["path"]))
            saved = [s["exp_avg"].clone() for s in optimizer.state.values() if "exp_avg" in s]

            _, fresh_optimizer, fresh_scaler, _ = self._setup(tmp)
            restore_training_state(payload, model, fresh_optimizer, fresh_scaler, torch.device("cpu"))
            restored = [s["exp_avg"] for s in fresh_optimizer.state.values() if "exp_avg" in s]
            self.assertEqual(len(saved), len(restored))
            for a, b in zip(saved, restored):
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
