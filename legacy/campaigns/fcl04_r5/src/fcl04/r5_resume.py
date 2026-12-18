"""Authenticate the R4 boundary and adopt its weights without rewriting exposures."""
from pathlib import Path
import time

import torch

from fcl03.checkpointing import starting_weights, weights_digest
from .data import _receipt, canonical
from .r5_policy import boundary_decision


R4_REASON = "sft: generation_or_public_gate (retention_safe_export_only)"
R4_CURSOR = 240
R4_RETAINED = 40
R4_ELAPSED = 885  # Rounded up from the published R3 and R4 elapsed totals.
R4_SHA = "24ff571dc1f9716b64ef9202634a66b4115dd2d4a2f244de05634a55e8e31833"
R4_WEIGHTS = Path("sft/milestones/review-required-240.pt")


def r4_pending(ledger, cfg, updates):
    if not cfg.get("sft_first"):
        return None
    terminal = ledger.get("terminal")
    if not terminal or terminal.get("reason") != R4_REASON or ledger.get("r5_resume") is not None:
        return None
    stage = ledger.get("result_sft")
    rows = ledger.db.execute("SELECT idx, status FROM attempts WHERE phase='sft' ORDER BY idx").fetchall()
    expected = [(i, "retained" if i < R4_RETAINED else "discarded_rollback") for i in range(R4_CURSOR)]
    if (stage != terminal["stages"]["sft"] or not stage["retention"]["formal_pass"]
            or stage["retained_updates"] != R4_RETAINED or stage["reserved_attempts"] != R4_CURSOR
            or rows != expected or ledger.get("rollback_used") is not None or len(updates) <= R4_CURSOR):
        raise ValueError("R4 boundary or consumed attempt statuses differ from the authenticated recovery")
    monitor = boundary_decision(stage["evaluation"], terminal["baseline"]["parent"], {})
    if monitor["hard"] or not ledger.get("r4_resume"):
        raise ValueError("R4 attempt 240 is unsuitable for continuation")
    return monitor


def check_charged_prefix(ledger, data, updates, replay_context, *, prefix=R4_CURSOR):
    rows = ledger.db.execute("SELECT idx, receipt FROM attempts WHERE phase='sft' ORDER BY idx").fetchall()
    if len(rows) < prefix or len(rows) > len(updates):
        raise ValueError("Saved SFT exposure cursor lies outside the production plan")
    for i, (idx, saved) in enumerate(rows):
        if idx != i or saved != canonical(_receipt(data, [updates[i]], replay_context)).decode():
            raise ValueError(f"Archived exposure differs from frozen plan at attempt {i+1}")


def resumed_clock(ledger, reopening):
    created = ledger.get("r5_runtime_created")
    if created is None and reopening:
        created = time.time() - R4_ELAPSED
        ledger.set("r5_runtime_created", created)
    paused = ledger.get("r5_pause_time")
    if created is not None and paused is not None:
        created += max(0., time.time() - paused)
        with ledger.db:
            ledger.db.execute("UPDATE run SET value=? WHERE key='r5_runtime_created'",
                              (canonical(created).decode(),))
            ledger.db.execute("DELETE FROM run WHERE key='r5_pause_time'")
    return ledger.get("created") if created is None else created


def load_r4_weights(model, output, identity, model_config):
    path = output / R4_WEIGHTS
    state = starting_weights(path, R4_SHA, model_config)
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    progress = payload["posttrain_progress"]
    if (payload["posttrain_identity"] != identity or payload["step"] != R4_CURSOR
            or progress.get("update") != R4_CURSOR or progress.get("attempt_cursor") != R4_CURSOR):
        raise ValueError("Attempt-240 export does not match the preserved campaign and cursor")
    module = model.module if hasattr(model, "module") else model
    module.load_state_dict(state, strict=True)
    return progress, weights_digest(state)


def commit_r4_resume(ledger, checkpoint, observation):
    terminal = ledger.get("terminal")
    if ledger.cursor("sft") != R4_CURSOR or terminal.get("reason") != R4_REASON:
        raise ValueError("R4 adoption no longer matches the ledger")
    audit = {"cursor": R4_CURSOR, "scheduled_attempts_preserved": R4_CURSOR, "replayed_attempts": 0,
             "checkpoint_updates": R4_CURSOR, "scheduler_update": R4_CURSOR,
             "historical_discarded_updates_now_represented_in_weights": R4_CURSOR - R4_RETAINED,
             "prior_attempt_statuses_preserved": True,
             "optimizer_state": "fresh", "amp_scaler": "fresh", "candidate_sha256": R4_SHA,
             "recovery_weights_sha256": checkpoint["weights_sha256"], "boundary_observation": observation}
    with ledger.db:
        ledger.db.executemany("INSERT INTO run VALUES (?, ?)", (
            ("r4_terminal", canonical(terminal).decode()), ("r5_resume", canonical(audit).decode())))
        ledger.db.execute("DELETE FROM run WHERE key IN ('terminal', 'result_sft')")
    return audit
