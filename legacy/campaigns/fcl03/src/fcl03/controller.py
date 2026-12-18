"""Deterministic adaptive checkpoint controller.

The controller never searches hyperparameters.  It applies a small, persisted
set of pre-declared decisions with one-shot intervention counters.  Every
decision is derived from a fresh observation supplied by the training engine;
stale observations are rejected.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

STATES = ("PRIMARY_SFT", "FALLBACK_INTERLEAVED", "CONSOLIDATION", "FINAL_EVAL", "EXPORT", "STOPPED")


def _now(state: dict, key: str, default: float) -> float:
    return float(state.get(key, default))


@dataclass
class ControllerConfig:
    retention: dict
    overfit: dict
    degeneration: dict
    fallback: dict
    amp: dict
    deadline: dict
    intervention_limits: dict
    objective: dict
    consolidation_minute: float
    fallback_window: list
    training_deadline_minute: float
    hard_deadline_minute: float
    retention_lr_multiplier: float

    @classmethod
    def from_config(cls, config):
        return cls(
            retention=dict(config["controller.retention"]),
            overfit=dict(config["controller.overfit"]),
            degeneration=dict(config["controller.degeneration"]),
            fallback=dict(config["controller.fallback"]),
            amp=dict(config["controller.amp"]),
            deadline=dict(config["controller.deadline"]),
            intervention_limits=dict(config["controller.intervention_limits"]),
            objective=dict(config["objective"]),
            consolidation_minute=float(config["campaign.consolidation_minute"]),
            fallback_window=list(config["campaign.fallback_eligible_window_minutes"]),
            training_deadline_minute=float(config["campaign.training_deadline_minute"]),
            hard_deadline_minute=float(config["campaign.hard_deadline_minutes"]),
            retention_lr_multiplier=float(config["optimizer.retention_lr_multiplier"]),
        )


def fresh_state() -> dict:
    return {
        "state": "PRIMARY_SFT",
        "last_observation_minute": -1.0,
        "last_kind": None,
        "last_safe_checkpoint": None,
        "best_continuation": None,
        "best_health": None,
        "coefficients": {"sft": 0.70, "replay": 0.30, "prose": 0.0},
        "lr_multiplier": 1.0,
        "interventions": {"retention_protection": 0, "fallback_transition": 0,
                          "rollback": 0, "consolidation": 0,
                          "optimizer_reset": 0, "optimizer_reset_for_fallback": 0},
        "flags": {"retention_protection": False, "fallback": False,
                  "rollback": False, "consolidation": False},
        "retention_protection_lr_reduced": False,
        "continuation_history": [],
        "retention_history": [],
        "health_history": [],
        "fallback_window_used": [],
        "fallback_evaluated": False,
        "prompt_loss": 0.0,
        "repeat_streak": 0,
        "eos_streak": 0,
        "overfit_streak": 0,
        "degeneration_streak": 0,
        "retention_warning_streak": 0,
        "events": [],
    }


class Controller:
    def __init__(self, config, state: dict | None = None):
        self.config = config
        self.state = copy.deepcopy(state) if state else fresh_state()
        if not state:
            self.state["coefficients"] = dict(config.objective["primary"])
        if self.state["state"] not in STATES:
            raise ValueError("invalid persisted controller state")

    # -- persistence --------------------------------------------------------
    def state_dict(self) -> dict:
        return copy.deepcopy(self.state)

    def export_json(self, path) -> None:
        path.write_text(json.dumps(self.state, indent=2) + "\n")

    @property
    def coefficients(self) -> dict:
        return dict(self.state["coefficients"])

    @property
    def lr_multiplier(self) -> float:
        return float(self.state["lr_multiplier"])

    @property
    def mode(self) -> str:
        return self.state["state"]

    # -- helpers ------------------------------------------------------------
    def _event(self, minute: float, kind: str, action: dict, detail: dict | None = None) -> dict:
        record = {"minute": round(float(minute), 3), "kind": kind, "action": action,
                  "detail": detail or {}, "state": self.state["state"]}
        self.state["events"].append(record)
        return action

    def _limit(self, key: str) -> int:
        return int(self.config.intervention_limits[key])

    def _can(self, flag: str) -> bool:
        return self.state["interventions"][flag] < self._limit(flag)

    def _observe_continuation(self, obs: dict) -> None:
        value = obs.get("continuation_ce")
        if value is None:
            return
        record = {
            "minute": float(obs["minute"]),
            "reference_minute": float(obs.get("reference_minute", obs["minute"])),
            "kind": obs["kind"],
            "ce": float(value),
            "train_ce": obs.get("train_ce"),
            "retention_ok": bool(obs.get("retention_ok", False)),
            "health_ok": bool(obs.get("health_ok", False)),
            "checkpoint": obs.get("checkpoint"),
        }
        self.state["continuation_history"].append(record)
        eligible = [r for r in self.state["continuation_history"] if r["retention_ok"] and r["health_ok"]]
        if eligible:
            best = min(eligible, key=lambda r: (r["ce"], -r["minute"]))
            current = self.state["best_continuation"]
            if current is None or best["ce"] < current["ce"]:
                self.state["best_continuation"] = dict(best)

    def _observe_health(self, obs: dict) -> None:
        health = obs.get("health")
        if not health:
            return
        self.state["health_history"].append({
            "minute": float(obs["minute"]),
            "repeat4": float(health.get("repeat4", 0.0)),
            "premature_eos": float(health.get("premature_eos", 0.0)),
            "nonterminal_eos": float(health.get("nonterminal_eos", 0.0)),
            "checkpoint": obs.get("checkpoint"),
        })

    def _observe_retention(self, obs: dict) -> tuple[float, bool]:
        drift = obs.get("retention_drift") or {}
        maximum = max((float(v) for v in drift.values()), default=-1e9)
        if drift:
            self.state["retention_history"].append({
                "minute": float(obs["minute"]), "max_drift": maximum,
                "drift": {k: float(v) for k, v in drift.items()},
                "checkpoint": obs.get("checkpoint"),
            })
        return maximum, bool(obs.get("retention_confirmed", False))

    # -- decision entry point ----------------------------------------------
    def observe(self, obs: dict) -> list[dict]:
        minute = float(obs.get("minute", -1))
        observed_minute = float(obs.get("observed_minute", minute))
        kind = obs.get("kind", "tier_b")
        # A reference minute labels a research phase, never an actual clock.
        # Require the corresponding exact attempted-update boundary.
        progress_mode = obs.get("schedule_policy") == "owner-capped-progress-v1"
        if progress_mode:
            reference = obs.get("reference_minute")
            planned = obs.get("planned_attempts", 0)
            attempt = obs.get("attempted")
            import math
            if (not isinstance(reference, (int, float)) or not 15 < reference <= 615
                    or planned <= 0 or attempt != obs.get("scheduled_attempt")
                    or attempt != math.ceil(planned * (reference - 15) / 600)
                    or obs.get("scheduled_minute") != reference):
                return [{"type": "reject_stale", "reason": "invalid progress milestone"}]
            phase_minute = reference
        else:
            phase_minute = minute
        max_age = float(self.config.retention["max_observation_age_minutes"])
        if minute < 0:
            return [{"type": "reject_stale", "reason": "missing minute"}]
        if minute < float(self.state["last_observation_minute"]):
            return [{"type": "reject_stale", "reason": "time moved backwards"}]
        if observed_minute > minute or minute - observed_minute > max_age:
            return [{"type": "reject_stale", "reason": "observation older than the freshness window"}]
        if kind == self.state["last_kind"] and minute <= float(self.state["last_observation_minute"]):
            return [{"type": "reject_stale", "reason": "duplicate non-advancing observation"}]
        self.state["last_observation_minute"] = minute
        self.state["last_kind"] = kind

        # Priority 1: fatal numerical / storage / deadline failure.
        if kind == "fatal" or not obs.get("save_ok", True) or obs.get("nonfinite", False):
            reason = obs.get("reason") or "fatal numerical or storage failure"
            self.state["state"] = "STOPPED"
            return [self._event(minute, kind, {"type": "stop_training", "reason": reason}),
                    {"type": "export_best", "reason": reason}]
        skips = int(obs.get("amp_consecutive_skips", 0))
        if skips >= int(self.config.amp["max_consecutive_skips"]):
            reason = f"{skips} consecutive AMP skips"
            self.state["state"] = "STOPPED"
            return [self._event(minute, kind, {"type": "stop_training", "reason": reason}),
                    {"type": "export_best", "reason": reason}]

        # Priority 1b: hard wall-clock deadline.  No new operation is started.
        if minute >= self.config.hard_deadline_minute:
            self.state["state"] = "EXPORT"
            return [self._event(minute, kind, {"type": "export", "reason": "hard deadline"})]
        if minute >= self.config.training_deadline_minute and kind not in ("final",):
            self.state["state"] = "FINAL_EVAL"
            return [self._event(minute, kind, {"type": "stop_training", "reason": "training deadline"}),
                    {"type": "final_evaluate"}]
        if float(obs.get("remaining_minutes", 1e9)) <= float(self.config.deadline["min_minutes_to_save"]):
            self.state["state"] = "STOPPED"
            return [self._event(minute, kind, {"type": "stop_training", "reason": "insufficient time to save"}),
                    {"type": "export_best"}]

        if float(obs.get("reuse_epochs", 0.0)) >= 3.5:
            self.state["state"] = "FINAL_EVAL"
            return [self._event(minute, kind, {"type": "stop_training", "reason": "SFT reuse exhausted"})]

        retention_only = kind == "early_retention"
        if not retention_only:
            self._observe_continuation(obs)
        maximum, _ = self._observe_retention(obs)
        if kind == "tier_c":
            self._observe_health(obs)
        obs_safe = obs.get("safe_checkpoint") or self.state["last_safe_checkpoint"]

        # P2: severe retention drift takes priority over other interventions.
        if maximum > float(self.config.retention["severe_drift"]):
            if self._can("rollback") and obs_safe:
                self.state["flags"]["retention_protection"] = True
                self.state["interventions"]["retention_protection"] = 1
                return [self._rollback(minute, kind, obs_safe, "severe retention drift", protected=True)]
            self.state["state"] = "FINAL_EVAL"
            reason = ("severe retention drift after allowed rollback" if self.state["flags"]["rollback"]
                      else "severe retention drift without safe rollback")
            return [self._event(minute, kind, {"type": "stop_training", "reason": reason})]

        # P3: rising heldout continuation CE and falling observed training CE.
        if kind == "tier_b":
            checks = [row for row in self.state["continuation_history"] if row["kind"] == "tier_b"]
            worsening = False
            if len(checks) >= 2:
                previous, current = checks[-2:]
                worsening = (current["ce"] - previous["ce"] >= self.config.overfit["deterioration_nats"]
                             and previous["train_ce"] is not None and current["train_ce"] is not None
                             and current["train_ce"] < previous["train_ce"])
            self.state["overfit_streak"] = self.state["overfit_streak"] + 1 if worsening else 0
            if (phase_minute >= 195 and obs.get("reuse_epochs", 0.0) >= self.config.overfit["min_reuse_epochs"]
                    and self.state["overfit_streak"] >= self.config.overfit["consecutive_checks"]):
                self.state["state"] = "FINAL_EVAL"
                if (self._can("rollback") and obs_safe
                        and self.state.get("safe_checkpoint_kind") != "base_retention_only"):
                    action = self._rollback(minute, kind, obs_safe, "persistent continuation overfit")
                    action["stop_after_rollback"] = True
                    return [action]
                return [self._event(minute, kind, {"type": "stop_training",
                                                    "reason": "persistent continuation overfit"})]

        # A shared Tier B and Tier C measurement counts once for warnings.
        band = self.config.retention["early_warning_band_low"] <= maximum <= self.config.retention["early_warning_band_high"]
        strong = maximum >= self.config.retention["early_warning_single"]
        if kind == "tier_b" or retention_only:
            self.state["retention_warning_streak"] = self.state["retention_warning_streak"] + 1 if band else 0
        if self._can("retention_protection") and (strong or self.state["retention_warning_streak"] >= 2):
            self.state["interventions"]["retention_protection"] += 1
            self.state["flags"]["retention_protection"] = True
            self._weights(replay=float(self.config.objective["protected_replay"]))
            if strong:
                self.state["lr_multiplier"] *= self.config.retention_lr_multiplier
                self.state["retention_protection_lr_reduced"] = True
            return [self._event(minute, kind, {"type": "retention_protection",
                                                "reason": f"retention drift {maximum:.4f}",
                                                "coefficients": self.coefficients,
                                                "lr_multiplier": self.lr_multiplier})]

        if retention_only:
            return [self._event(minute, kind, {"type": "noop"})]

        # P5: compare fresh generation against a generation-eligible safe state.
        if kind == "tier_c" and phase_minute >= 135:
            health = obs.get("health") or {}
            safe = obs.get("safe_health")
            limits = self.config.degeneration
            repeat_bad = eos_bad = False
            if safe is not None and health:
                repeat_bad = (health["repeat4"] > limits["repeat_fourgram_rate"]
                              and health["repeat4"] - safe["repeat4"] >= limits["min_worsening"])
                eos_bad = (health["premature_eos"] > limits["premature_eos_rate"]
                           and health["nonterminal_eos"] > limits["nonterminal_eos_probability"]
                           and health["premature_eos"] - safe["premature_eos"] >= limits["min_worsening"])
            for key, condition in (("repeat_streak", repeat_bad), ("eos_streak", eos_bad)):
                self.state[key] = self.state[key] + 1 if condition else 0
            if (obs_safe and self._can("rollback")
                    and max(self.state["repeat_streak"], self.state["eos_streak"]) >= limits["consecutive_checks"]):
                return [self._rollback(minute, kind, obs_safe, "persistent generation deterioration")]

        # P6: only the scheduled 255/375 strategic generation sample can decide.
        strategic = obs.get("scheduled_minute", minute)
        if (kind == "tier_c" and strategic in self.config.fallback_window
                and (progress_mode or 0 <= observed_minute - strategic <= 3.5)
                and 0 <= minute - observed_minute <= 3.5
                and not self.state["fallback_evaluated"]):
            options = self.config.fallback
            enough = obs.get("applied_answer_targets", 0) >= options["min_applied_answer_targets"]
            if enough or strategic >= self.config.fallback_window[-1]:
                self.state["fallback_evaluated"] = True
            checks = [row for row in self.state["continuation_history"]
                      if row["kind"] == "tier_b" and row.get("reference_minute", row["minute"]) >= 135
                      and row["minute"] < minute]
            base = obs.get("continuation_base_ce")
            recent = checks[-options["min_continuation_observations"]:]
            ce = obs.get("continuation_ce")
            health = obs.get("health") or {}
            prefix = obs.get("forced_prefix") or {}
            stalled = (len(recent) == options["min_continuation_observations"] and base is not None
                       and ce is not None and all(base - row["ce"] < options["max_base_relative_improvement"]
                                                  for row in recent)
                       and base - ce < options["max_base_relative_improvement"])
            if (enough and stalled and health.get("repeat4", 0.0) > 0.22
                    and prefix.get("fail_rate_at_4", 0.0) > 0.50
                    and maximum < options["max_retention_drift"] and obs.get("retention_drift")
                    and obs.get("remaining_minutes", 0.0) >= options["min_remaining_minutes"]
                    and (not progress_mode or 615 - phase_minute >= options["min_remaining_minutes"])
                    and obs.get("prose_available") and self._can("fallback_transition")):
                self.state["flags"]["fallback"] = True
                self.state["interventions"]["fallback_transition"] += 1
                self.state["interventions"]["optimizer_reset"] += 1
                self.state["interventions"]["optimizer_reset_for_fallback"] += 1
                self.state["fallback_window_used"].append(strategic)
                self.state["state"] = "FALLBACK_INTERLEAVED"
                self._weights(prose=float(self.config.objective["fallback"]["prose"]))
                return [self._event(minute, kind, {"type": "fallback", "coefficients": self.coefficients,
                                                    "reset_optimizer": True})]

        # P7: remove the fallback stream at the predeclared consolidation boundary.
        if phase_minute >= self.config.consolidation_minute and self.coefficients["prose"] > 0:
            return [self.end_prose(minute, "scheduled consolidation")]
        return [self._event(minute, kind, {"type": "noop"})]

    def _weights(self, *, replay=None, prose=None):
        current = self.state["coefficients"]
        replay = current["replay"] if replay is None else replay
        prose = current["prose"] if prose is None else prose
        self.state["coefficients"] = {"sft": 1.0 - replay - prose, "replay": replay, "prose": prose}

    def _rollback(self, minute, kind, checkpoint, reason, *, protected=False):
        self.state["interventions"]["rollback"] += 1
        self.state["flags"]["rollback"] = True
        self.state["lr_multiplier"] *= self.config.retention_lr_multiplier
        self.state["last_safe_checkpoint"] = checkpoint
        if protected:
            self._weights(replay=float(self.config.objective["protected_replay"]), prose=0.0)
            if self.state["flags"]["fallback"]:
                self.state["state"] = "CONSOLIDATION"
                self.state["flags"]["consolidation"] = True
        return self._event(minute, kind, {"type": "rollback", "checkpoint": checkpoint,
                                           "reason": reason, "lr_multiplier": self.lr_multiplier,
                                           "coefficients": self.coefficients})

    def end_prose(self, minute, reason):
        self.state["interventions"]["consolidation"] += 1
        self.state["flags"]["consolidation"] = True
        self.state["state"] = "CONSOLIDATION"
        self._weights(prose=0.0)
        return self._event(minute, "consolidation", {"type": "consolidation",
                                                     "reason": reason, "coefficients": self.coefficients})

    # -- explicit transitions used by the engine after actions -----------------
    def mark_final_evaluation(self) -> None:
        if self.state["state"] not in ("STOPPED", "EXPORT"):
            self.state["state"] = "FINAL_EVAL"

    def mark_export(self) -> None:
        self.state["state"] = "EXPORT"

    def mark_stopped(self, reason: str) -> None:
        self.state["state"] = "STOPPED"
        self.state["events"].append({"minute": self.state["last_observation_minute"],
                                     "kind": "engine", "action": {"type": "stop", "reason": reason},
                                     "detail": {}, "state": "STOPPED"})
