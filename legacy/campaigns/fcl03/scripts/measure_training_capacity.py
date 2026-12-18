"""Measure full production sampler exhaustion and model scenario-independent data limits."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcl03.capacity import sampler_config_sha256, stream_limits, trace_capacity
from fcl03.config import load_config
from fcl03.runtime_data import ML_REDISTRIBUTION_POLICY
from fcl03.timing import TIER_B_MINUTES, TIER_C_MINUTES
from fcl03.pack import Pack, file_sha256


def duration_scenarios(config, result, streams):
    positions = result["per_attempt_primary_input_positions"]
    prose_positions = config["distributed.prose_windows_global"] * config["distributed.prose_window_targets"]
    replay_positions = config["distributed.replay_windows_per_domain"] * config["distributed.replay_window_targets"]
    rows_per_batch = config["distributed.sft_global_batch_sequences"]
    stop = min(len(positions), streams["replay_batches"])
    target_seconds = config["campaign.training_target_minutes"] * 60
    scenario = {}

    def net_seconds(wall_minute):
        return 60 * (wall_minute - config["campaign.startup_minutes"]
                     - TIER_B_MINUTES * sum(t <= wall_minute for t in config["campaign.tier_b_times_minutes"])
                     - TIER_C_MINUTES * sum(t <= wall_minute for t in config["campaign.tier_c_times_minutes"]))

    for rate in (3000, 6000, 10000):
        branches = {}
        for label, minute in (("primary", None), ("fallback_255", 255), ("fallback_375", 375)):
            used = prose_batches = 0
            transition = result["ml_transition"]
            transition_seconds = None
            for attempt, primary in enumerate(positions[:stop], 1):
                start = used / rate
                if transition and attempt == transition["attempt"]:
                    transition_seconds = start
                prose = (minute is not None and net_seconds(minute) <= start
                         < net_seconds(config["campaign.consolidation_minute"])
                         and prose_batches < streams["prose_batches_if_active"])
                used += primary + (prose_positions if prose else 0)
                prose_batches += int(prose)
            branches[label] = {
                "permitted_attempts": stop,
                "input_positions": used,
                "optimization_minutes": used / rate / 60,
                "missing_input_positions_for_target": max(0, target_seconds * rate - used),
                "supports_576_minutes": used >= target_seconds * rate,
                "eos_targets": stop * rows_per_batch,
                "replay_targets_per_domain": stop * replay_positions,
                "fallback_prose_targets": prose_batches * prose_positions,
                "ml_transition_attempt_start_net_minutes": transition_seconds / 60 if transition_seconds is not None else None,
            }
        scenario[str(rate)] = branches
    return scenario


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=ROOT / "prepared_data/release")
    parser.add_argument("--out", type=Path, default=ROOT / "manifests/training_capacity.json")
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    config = load_config(ROOT / "configs/fcl03_config.json")
    pack = Pack(args.release, "sft_train")
    replay = {domain: ROOT / "prepared_data/replay" / f"{domain}.train.bin"
              for domain in config["data.replay_domains"]}
    prose = ROOT / "prepared_data/prose/prose_train.bin"
    streams = stream_limits(config, {key: path.stat().st_size // 2 for key, path in replay.items()},
                            prose.stat().st_size // 2)
    receipt = {"seed": args.seed, "policy": ML_REDISTRIBUTION_POLICY,
               "train_manifest_sha256": file_sha256(args.release / "sft_train.manifest.json"),
               "config_sha256": file_sha256(ROOT / "configs/fcl03_config.json"),
               "sampler_config_sha256": sampler_config_sha256(config),
               "scenario_training_target_minutes": config["campaign.training_target_minutes"],
               "streams": streams, "contexts": {}}
    for context in config["context.training_context_candidates"]:
        result = trace_capacity(pack, config, args.seed + 311, context)
        result["scenarios_input_tokens_per_second"] = duration_scenarios(config, result, streams)
        assert result["effective_epochs"] <= config["data.global_sft_reuse_cap_epochs"]
        assert result["source_example_max"] <= config["data.per_example_reuse_cap"]
        assert all(value <= config["data.per_source_reuse_caps"].get(source, 0)
                   for source, value in result["source_epochs"].items())
        assert result["capability_epochs"]["ml_explanation"] <= config["data.ml_capability_reuse_cap_epochs"]
        assert all(value >= 0 for value in result["remaining_allowances"]["capabilities"].values())
        receipt["contexts"][str(context)] = result
        print(context, result["complete_batches"], result["spent_tokens"],
              result["terminal_missing_capabilities"], flush=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
