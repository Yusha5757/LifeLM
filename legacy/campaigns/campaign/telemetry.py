"""System telemetry sourced from nvidia-smi and OS counters."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time

from .store import json_bytes

GPU_FIELDS = ("index", "uuid", "name", "driver_version", "pstate", "utilization.gpu",
              "utilization.memory", "memory.used", "memory.total", "power.draw", "power.limit",
              "temperature.gpu", "clocks.gr", "clocks.mem", "clocks.sm")


def gpu_samples():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    try:
        result = subprocess.run([executable, "--query-gpu=" + ",".join(GPU_FIELDS),
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        if result.returncode:
            return []
        rows = []
        for values in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(values) != len(GPU_FIELDS):
                continue
            def value(raw):
                if raw in {"[N/A]", "[Not Supported]", "N/A", ""}:
                    return None
                try:
                    return float(raw)
                except ValueError:
                    return raw
            rows.append(dict(zip(GPU_FIELDS, map(value, values))))
        return rows
    except (OSError, subprocess.TimeoutExpired):
        return []


def inventory(out):
    import torch

    cuda = []
    for i in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(i)
        cuda.append({"index": i, "name": properties.name, "capability": [properties.major, properties.minor],
                     "bytes": properties.total_memory, "memory_free_total": list(torch.cuda.mem_get_info(i))})
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return {"python": platform.python_version(), "platform": platform.platform(), "pytorch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "devices": cuda, "nvidia_smi": gpu_samples(),
            "cpu_count": os.cpu_count(), "cpu_affinity": affinity, "cwd": os.getcwd(),
            "disk": shutil.disk_usage(out)._asdict(), "ram": ram()}


def ram():
    try:
        import psutil
        return psutil.virtual_memory()._asdict()
    except ImportError:
        return {}


class Monitor:
    def __init__(self, path, start, period=3):
        self.path = Path(path)
        self.start = start
        self.period = period
        self.workers = {}
        self.phase = "bootstrap"
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=6)

    def observe(self, slots):
        self.workers = {slot.device: {"job_id": slot.task["id"] if slot.task else None, "pid":
                                     slot.process.pid if slot.process else None, "state": "busy" if slot.task else
                                     "ready" if slot.ready else "starting", "role": slot.role,
                                     "heartbeat_age_seconds": time.monotonic() - slot.last_heartbeat} for slot in slots}

    def loop(self):
        with self.path.open("ab", buffering=0) as file:
            while True:
                stamp = time.monotonic()
                workers = self.workers
                cpu = {}
                try:
                    import psutil
                    cpu = {"system_percent": psutil.cpu_percent(), "ram": psutil.virtual_memory()._asdict(),
                           "parent": psutil.Process().memory_info()._asdict(), "workers": {}}
                    for name, worker in workers.items():
                        if worker["pid"]:
                            try:
                                process = psutil.Process(worker["pid"])
                                cpu["workers"][name] = {"rss": process.memory_info().rss, "cpu_times": process.cpu_times()._asdict(),
                                                         "io": process.io_counters()._asdict()}
                            except (psutil.Error, OSError):
                                pass
                except ImportError:
                    pass
                payload = {"unix": time.time(), "seconds": stamp - self.start, "phase": self.phase,
                           "gpu": gpu_samples(), "workers": workers, "cpu": cpu,
                           "disk": shutil.disk_usage(self.path.parent)._asdict()}
                if payload["disk"]["free"] > 8_000_000:
                    file.write(json_bytes(payload))
                if self.done.wait(max(.05, self.period - (time.monotonic() - stamp))):
                    break


def integrate(path, max_gap=12):
    previous = {}
    total = defaultdict(lambda: {"energy_joules": 0., "coverage_seconds": 0., "missing_intervals": 0,
                                 "observations": 0, "valid_power_samples": 0, "utilization_sum": 0.,
                                 "utilization_samples": 0})
    phase_energy = defaultdict(float)
    if Path(path).is_file():
        for line in Path(path).open():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            for gpu in entry["gpu"]:
                uid = str(gpu["uuid"])
                observed = float(entry["unix"])
                power = gpu["power.draw"]
                t = total[uid]
                t["observations"] += 1
                if isinstance(power, (int, float)):
                    t["valid_power_samples"] += 1
                if isinstance(gpu["utilization.gpu"], (int, float)):
                    t["utilization_sum"] += gpu["utilization.gpu"]
                    t["utilization_samples"] += 1
                if uid in previous:
                    last, last_power, phase = previous[uid]
                    dt = observed - last
                    if 0 < dt <= max_gap and isinstance(power, (float, int)) and isinstance(last_power, (float, int)):
                        joules = (power + last_power) * dt / 2
                        t["energy_joules"] += joules
                        t["coverage_seconds"] += dt
                        phase_energy[phase if phase == entry["phase"] else "phase_boundary"] += joules
                    else:
                        t["missing_intervals"] += 1
                previous[uid] = (observed, power, entry["phase"])
    for row in total.values():
        row["energy_kwh"] = row["energy_joules"] / 3_600_000 if row["coverage_seconds"] else None
        row["sampled_mean_gpu_utilization"] = row["utilization_sum"] / row["utilization_samples"] if row["utilization_samples"] else None
    return {"method": "Trapezoidal integration of board power. Invalid samples and gaps excluded.",
            "devices": dict(total), "phase_joules": dict(phase_energy), "maximum_interpolation_gap_seconds": max_gap,
            "cpu_energy": "unknown", "whole_system_energy": "unknown"}
