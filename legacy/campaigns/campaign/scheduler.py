"""Bounded multi-process work dispatch, recovery and a single durable writer."""
from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import time

from .store import DiskLimit, job_id


def identity(job):
    return job | {"id": job_id(job)}


@dataclass
class Slot:
    device: str
    role: str
    threads: int
    process: object = None
    pipe: object = None
    ready: bool = False
    task: dict | None = None
    deadline: float = 0
    restarts: int = 0
    model: tuple | None = None
    disabled: bool = False
    gate_status: str | None = None
    last_heartbeat: float = 0


class Scheduler:
    def __init__(self, store, root, workers, *, worker_target=None, max_retries=1, monitor=None):
        if worker_target is None:
            from .worker import process_main
            worker_target = process_main
        self.store, self.root = store, root
        self.slots = [Slot(*worker) for worker in workers]
        self.worker_target = worker_target
        self.max_retries = max_retries
        self.monitor = monitor
        self.mp = mp.get_context("spawn")
        self.stopped = False
        self.last_snapshot = 0
        self.attempts = {}
        self.retry_execution = {}
        self.active_seconds = {}
        self.recovery_count = 0
        self.stop_reason = None

    def start(self, slot):
        parent, child = self.mp.Pipe()
        proc = self.mp.Process(target=self.worker_target,
                               args=(child, self.root, slot.device, slot.threads), daemon=True)
        proc.start()
        child.close()
        slot.process, slot.pipe, slot.ready = proc, parent, False
        slot.last_heartbeat = time.monotonic()
        slot.deadline, slot.model, slot.gate_status = slot.last_heartbeat + 120, None, None
        self.store.events("worker_started", device=slot.device, role=slot.role, pid=proc.pid)

    def __enter__(self):
        for slot in self.slots:
            self.start(slot)
        return self

    def stop_worker(self, slot, graceful=False):
        if slot.process is None:
            return
        if slot.process.is_alive() and graceful:
            try:
                slot.pipe.send(None)
            except (OSError, BrokenPipeError):
                pass
            slot.process.join(timeout=1)
        if slot.process.is_alive():
            slot.process.terminate()
            slot.process.join(timeout=2)
            if slot.process.is_alive():
                slot.process.kill()
                slot.process.join(timeout=2)
        slot.pipe.close()
        slot.process.close()
        slot.process = slot.pipe = None
        slot.ready = False

    def __exit__(self, *_):
        for slot in self.slots:
            self.stop_worker(slot, graceful=slot.task is None)
        self.store.snapshot()

    def check_worker(self, slot, pending, deadline):
        if slot.process is None:
            return
        now = time.monotonic()
        try:
            while slot.pipe.poll(0):
                message = slot.pipe.recv()
                slot.last_heartbeat = time.monotonic()
                event = message["event"]
                if event == "ready":
                    slot.ready = True
                elif event == "began":
                    self.store.events("worker_began", device=slot.device, job_id=message["job_id"])
                elif event in {"result", "error"} and slot.task and message["job_id"] == slot.task["id"]:
                    job = slot.task
                    slot.task = None
                    if event == "result":
                        if job["kind"] == "gate" and job.get("precision", "fp32") == "fp32":
                            slot.gate_status = message["records"][0]["mode"]
                        slot.model = (job.get("model", "final"), job.get("precision", "fp32"))
                        self.active_seconds[slot.device] = self.active_seconds.get(slot.device, 0) + message["meta"]["wall_seconds"]
                        meta = message["meta"] | {"actual_execution": self.retry_execution.get(job["id"], {})}
                        self.commit(job, message["records"], meta)
                    else:
                        self.record_error(job, slot, message, pending)
        except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
            pass
        timed_out = (slot.task is not None or not slot.ready) and now >= slot.deadline
        silent = slot.task is not None and slot.ready and now - slot.last_heartbeat > 65
        if not slot.process.is_alive() or timed_out or silent:
            reason = ("per-job watchdog deadline" if timed_out else "worker heartbeat timeout" if silent
                      else f"worker exited ({slot.process.exitcode})")
            if slot.task:
                self.record_error(slot.task, slot, {"reason": reason, "timeout": timed_out}, pending)
                slot.task = None
            self.stop_worker(slot)
            slot.restarts += 1
            self.recovery_count += 1
            self.store.events("worker_recovery", device=slot.device, reason=reason, restart=slot.restarts)
            if slot.restarts <= 4 and time.monotonic() + 2 < deadline:
                self.start(slot)
            else:
                slot.disabled = True

    def commit(self, job, records, meta, status="completed"):
        try:
            self.store.commit(job, records, meta, status)
        except DiskLimit as error:
            self.stopped = True
            self.stop_reason = str(error)
            self.store.events("disk_stop", job_id=job["id"], reason=str(error))

    def record_error(self, job, slot, message, pending):
        self.store.events("attempt_failure", job_id=job["id"], device=slot.device,
                          attempt=self.attempts.get(job["id"], 1), detail=message)
        retry = not message.get("unsupported") and self.attempts[job["id"]] <= self.max_retries
        if retry:
            if message.get("oom") and job.get("adjust_batch", False):
                previous = self.retry_execution.get(job["id"], {}).get("batch", job.get("batch", 4))
                self.retry_execution[job["id"]] = {"batch": max(1, previous // 2)}
            pending.appendleft(job)
        else:
            status = "skipped" if message.get("unsupported") else "censored" if message.get("timeout") else "failed"
            self.commit(job, [], {"reason": message["reason"], "device": slot.device,
                                   "attempts": self.attempts[job["id"]]}, status)

    def eligible(self, job, slot):
        return job.get("device") in (None, slot.device) and (
            job.get("role", "model") in ("any", slot.role) or slot.role == "all"
        )

    def dispatch(self, slot, pending, deadline):
        if not slot.ready or slot.task is not None or slot.disabled:
            return
        choices = [i for i, job in enumerate(pending) if self.eligible(job, slot)
                   and (slot.gate_status != "disabled" or job["kind"] == "gate")]
        if not choices:
            return
        def priority(index):
            job = pending[index]
            return (job.get("tier", 2), (job.get("model", "final"), job.get("precision", "fp32")) != slot.model,
                    -job.get("cost", 1), index)
        job = pending[chosen := min(choices, key=priority)]
        del pending[chosen]
        slot.task = job
        started = time.monotonic()
        slot.deadline = min(deadline, started + job.get("timeout", 120))
        self.attempts[job["id"]] = self.attempts.get(job["id"], 0) + 1
        changes = self.retry_execution.get(job["id"], {})
        try:
            slot.pipe.send((job | changes, slot.deadline))
        except (EOFError, OSError):
            self.record_error(job, slot, {"reason": "Unable to send job to worker"}, pending)
            slot.task = None
            self.stop_worker(slot)
            slot.restarts += 1
            self.recovery_count += 1
            if slot.restarts <= 4:
                self.start(slot)
            else:
                slot.disabled = True
            return
        self.store.events("assigned", job_id=job["id"], category=job["category"], device=slot.device,
                          deadline_seconds=slot.deadline - started, attempt=self.attempts[job["id"]],
                          execution_overrides=changes)

    def run(self, jobs, deadline, *, force_gate=False):
        pending = deque()
        known = set()
        for spec in jobs:
            job = spec if "id" in spec else identity(spec)
            if job["id"] in known:
                raise ValueError(f"Duplicate job in phase: {job['id']}")
            known.add(job["id"])
            if job["id"] not in self.store.index or (force_gate and job["kind"] == "gate"):
                pending.append(job)
        if not pending:
            return
        for job in pending:
            self.store.events("scheduled", job_id=job["id"], category=job["category"], kind=job["kind"])
        while not self.stopped and time.monotonic() < deadline:
            if self.monitor is not None:
                self.monitor.observe(self.slots)
            for slot in self.slots:
                self.check_worker(slot, pending, deadline)
                if not self.stopped:
                    self.dispatch(slot, pending, deadline)
            if time.monotonic() - self.last_snapshot >= 60:
                self.store.snapshot()
                self.last_snapshot = time.monotonic()
            busy = [slot for slot in self.slots if slot.task]
            if not pending and not busy:
                return
            if pending and not busy and all(s.ready or s.disabled for s in self.slots):
                if all(not self.eligible(j, s) or s.disabled or s.gate_status == "disabled"
                       for j in pending for s in self.slots):
                    break
            time.sleep(.035)
        for slot in self.slots:
            if slot.task is not None:
                self.store.events("interrupted", job_id=slot.task["id"], device=slot.device,
                                  reason=self.stop_reason or "phase deadline")
                slot.task = None
                self.stop_worker(slot)
                if not self.stopped:
                    self.start(slot)
        for job in pending:
            self.store.events("deferred", job_id=job["id"], category=job["category"],
                              reason=self.stop_reason or "phase deadline or no eligible worker")
        self.store.snapshot()
