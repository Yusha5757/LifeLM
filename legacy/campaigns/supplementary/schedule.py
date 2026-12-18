"""Rolling admission on the tested persistent-worker and durable-store primitives."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
import statistics
import time

from campaign.scheduler import Scheduler

from .design import SCHEDULING


@dataclass
class Budget:
    deadline: float
    reserve: float
    clock: object = time.monotonic
    samples: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=48)))
    archive_bytes: int = 0

    @property
    def work_deadline(self):
        # A conservative double pass over generated archive bytes, plus 5 minutes.
        return self.deadline - max(self.reserve, 300 + self.archive_bytes / 10_000_000)

    def remaining(self):
        return max(0., self.work_deadline - self.clock())

    def estimate(self, job):
        samples = self.samples[job["kind"]]
        if samples:
            ordered = sorted(samples)
            rate = ordered[math.ceil(.75 * len(ordered))-1]
        else:
            rate = SCHEDULING[job["kind"]]
        return min(job["timeout"], max(2., 3 + job["cost"] * rate * 1.35))

    def observe(self, job, meta):
        compute = meta.get("wall_seconds")
        if compute is not None:
            compute -= min(compute*.8, meta.get("model_load_seconds",0))
            self.samples[job["kind"]].append(max(.0001,compute/max(1,job["cost"])))

    def rates(self):
        return {k:{"samples":len(v),"median_seconds_per_cost_unit":statistics.median(v)} for k,v in self.samples.items() if v}


class Feed:
    def __init__(self, store):
        self.store = store
        self.known = {}
        self.todo = deque()
        self.wave = 0
        self.waiting = False

    def add(self, jobs):
        bins = defaultdict(deque)
        for job in jobs:
            if job["id"] in self.known:
                raise ValueError(f"Duplicate supplementary job plan: {job['id']}")
            self.known[job["id"]] = (job["category"],job["tier"])
            if job["id"] not in self.store.index:
                bins[job["category"]].append(job)
        while bins:
            for cat in tuple(bins):
                self.todo.append(bins[cat].popleft())
                if not bins[cat]:
                    del bins[cat]

    def admit(self, budget, count, required, worker_seconds=float("inf")):
        ready = []
        if count <= 0 or worker_seconds <= 0:
            return ready
        remaining = budget.remaining()
        for _ in range(len(self.todo)):
            if len(ready) == count:
                break
            job = self.todo.popleft()
            if (job["tier"] < 4) != required:
                self.todo.append(job)
                continue
            estimate = budget.estimate(job)
            if estimate > remaining or estimate > worker_seconds:
                self.todo.append(job)
                continue
            ready.append(job)
            worker_seconds -= estimate
        return ready

    def coverage(self):
        result = defaultdict(Counter)
        for jid,(category,tier) in self.known.items():
            result[category]["planned"] += 1
            result[category]["required"] += int(tier < 4)
            result[category][self.store.index.get(jid, {}).get("status","incomplete")] += 1
        return {k: dict(v) for k,v in result.items()}


class RollingScheduler(Scheduler):
    def __init__(self, *args, budget, started, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget = budget
        self.started = started
        self.next_message = 0

    def commit(self, job, records, meta, status="completed"):
        super().commit(job,records,meta,status)
        if status == "completed" and not self.stopped:
            self.budget.observe(job,meta)

    def include(self, pending, jobs):
        for job in jobs:
            pending.append(job)
            self.store.events("scheduled",job_id=job["id"],category=job["category"],kind=job["kind"])

    def run_rolling(self, feed, advance):
        pending = deque()
        stop = None
        while not self.stopped:
            self.budget.archive_bytes = self.store.bytes
            now = time.monotonic()
            deadline = self.budget.work_deadline
            if now >= deadline:
                stop = "work deadline reached; reserved archive time"
                break
            for slot in self.slots:
                self.check_worker(slot,pending,deadline)
            if self.stopped:
                break
            if self.monitor:
                self.monitor.observe(self.slots)
            if all(s.disabled or s.gate_status == "disabled" for s in self.slots):
                stop = "no usable GPU workers"
                break
            busy = [s.task for s in self.slots if s.task]
            required = any(j["tier"] < 4 for j in pending) or any(j["tier"] < 4 for j in busy)
            required |= any(j["tier"] < 4 for j in feed.todo)
            # Advance adaptive prerequisites even while unrelated required work is running.
            made, remaining_adaptation = advance(feed, required)
            if made:
                required |= any(j["tier"] < 4 for j in feed.todo)
            if not required and not pending and not busy and not feed.todo and not remaining_adaptation:
                stop = "all planned scientific targets exhausted before deadline"
                break
            room = max(0, len(self.slots)*8 - len(pending))
            slots = sum(not s.disabled and s.gate_status != "disabled" for s in self.slots)
            inflight = sum(min(self.budget.estimate(s.task),max(0,s.deadline-now)) for s in self.slots if s.task)
            queued = sum(self.budget.estimate(j) for j in pending)
            headroom = max(0,slots*self.budget.remaining()-inflight-queued)
            ready = feed.admit(self.budget,room,required,headroom)
            self.include(pending,ready)
            if not busy and not pending and feed.todo and not ready and not made:
                stop = "no remaining job fits the measured budget"
                break
            if not busy and not pending and not feed.todo and remaining_adaptation and not made:
                stop = "adaptive prerequisite failed or incomplete"
                break
            for slot in self.slots:
                self.dispatch(slot,pending,deadline)
            if now >= self.next_message:
                available_workers = max(1,sum(not s.disabled and s.gate_status != "disabled" for s in self.slots))
                known_seconds = sum(self.budget.estimate(j) for j in feed.todo)
                msg = {"elapsed_seconds":round(now-self.started),"work_seconds_left":round(self.budget.remaining()),
                       "jobs_committed":len(self.store.index),"planned_pending":len(feed.todo)+len(pending),
                       "inflight":[s.task["category"] for s in self.slots if s.task],"optional_wave":feed.wave,
                       "known_worker_seconds":round(known_seconds),
                       "ideal_parallel_seconds":round(known_seconds/available_workers),
                       "measured_rates":self.budget.rates()}
                print(msg,flush=True)
                self.store.events("progress",**msg)
                self.store.snapshot()
                self.next_message = now+45
            time.sleep(.035)
        if pending or any(s.task for s in self.slots):
            for job in pending:
                self.store.events("deferred",job_id=job["id"],category=job["category"],reason=stop or self.stop_reason)
            for slot in self.slots:
                if slot.task:
                    self.store.events("interrupted",job_id=slot.task["id"],device=slot.device,reason=stop or self.stop_reason)
        return self.stop_reason or stop or "scheduler stopped"
