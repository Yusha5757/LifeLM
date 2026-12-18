"""Rank-zero console heartbeats that never touch training state or collectives."""

from contextlib import contextmanager
from threading import Condition, Thread
from time import monotonic


class CampaignConsole:
    def __init__(self, emit, interval_seconds=30):
        self.emit = emit
        self.interval = interval_seconds
        self.condition = Condition()
        self.running = False
        self.operation = "training coordination"
        self.progress = "no optimizer attempts completed"
        self.last_line = monotonic()
        self.phase_since = self.last_line

    @contextmanager
    def active(self):
        with self.condition:
            self.running = True
            self.last_line = monotonic()
        worker = Thread(target=self._heartbeat, name="fcl03-console", daemon=True)
        worker.start()
        try:
            yield
        finally:
            with self.condition:
                self.running = False
                self.condition.notify()
            worker.join()

    @contextmanager
    def phase(self, operation):
        with self.condition:
            prior = self.operation, self.phase_since
            self.operation, self.phase_since = operation, monotonic()
        try:
            yield
        finally:
            with self.condition:
                self.operation, self.phase_since = prior

    def set_progress(self, summary):
        with self.condition:
            self.progress = summary

    def line(self, message):
        with self.condition:
            self.emit(message)
            self.last_line = monotonic()
            self.condition.notify()

    def _heartbeat(self):
        with self.condition:
            while self.running:
                delay = self.interval - (monotonic() - self.last_line)
                if delay > 0:
                    self.condition.wait(delay)
                    continue
                elapsed = monotonic() - self.phase_since
                self.emit(f"Heartbeat | still running: {self.operation} ({elapsed:.0f}s) "
                          f"| last recorded: {self.progress}")
                self.last_line = monotonic()
