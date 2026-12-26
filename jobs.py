"""Local job retention. Only files created in this session are eligible."""
import logging
import math
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import monotonic

from fastapi import HTTPException


@dataclass
class Job:
    response: dict
    deadline: float | None = None
    readers: int = 0


class JobStore:
    def __init__(self, root, ttl, clock=monotonic):
        if not 1 <= ttl <= 86400:
            raise ValueError("RESULT_TTL_SECONDS must be between 1 and 86400")
        self.root = root
        self.ttl = ttl
        self.clock = clock
        self.jobs = {}
        self.expired = deque(maxlen=128)  # IDs only, for helpful HTTP 410 responses
        self.lock = Lock()

    def add(self, key):
        with self.lock:
            self.jobs[key] = Job(dict(status="queued", progress=0))

    def update(self, key, **fields):
        with self.lock:
            job = self.jobs[key]
            job.response.update(fields)
            if fields.get("status") in ("completed", "failed"):
                job.deadline = self.clock() + self.ttl

    def _lookup(self, key):
        # Caller holds the lock. Expiration applies even between cleanup passes.
        job = self.jobs.get(key)
        if key in self.expired or (job and job.deadline is not None and self.clock() >= job.deadline):
            raise HTTPException(410, "Result expired. Upload the clip again.")
        if job is None:
            raise HTTPException(404, "Unknown job ID.")
        return job

    def status(self, key):
        with self.lock:
            job = self._lookup(key)
            result = job.response.copy()
            if job.deadline is not None:
                result["expires_in_seconds"] = max(0, math.ceil(job.deadline - self.clock()))
            return result

    @contextmanager
    def download(self, key):
        with self.lock:
            job = self._lookup(key)
            if job.response["status"] != "completed":
                raise HTTPException(409, "Video is not ready.")
            path = self.root / (key + ".mp4")
            if not path.is_file():
                raise HTTPException(410, "Result unavailable. Upload the clip again.")
            job.readers += 1
        try:
            yield path
        finally:
            with self.lock:
                job.readers -= 1

    def sweep(self):
        with self.lock:
            now = self.clock()
            for key, job in list(self.jobs.items()):
                if job.deadline is None or now < job.deadline or job.readers:
                    continue
                # Keep the entry for a retry if the OS still has a file open.
                try:
                    for suffix in (".upload", ".mp4"):
                        (self.root / (key + suffix)).unlink(missing_ok=True)
                except OSError:
                    logging.warning("Result cleanup deferred", exc_info=True)
                    continue
                del self.jobs[key]
                self.expired.append(key)

    @contextmanager
    def maintenance(self):
        stop = Event()

        def clean():
            while not stop.wait(min(30, self.ttl)):
                self.sweep()

        worker = Thread(target=clean, name="result-cleanup", daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()
