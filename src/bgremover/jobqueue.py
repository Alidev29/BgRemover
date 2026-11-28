"""File-based job queue with a single worker, so only one model copy is ever in memory.

Explorer starts one process per selected file. Each process enqueues its job, then waits
for the worker lock; whoever holds it drains the whole queue. A waiting process exits as
soon as its own jobs have been claimed by the worker, so idle processes don't pile up in RAM.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock, Timeout

STALE_REASON = "انقطعت المعالجة"
RETRY_ATTEMPTS = 10
RETRY_DELAY = 0.2  # seconds; antivirus/indexer can briefly hold a fresh file on Windows


@dataclass
class Job:
    path: str
    mode: str


@dataclass
class WorkerReport:
    ran: bool = False
    done: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def _dirs(home: Path) -> tuple[Path, Path]:
    jobs, processing = Path(home) / "jobs", Path(home) / "processing"
    jobs.mkdir(parents=True, exist_ok=True)
    processing.mkdir(parents=True, exist_ok=True)
    return jobs, processing


def _replace(src: Path, dst: Path) -> None:
    for attempt in range(RETRY_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == RETRY_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_DELAY)


def enqueue(home: Path, jobs: list[Job]) -> list[str]:
    """Write one job file per job; returns the job file names."""
    jobs_dir, _ = _dirs(home)
    stamp = time.time_ns()
    names = []
    for i, job in enumerate(jobs):
        name = f"{stamp:020d}-{os.getpid()}-{i:04d}.json"
        tmp = jobs_dir / (name + ".tmp")
        tmp.write_text(json.dumps({"path": job.path, "mode": job.mode}, ensure_ascii=False), encoding="utf-8")
        _replace(tmp, jobs_dir / name)
        names.append(name)
    return names


def _read(path: Path) -> Job:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Job(path=data["path"], mode=data["mode"])


def run_worker(
    home: Path,
    handle: Callable[[Job], None],
    on_start: Callable[[], None] = lambda: None,
    on_finish: Callable[[], None] = lambda: None,
    owned: list[str] | None = None,
    poll: float = 0.5,
) -> WorkerReport:
    """Drain the queue if this process gets the worker lock.

    owned: this process's job file names. While waiting for the lock, return early (ran=False)
    once none of them are still queued, i.e. the active worker has claimed them all.
    on_finish runs while the lock is still held (e.g. to free the model before another worker starts).
    """
    jobs_dir, processing = _dirs(home)
    report = WorkerReport()
    lock = FileLock(str(Path(home) / "worker.lock"))
    while True:
        try:
            lock.acquire(timeout=poll)
            break
        except Timeout:
            if owned is not None and not any((jobs_dir / n).exists() for n in owned):
                return report

    started = False
    try:
        for stale in sorted(processing.glob("*.json")):
            try:
                report.failed.append((_read(stale).path, STALE_REASON))
            except (OSError, ValueError, KeyError):
                pass
            stale.unlink(missing_ok=True)
            report.ran = True
        while True:
            pending = sorted(jobs_dir.glob("*.json"))
            if not pending:
                break
            current = processing / pending[0].name
            try:
                _replace(pending[0], current)
            except FileNotFoundError:
                continue
            try:
                job = _read(current)
            except (OSError, ValueError, KeyError):
                current.unlink(missing_ok=True)
                continue
            if not started:
                started = report.ran = True
                on_start()
            try:
                handle(job)
                report.done.append(job.path)
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
                report.failed.append((job.path, str(exc) or type(exc).__name__))
            finally:
                current.unlink(missing_ok=True)
        on_finish()
    finally:
        lock.release()
    return report
