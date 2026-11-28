"""File-based job queue with a single worker, so only one model copy is ever in memory.

Explorer starts one process per selected file. Each process enqueues its job, then waits
for the worker lock; whoever holds it drains the whole queue. Later processes usually find
the queue empty and exit without loading a model.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock

STALE_REASON = "انقطعت المعالجة"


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


def enqueue(home: Path, jobs: list[Job]) -> None:
    jobs_dir, _ = _dirs(home)
    stamp = time.time_ns()
    for i, job in enumerate(jobs):
        name = f"{stamp:020d}-{os.getpid()}-{i:04d}.json"
        tmp = jobs_dir / (name + ".tmp")
        tmp.write_text(json.dumps({"path": job.path, "mode": job.mode}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, jobs_dir / name)


def _read(path: Path) -> Job:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Job(path=data["path"], mode=data["mode"])


def run_worker(
    home: Path,
    handle: Callable[[Job], None],
    on_start: Callable[[], None] = lambda: None,
) -> WorkerReport:
    jobs_dir, processing = _dirs(home)
    report = WorkerReport()
    started = False

    def start():
        nonlocal started
        if not started:
            started = True
            report.ran = True
            on_start()

    with FileLock(str(Path(home) / "worker.lock")):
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
            os.replace(pending[0], current)
            try:
                job = _read(current)
            except (OSError, ValueError, KeyError):
                current.unlink(missing_ok=True)
                continue
            start()
            try:
                handle(job)
                report.done.append(job.path)
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
                report.failed.append((job.path, str(exc) or type(exc).__name__))
            finally:
                current.unlink(missing_ok=True)
    return report
