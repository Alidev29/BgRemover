import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from bgremover.jobqueue import Job, WorkerReport, enqueue, run_worker
from bgremover.notify import summary


def test_worker_processes_in_order(tmp_path):
    enqueue(tmp_path, [Job("a.jpg", "fast"), Job("b.jpg", "max"), Job("c.jpg", "logo")])
    seen = []
    report = run_worker(tmp_path, lambda job: seen.append((job.path, job.mode)))
    assert seen == [("a.jpg", "fast"), ("b.jpg", "max"), ("c.jpg", "logo")]
    assert report.ran and report.done == ["a.jpg", "b.jpg", "c.jpg"] and report.failed == []
    assert not list((tmp_path / "jobs").iterdir()) and not list((tmp_path / "processing").iterdir())


def test_failure_does_not_stop_queue(tmp_path):
    enqueue(tmp_path, [Job("a.jpg", "fast"), Job("b.jpg", "fast"), Job("c.jpg", "fast")])

    def handle(job):
        if job.path == "b.jpg":
            raise ValueError("bad image")

    report = run_worker(tmp_path, handle)
    assert report.done == ["a.jpg", "c.jpg"]
    assert report.failed == [("b.jpg", "bad image")]


def test_stale_processing_reported(tmp_path):
    (tmp_path / "processing").mkdir(parents=True)
    (tmp_path / "processing" / "1-1-0.json").write_text(json.dumps({"path": "x.jpg", "mode": "max"}))
    report = run_worker(tmp_path, lambda job: None)
    assert report.ran and report.failed == [("x.jpg", "انقطعت المعالجة")]
    assert not list((tmp_path / "processing").iterdir())


def test_empty_queue_does_not_run(tmp_path):
    started = []
    report = run_worker(tmp_path, lambda job: None, on_start=lambda: started.append(1))
    assert not report.ran and started == []


def test_on_start_called_once(tmp_path):
    enqueue(tmp_path, [Job("a.jpg", "fast"), Job("b.jpg", "fast")])
    started = []
    run_worker(tmp_path, lambda job: None, on_start=lambda: started.append(1))
    assert started == [1]


def _child(home: str, i: int) -> None:
    home = Path(home)

    def handle(job):
        enter = time.monotonic_ns()
        time.sleep(0.05)
        name = Path(job.path).stem
        (home / "out").mkdir(exist_ok=True)
        (home / "out" / name).write_text("done")
        (home / "intervals").mkdir(exist_ok=True)
        (home / "intervals" / f"{name}.json").write_text(
            json.dumps({"pid": os.getpid(), "enter": enter, "exit": time.monotonic_ns()})
        )

    enqueue(home, [Job(f"/photos/{i}.jpg", "accurate")])
    run_worker(home, handle)


def test_many_processes_one_worker_at_a_time(tmp_path):
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_child, args=(str(tmp_path), i)) for i in range(12)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert sorted(int(p.name) for p in (tmp_path / "out").iterdir()) == list(range(12))
    spans = sorted(
        (d["enter"], d["exit"]) for d in (json.loads(f.read_text()) for f in (tmp_path / "intervals").iterdir())
    )
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert start >= end  # never two handles at once => one model in memory


def test_summary_text():
    title, msg = summary(WorkerReport(True, ["a.jpg"] * 2, [("x/b.jpg", "e")]))
    assert title == "إزالة الخلفية"
    assert msg == "تمت إزالة الخلفية من 2 صورة\nتعذّرت معالجة 1: b.jpg"


def test_summary_truncates_names():
    failed = [(f"d/{n}.jpg", "e") for n in "abcd"]
    assert summary(WorkerReport(True, [], failed))[1] == "تعذّرت معالجة 4: a.jpg، b.jpg، c.jpg…"


def test_enqueue_returns_job_file_names(tmp_path):
    names = enqueue(tmp_path, [Job("a.jpg", "fast"), Job("b.jpg", "fast")])
    assert sorted(p.name for p in (tmp_path / "jobs").iterdir()) == sorted(names)


def _hold_lock(home):
    from filelock import FileLock

    lock = FileLock(str(Path(home) / "worker.lock"))
    lock.acquire()
    return lock


def test_waiting_process_exits_once_its_jobs_are_claimed(tmp_path):
    import threading

    jobs_dir = tmp_path / "jobs"
    names = enqueue(tmp_path, [Job("a.jpg", "fast")])
    holder = threading.Thread(target=lambda: None)
    lock_box = {}

    def hold():
        lock_box["lock"] = _hold_lock(tmp_path)

    holder = threading.Thread(target=hold)
    holder.start()
    holder.join()
    handled, result = [], {}
    t = threading.Thread(
        target=lambda: result.setdefault("r", run_worker(tmp_path, handled.append, owned=names, poll=0.1))
    )
    t.start()
    time.sleep(0.5)
    assert t.is_alive()  # its job is still queued, so it keeps waiting
    (tmp_path / "processing").mkdir(exist_ok=True)
    os.replace(jobs_dir / names[0], tmp_path / "processing" / names[0])  # the worker claims it
    t.join(3)
    assert not t.is_alive() and not result["r"].ran and handled == []
    lock_box["lock"].release()


def test_on_finish_runs_while_lock_held(tmp_path):
    import threading

    from filelock import FileLock, Timeout

    enqueue(tmp_path, [Job("a.jpg", "fast")])
    seen = {}

    def on_finish():
        def probe():
            try:
                FileLock(str(tmp_path / "worker.lock")).acquire(timeout=0.1)
                seen["locked"] = False
            except Timeout:
                seen["locked"] = True

        th = threading.Thread(target=probe)
        th.start()
        th.join()

    run_worker(tmp_path, lambda job: None, on_finish=on_finish)
    assert seen == {"locked": True}


def test_rename_retries_on_transient_permission_error(tmp_path, monkeypatch):
    from bgremover import jobqueue

    real = os.replace
    fails = {"n": 2}

    def flaky(src, dst):
        if fails["n"]:
            fails["n"] -= 1
            raise PermissionError("file in use by antivirus")
        return real(src, dst)

    enqueue(tmp_path, [Job("a.jpg", "fast")])
    monkeypatch.setattr(jobqueue.os, "replace", flaky)
    monkeypatch.setattr(jobqueue, "RETRY_DELAY", 0.01)
    report = run_worker(tmp_path, lambda job: None)
    assert report.done == ["a.jpg"]
