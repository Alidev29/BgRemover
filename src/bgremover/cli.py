"""Entry point: BgRemover.exe [--mode accurate|max|logo|fast] [--install|--uninstall] PATH..."""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from bgremover import notify, paths, shellmenu
from bgremover.imageio import SUPPORTED_EXTS, load_image, output_path_for, save_rgba
from bgremover.jobqueue import Job, WorkerReport, enqueue, run_worker
from bgremover.modes import Mode
from bgremover.paths import MODEL_ZIP_NAME, app_home, install_dir, log_path, models_dir, package_root

# pipeline/segment (onnxruntime, OpenCV) are imported lazily: Explorer starts one process per
# selected file, and the ones that only wait for the worker must stay small.

log = logging.getLogger("bgremover")


def _setup_logging() -> None:
    path = str(log_path())
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_bgremover", False):
            if h.baseFilename == path:
                return
            root.removeHandler(h)
            h.close()
    handler = logging.FileHandler(path, encoding="utf-8")
    handler._bgremover = True
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _parse(argv):
    p = _Parser(prog="BgRemover", add_help=False)
    p.add_argument("--mode", default=Mode.ACCURATE.value, choices=[m.value for m in Mode])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--install", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    g.add_argument("--download-models", action="store_true")  # used by the installer/menu
    g.add_argument("--setup", action="store_true")  # BgRemover.cmd double-click: install with a window
    p.add_argument("--console", action="store_true")  # print download progress
    p.add_argument("--pause", action="store_true")  # wait for Enter before closing the window
    p.add_argument("paths", nargs="*")
    return p.parse_args(argv)


def default_factory():
    from bgremover.segment import default_factory as make

    return make()


def _all_models_present(target: Path) -> bool:
    from bgremover.modes import MODEL_FILES

    return all((target / "models" / name).exists() for name in MODEL_FILES.values())


def _install_model_zip(src: Path, target: Path) -> bool:
    """Extract the known model files from BgRemover-model.zip found next to the unzipped folder
    (offline alternative to the download). Returns True when every model is present afterwards.
    """
    from bgremover.modes import MODEL_FILES

    known = set(MODEL_FILES.values())
    big = target / "models" / MODEL_FILES["birefnet-general"]
    if big.exists():
        return _all_models_present(target)
    for folder in (src, src.parent, Path.home() / "Downloads"):
        archive = folder / MODEL_ZIP_NAME
        if not archive.is_file():
            continue
        (target / "models").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                folder_name, _, name = info.filename.partition("/")
                # only our own model names, exactly (no "..", no "D:" or "x:stream" tricks)
                if folder_name != "models" or name not in known:
                    continue
                part = target / "models" / (name + ".part")
                with z.open(info) as data, open(part, "wb") as out:
                    shutil.copyfileobj(data, out)
                part.replace(target / "models" / name)  # never leave a half-written model
        log.info("models extracted from %s", archive)
        break
    return _all_models_present(target)


RENAME_RETRY_DELAY = 0.5  # seconds between tries while the closed old version releases its files


def _rename(a: Path, b: Path) -> None:
    a.rename(b)


def _process_query(folder: Path) -> str:
    """PowerShell that prints the PIDs of processes whose program file is inside folder."""
    quoted = str(folder).replace("'", "''")  # PowerShell escapes ' by doubling it
    return (
        "Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith("
        f"'{quoted}\\', [StringComparison]::OrdinalIgnoreCase) }} | ForEach-Object {{ $_.Id }}"
    )


def _processes_running_from(folder: Path) -> list[int]:
    """PIDs of programs started from inside folder (an older BgRemover still running)."""
    if sys.platform != "win32":
        return []
    script = _process_query(folder)
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return [int(x) for x in result.stdout.split() if x.isdigit() and int(x) != os.getpid()]


def _stop_processes_in(folder: Path) -> int:
    """Close an older BgRemover that is still running (e.g. a background download)."""
    pids = _processes_running_from(folder)
    for pid in pids:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    return len(pids)


def _close_running(folder: Path, say) -> None:
    """Close an older BgRemover still running from folder (Windows lets the folder be renamed
    while it runs, so it would keep running from the old files)."""
    if not folder.exists():
        return
    closed = _stop_processes_in(folder)
    if closed:
        say(f"\nClosed {closed} running older BgRemover process(es).", end=" ", flush=True)
        log.info("closed %d running old process(es) in %s", closed, folder)


def _move_aside(target: Path, old: Path) -> None:
    """Rename the old install out of the way, retrying while closed processes release files."""
    for attempt in range(10):
        try:
            _rename(target, old)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(RENAME_RETRY_DELAY)


def _copy_package(src: Path, target: Path, say=lambda *a, **k: None) -> None:
    """Install a fresh copy over an older one, automatically: removes the old version's files
    (closing it if it is still running) but keeps the downloaded models and any partial download.
    """
    from bgremover.modes import MODEL_FILES

    staging = target.with_name(target.name + ".new")
    old = target.with_name(target.name + ".old")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(src, staging)
    if target.exists():
        (staging / "models").mkdir(exist_ok=True)
        keep = [target / "models" / name for name in MODEL_FILES.values()]  # don't download 1 GB again
        keep += list((target / "models").glob("*.download"))  # an interrupted download resumes
        for kept in keep:
            if kept.exists() and not (staging / "models" / kept.name).exists():
                shutil.move(str(kept), str(staging / "models" / kept.name))
        _close_running(old, say)  # leftovers of an earlier update
        shutil.rmtree(old, ignore_errors=True)
        _close_running(target, say)
        _move_aside(target, old)
    staging.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def _spawn(cmd: list[str]) -> None:
    """Start a detached background process (no window, survives this process exiting)."""
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(cmd, creationflags=flags, close_fds=True)


def _spawn_console(cmd: list[str]) -> None:
    """Start a process in its own console window (the download progress window)."""
    flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
    subprocess.Popen(cmd, creationflags=flags, close_fds=True)


def _run(cmd: list[str]) -> int:
    """Run a process in this same console window and wait for it."""
    return subprocess.run(cmd).returncode


def _self_install(console: bool = False) -> int:
    """Double-clicked BgRemover: copy the package to the install folder and add the menu.

    console=True (BgRemover.cmd in the portable package): every step is printed in the window.
    """
    say = print if console else (lambda *a, **k: None)
    src, target = package_root(), install_dir()

    def into_target(launcher_paths):  # same command, pointing into the install folder
        return [target / p.relative_to(src) for p in launcher_paths]

    installed = into_target(paths.launcher())
    from_unzipped = src.resolve() != target.resolve()
    say("BgRemover setup\n")
    try:
        if from_unzipped:
            notify.notify(notify.TITLE, "جارٍ التثبيت…")
            updating = target.exists()
            say(f"{'Updating' if updating else 'Installing to'} {target} ...", end=" ", flush=True)
            _copy_package(src, target, say)
            say("done")
        has_models = _install_model_zip(src, target)
        say("Right-click menu ...", end=" ", flush=True)
        shellmenu.install(installed)  # menu first: fast and logo work while the model downloads
        say("done")
    except OSError as exc:
        log.exception("self-install failed")
        say(f"\nFAILED: {_english_reason(exc)}\n  details: {exc}")
        notify.notify(notify.TITLE, f"تعذّر التثبيت: {_arabic_reason(exc)}")
        return 1
    log.info("installed to %s", target)
    notify.notify(notify.TITLE, "تم التثبيت. اضغط بالزر الأيمن على أي صورة ← إزالة الخلفية")
    if has_models:
        say("\nAll models already present. Every level is ready.")
        return 0
    if console and from_unzipped:
        # the installed copy downloads (in this window), so the unzipped folder isn't needed later
        return _run([str(p) for p in into_target(paths.console_launcher())] + ["--download-models", "--console"])
    if console:
        return _download_models(target / "models", console=True)
    if from_unzipped:
        _spawn([str(p) for p in installed] + ["--download-models"])  # exe: no console, toasts only
        return 0
    return _download_models(target / "models")


def _english_reason(exc: BaseException) -> str:
    """Short English explanation for the progress window."""
    import errno
    import http.client
    import urllib.error

    from bgremover import modelprep

    if isinstance(exc, modelprep.NotEnoughSpace) or (isinstance(exc, OSError) and exc.errno == errno.ENOSPC):
        return "not enough free disk space"
    if isinstance(exc, PermissionError):
        return "files are in use; close any running BgRemover job and try again"
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)):
        return "no internet connection or the server did not respond"
    if isinstance(exc, ValueError) and "checksum" in str(exc):
        return "the downloaded file was damaged; run again to retry"
    return "unexpected error"


def _arabic_reason(exc: BaseException) -> str:
    """Short Arabic explanation for the errors a user can actually do something about."""
    import errno
    import http.client
    import urllib.error

    from bgremover import modelprep

    if isinstance(exc, modelprep.NotEnoughSpace):
        return str(exc)
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "المساحة غير كافية على القرص"
    if isinstance(exc, PermissionError):
        return "الملفات مستخدمة حاليًا. أغلق أي معالجة جارية وحاول مرة ثانية"
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)):
        return "انقطع الاتصال بالإنترنت أو الخادم لا يستجيب"
    if isinstance(exc, ValueError) and "checksum" in str(exc):
        return "الملف الذي وصل تالف"
    return str(exc)


def _download_models(models_dir: Path, console: bool = False, pause: bool = False) -> int:
    """One-time download of the models (fast one first, then BiRefNet, converted on the PC).

    console=True: show progress, retries and errors in this console window.
    """
    from bgremover import modelprep  # imports onnx: only needed here

    ui = None
    say = lambda *a, **k: None  # noqa: E731
    if console:
        from bgremover.console import ConsoleUI

        ui, say = ConsoleUI(), print
        say("Downloading models (one time, about 1.1 GB). Keep this window open.")
        say(f"Folder: {models_dir}")
    notify.notify(notify.TITLE, "جارٍ تحميل النموذج (حوالي 1 جيجا)… قد يستغرق عدة دقائق")
    code = 0
    try:
        modelprep.ensure_models(models_dir, ui=ui)
    except modelprep.DownloadBusy:
        say("\nAnother window is already downloading the models. You can close this one.")
        notify.notify(notify.TITLE, "تحميل النموذج شغّال بالفعل. انتظر إشعار الانتهاء")
    except Exception as exc:  # noqa: BLE001 - tell the user, the rest of the app still works
        log.exception("model download failed")
        say(f"\nFAILED: {_english_reason(exc)}\n  details: {exc}")
        say("Run BgRemover.cmd again (or pick a level from the menu) to continue where it stopped.")
        notify.notify(
            notify.TITLE,
            f"تعذّر تحميل النموذج: {_arabic_reason(exc)}. "
            "يكمل التحميل من حيث توقف عند اختيار «أشخاص / منتجات» من القائمة",
        )
        code = 1
    else:
        log.info("model downloaded to %s", models_dir)
        say("\nAll done. Every level is ready. You can close this window.")
        notify.notify(notify.TITLE, "تم تحميل النموذج. كل المستويات جاهزة")
    if pause:
        try:
            input("\nPress Enter to close this window...")
        except EOFError:
            pass
    return code


def _shell(install: bool) -> int:
    if paths.launcher() is None:
        log.error("--install/--uninstall only work from the packaged app")
        return 2
    try:
        if install:
            shellmenu.install(paths.launcher())
            notify.notify(notify.TITLE, "تم تثبيت قائمة إزالة الخلفية")
        else:
            shellmenu.uninstall()
            notify.notify(notify.TITLE, "تمت إزالة قائمة إزالة الخلفية")
    except OSError as exc:
        log.exception("shell menu change failed")
        notify.notify(notify.TITLE, f"تعذّر تعديل القائمة: {exc}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    _setup_logging()
    try:
        args = _parse(argv)
    except ValueError as exc:
        log.error("usage error: %s (argv=%r)", exc, argv)
        return 2
    if args.install or args.uninstall:
        return _shell(args.install)
    if args.download_models:
        return _download_models(models_dir(), console=args.console, pause=args.pause)
    if args.setup:
        return _self_install(console=True)
    if not args.paths:
        if paths.launcher() is not None:
            return _self_install()  # the packaged app was double-clicked
        log.error("usage error: no files given")
        return 2

    rejected: list[tuple[str, str]] = []
    jobs: list[Job] = []
    for raw in args.paths:
        path = Path(raw)
        if not path.is_file():
            rejected.append((raw, "الملف غير موجود"))
        elif path.suffix.lower() not in SUPPORTED_EXTS:
            rejected.append((raw, "نوع غير مدعوم"))
        else:
            jobs.append(Job(str(path.resolve()), args.mode))
    for raw, reason in rejected:
        log.warning("rejected %s: %s", raw, reason)

    home = app_home()
    owned = enqueue(home, jobs) if jobs else []
    factories = []  # created on first job, only in the process that holds the lock

    def handle(job: Job) -> None:
        from bgremover.pipeline import remove_background

        if not factories:
            factories.append(default_factory())
        t0 = time.perf_counter()
        try:
            img = load_image(Path(job.path))
            result = remove_background(img, Mode(job.mode), factories[0])
            out = output_path_for(Path(job.path))
            save_rgba(out, result.rgba, img.icc)
        except Exception:
            log.exception("failed %s (mode=%s)", job.path, job.mode)
            raise
        log.info(
            "done %s -> %s (mode=%s, %.1fs%s)",
            job.path, out.name, job.mode, time.perf_counter() - t0,
            f", {result.note}" if result.note else "",
        )

    def release_model() -> None:
        for f in factories:
            getattr(f, "release", lambda: None)()
        factories.clear()

    report = run_worker(
        home,
        handle,
        on_start=lambda: notify.notify(notify.TITLE, "جارٍ المعالجة…"),
        on_finish=release_model,
        owned=owned,
    )
    if not report.ran:
        report = WorkerReport(ran=bool(rejected))
    report.failed = rejected + report.failed
    if report.ran:
        notify.notify(*notify.summary(report))
    if any(reason.startswith("model file missing") for _, reason in report.failed):
        if paths.console_launcher() is not None:  # portable: show a progress window
            _spawn_console([str(p) for p in paths.console_launcher()] + ["--download-models", "--console", "--pause"])
        elif paths.launcher() is not None:
            _spawn([str(p) for p in paths.launcher()] + ["--download-models"])  # resumes if interrupted
        if paths.launcher() is not None:
            notify.notify(
                notify.TITLE,
                "النموذج الكبير غير موجود بعد، بدأ تحميله الآن. انتظر إشعار الانتهاء ثم أعد المحاولة",
            )
        else:
            notify.notify(notify.TITLE, "النموذج الكبير غير موجود. شغّل scripts/fetch_models.py")
    return 1 if report.failed else 0
