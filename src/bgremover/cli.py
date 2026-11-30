"""Entry point: BgRemover.exe [--mode accurate|max|logo|fast] [--install|--uninstall] PATH..."""

import argparse
import logging
import shutil
import zipfile
import sys
import time
from pathlib import Path

from bgremover import notify, shellmenu
from bgremover.imageio import SUPPORTED_EXTS, load_image, output_path_for, save_rgba
from bgremover.jobqueue import Job, WorkerReport, enqueue, run_worker
from bgremover.modes import Mode
from bgremover.paths import MODEL_ZIP_NAME, app_home, install_dir, launcher, log_path, package_root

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
    p.add_argument("paths", nargs="*")
    return p.parse_args(argv)


def default_factory():
    from bgremover.segment import default_factory as make

    return make()


def _all_models_present(target: Path) -> bool:
    from bgremover.modes import MODEL_FILES

    return all((target / "models" / name).exists() for name in MODEL_FILES.values())


def _install_model_zip(src: Path, target: Path) -> bool:
    """Extract models/* from BgRemover-model.zip found next to the unzipped folder (offline
    alternative to the download). Returns True when every model is present afterwards.
    """
    from bgremover.modes import MODEL_FILES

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
                parts = Path(info.filename).parts
                # only plain files directly inside models/ (no "..", no sub-folders)
                if len(parts) == 2 and parts[0] == "models" and ".." not in parts and not info.is_dir():
                    with z.open(info) as data, open(target / "models" / parts[1], "wb") as out:
                        shutil.copyfileobj(data, out)
        log.info("models extracted from %s", archive)
        break
    return _all_models_present(target)


def _self_install() -> int:
    """Double-clicked BgRemover.exe: copy the package to the install folder and add the menu."""
    src, target = package_root(), install_dir()
    # Same launcher, but pointing into the install folder instead of the unzipped one.
    installed = [target / p.relative_to(src) for p in launcher()]
    try:
        if src.resolve() != target.resolve():
            notify.notify(notify.TITLE, "جارٍ التثبيت…")
            shutil.copytree(src, target, dirs_exist_ok=True)
        has_models = _install_model_zip(src, target)
        shellmenu.install(installed)  # menu first: fast and logo work while the model downloads
    except OSError as exc:
        log.exception("self-install failed")
        notify.notify(notify.TITLE, f"تعذّر التثبيت: {exc}")
        return 1
    log.info("installed to %s", target)
    notify.notify(notify.TITLE, "تم التثبيت. اضغط بالزر الأيمن على أي صورة ← إزالة الخلفية")
    if not has_models:
        _download_models(target / "models")
    return 0


def _download_models(models_dir: Path) -> None:
    """One-time download of the models (fast one first, then BiRefNet, converted on the PC)."""
    from bgremover import modelprep  # imports onnx: only needed here

    notify.notify(notify.TITLE, "جارٍ تحميل النموذج (حوالي 1 جيجا)… قد يستغرق عدة دقائق")
    try:
        modelprep.ensure_models(models_dir)
    except Exception as exc:  # noqa: BLE001 - tell the user, the rest of the app still works
        log.exception("model download failed")
        notify.notify(
            notify.TITLE,
            f"تعذّر تحميل النموذج: {exc}. تأكد من الإنترنت واضغط BgRemover مرة ثانية",
        )
        return
    log.info("model downloaded to %s", models_dir)
    notify.notify(notify.TITLE, "تم تحميل النموذج. كل المستويات جاهزة")


def _shell(install: bool) -> int:
    if launcher() is None:
        log.error("--install/--uninstall only work from the packaged app")
        return 2
    try:
        if install:
            shellmenu.install(launcher())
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
    if not args.paths:
        if launcher() is not None:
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
        notify.notify(
            notify.TITLE,
            "النموذج الكبير غير موجود بعد. اضغط مرتين على BgRemover في مجلد البرنامج لتحميله",
        )
    return 1 if report.failed else 0
