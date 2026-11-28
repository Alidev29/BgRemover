"""Windows toast notifications (logged only on other platforms). Never raises."""

import logging
import sys
from pathlib import PurePath, PureWindowsPath

from bgremover.jobqueue import WorkerReport

log = logging.getLogger(__name__)

TITLE = "إزالة الخلفية"


def notify(title: str, message: str) -> None:
    log.info("toast: %s | %s", title, message.replace("\n", " / "))
    if sys.platform != "win32":
        return
    try:
        from windows_toasts import Toast, WindowsToaster

        toast = Toast()
        toast.text_fields = [title, message]
        WindowsToaster("BgRemover").show_toast(toast)
    except Exception:  # noqa: BLE001 - feedback is best effort
        log.exception("toast failed")


def _name(path: str) -> str:
    return PureWindowsPath(path).name if "\\" in path else PurePath(path).name


def summary(report: WorkerReport) -> tuple[str, str]:
    lines = []
    if report.done:
        lines.append(f"تمت إزالة الخلفية من {len(report.done)} صورة")
    if report.failed:
        names = [_name(p) for p, _ in report.failed]
        shown = "، ".join(names[:3]) + ("…" if len(names) > 3 else "")
        lines.append(f"تعذّرت معالجة {len(report.failed)}: {shown}")
    return TITLE, "\n".join(lines)
