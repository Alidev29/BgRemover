"""Progress window for the one-time model download (shown by BgRemover.cmd).

English on purpose: the Windows console shows Arabic text reversed and unjoined.
"""

import math
import sys
import time

from bgremover.modelprep import DownloadUI

MB = 2**20


def format_progress(done: int, total: int, bytes_per_s: float) -> str:
    pct = 100 * done / total if total else 0.0
    line = f"  {pct:.1f}%   {done / MB:.1f} / {total / MB:.1f} MB"
    if total and done >= total:
        return line + "   done"
    if bytes_per_s <= 0:
        return line + "   starting..."
    left = (total - done) / bytes_per_s
    eta = f"about {math.ceil(left)} s left" if left < 60 else f"about {math.ceil(left / 60)} min left"
    return f"{line}   {bytes_per_s / MB:.1f} MB/s   {eta}"


class ConsoleUI(DownloadUI):
    """Prints download steps; the progress line is redrawn in place (at most ~3 times a second)."""

    def __init__(self, stream=None):
        self.out = stream or sys.stdout
        self._t0 = time.monotonic()
        self._start_done = 0
        self._last_draw = 0.0
        self._on_progress_line = False

    def _print(self, text: str) -> None:
        if self._on_progress_line:
            self.out.write("\n")
            self._on_progress_line = False
        self.out.write(text + "\n")
        self.out.flush()

    def start_model(self, index, count, name):
        self._print(f"\n[{index}/{count}] {name}")
        self._t0, self._start_done = time.monotonic(), 0

    def progress(self, done, total):
        now = time.monotonic()
        if done < total and now - self._last_draw < 0.3:
            return
        if not self._start_done:
            self._start_done = done if done < total else 0  # bytes already there when resuming
        elapsed = max(now - self._t0, 1e-6)
        speed = (done - self._start_done) / elapsed if elapsed > 1 else 0.0
        self.out.write("\r" + format_progress(done, total, speed).ljust(70))
        self.out.flush()
        self._on_progress_line = done < total
        self._last_draw = now
        if done >= total:
            self.out.write("\n")

    def retry(self, reason, attempt, attempts, delay):
        self._print(f"  {reason} - retrying in {delay:g} s (attempt {attempt + 1} of {attempts})")
        self._t0, self._start_done = time.monotonic(), 0

    def resume(self, offset):
        self._print(f"  resuming from {offset / MB:.1f} MB")

    def step(self, text):
        messages = {
            "verifying": "  verifying checksum ...",
            "converting": "  converting for low memory use (about 1 minute) ...",
        }
        self._print(messages.get(text, f"  {text}"))

    def say(self, text: str) -> None:
        self._print(text)
