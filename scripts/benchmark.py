"""Measure speed and peak memory of each level on real photos.

    python scripts/benchmark.py --images DIR --out DIR [--modes accurate max logo fast] [--dml]

--dml tries DirectML first (the app's default is CPU until this shows DirectML is better).

Each level runs in its own process, so its peak memory is measured alone. Output PNGs
are written to --out for visual review; a markdown table is printed to stdout.
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bgremover.imageio import SUPPORTED_EXTS  # noqa: E402


class PeakRss:
    def __init__(self):
        self.proc = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.05)

    def reset(self):
        self.peak = self.proc.memory_info().rss


def child(mode: str, images: list[str], out: str, dml: bool) -> None:
    from bgremover import modes
    from bgremover.imageio import load_image, save_rgba
    from bgremover.pipeline import remove_background
    from bgremover.segment import default_factory

    if dml:
        for key in modes.PROVIDER_PREFERENCE:
            modes.PROVIDER_PREFERENCE[key] = ["DmlExecutionProvider", "CPUExecutionProvider"]
    factory = default_factory()
    rss = PeakRss()
    for path in images:
        rss.reset()
        t0 = time.perf_counter()
        img = load_image(Path(path))
        res = remove_background(img, modes.Mode(mode), factory)
        seconds = time.perf_counter() - t0
        save_rgba(Path(out) / f"{Path(path).stem}_{mode}.png", res.rgba, img.icc)
        time.sleep(0.1)
        model = modes.SETTINGS[modes.Mode(mode)].model
        if res.note:
            model = modes.SETTINGS[modes.Mode.ACCURATE].model
        provider = factory(model).provider if model else "n/a"
        h, w = img.rgb.shape[:2]
        print(json.dumps({
            "image": Path(path).name, "mp": round(h * w / 1e6, 1), "mode": mode,
            "seconds": round(seconds, 1), "peak_mb": round(rss.peak / 2**20),
            "provider": provider, "note": res.note or "",
        }, ensure_ascii=False), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--modes", nargs="+", default=["accurate", "max", "logo", "fast"])
    ap.add_argument("--dml", action="store_true")
    ap.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        child(args.child[0], args.child[1:], str(args.out), args.dml)
        return 0

    images = sorted(str(p) for p in args.images.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    args.out.mkdir(parents=True, exist_ok=True)
    print("| image | MP | level | seconds | peak RAM (MB) | provider | note |")
    print("|---|---|---|---|---|---|---|")
    failed = False
    for mode in args.modes:
        cmd = [sys.executable, __file__, "--out", str(args.out), "--child", mode, *images]
        if args.dml:
            cmd.append("--dml")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        for line in proc.stdout.splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                print(f"| {r['image']} | {r['mp']} | {r['mode']} | {r['seconds']} | {r['peak_mb']} "
                      f"| {r['provider']} | {r['note']} |", flush=True)
        if proc.returncode != 0:
            failed = True
            print(f"\n{mode} failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
