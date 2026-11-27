# BgRemover Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows right-click "إزالة الخلفية" submenu that writes a full-resolution transparent PNG next to the image, fully offline, with four quality levels.

**Architecture:** One Python package (`bgremover`) packaged by PyInstaller as `BgRemover.exe` (onedir, windowed). Explorer runs `BgRemover.exe --mode <m> "<file>"`; each invocation enqueues a job file and the first process to take a file lock becomes the single worker that loads ONNX models once and drains the queue. Masks come from BiRefNet at 1024², are upsampled to full resolution with a guided filter; logo mode uses colour keying instead of AI.

**Tech Stack:** Python 3.11, numpy, Pillow, opencv-python-headless, onnxruntime (Linux dev) / onnxruntime-directml (Windows), filelock, windows-toasts, pytest, PyInstaller.

**Spec:** `docs/superpowers/specs/2026-11-27-bg-remover-design.md`

## Global Constraints

- Python 3.11. Dependencies (pyproject `dependencies`):
  `numpy>=1.26`, `pillow>=10.4`, `opencv-python-headless>=4.10`, `filelock>=3.15`,
  `onnxruntime>=1.20; sys_platform != 'win32'`, `onnxruntime-directml>=1.20; sys_platform == 'win32'`,
  `windows-toasts>=1.3; sys_platform == 'win32'`.
  Test extra `[test]`: `pytest>=8`, `qrcode>=7.4`, `onnx>=1.16`, `psutil>=6`.
- No dependency whose licence forbids commercial use of outputs. No BRIA RMBG models, no BiRefNet *portrait* variant.
- Never write to, rename, or delete the input file. Output only `<stem>_nobg.png` (or `<stem>_nobg (N).png`) in the input's folder.
- Output pixel size == input pixel size as displayed (after EXIF orientation).
- All image file I/O through Pillow (never `cv2.imread/imwrite` — they fail on Arabic paths on Windows).
- No resident process: the worker exits when the queue is empty.
- UI copy is Arabic and exactly as written in this plan.
- `models/*.onnx` are git-ignored; never commit model files.

## Review Focus

1. **Arabic/Unicode paths** like `C:\صور\أحمد بالشماغ.jpg` — must load and save normally. Test in Task 1.
2. **Phone photos with EXIF orientation** (e.g. tag 6) — output must be upright as the user sees it, with the displayed width/height. Test in Task 1.
3. **Selecting many files at once** (Explorer starts one process per file) — must not load the model N times or freeze an 8 GB laptop; all files processed. Test in Task 6.
4. **Large photos (24 MP) in max mode** — full-resolution output without exhausting RAM. Tiled-vs-untiled test in Task 2; memory gate in Task 8.
5. **Inputs with unusual colour modes** — existing transparency (RGBA/palette PNG), CMYK JPEG, 16-bit grayscale. Colours correct, existing transparency kept. Tests in Tasks 1 and 5.

---

### Task 1: Project scaffold, paths, modes, image I/O

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/bgremover/__init__.py`, `src/bgremover/__main__.py`, `src/bgremover/paths.py`, `src/bgremover/modes.py`, `src/bgremover/imageio.py`
- Test: `tests/test_imageio.py`, `tests/test_modes.py`

**Interfaces:**
- Produces:
  - `paths.app_home() -> Path`: `$BGREMOVER_HOME` if set, else `%LOCALAPPDATA%\BgRemover` on Windows, else `~/.bgremover`; created if missing.
  - `paths.models_dir() -> Path`: `$BGREMOVER_MODELS` if set, else `<dir of sys.executable>/models` when `sys.frozen`, else `<repo root>/models`.
  - `paths.log_path() -> Path` = `app_home() / "log.txt"`.
  - `modes.Mode(str, Enum)`: `ACCURATE="accurate"`, `MAX="max"`, `LOGO="logo"`, `FAST="fast"`.
  - `modes.MENU_ORDER = [Mode.ACCURATE, Mode.MAX, Mode.LOGO, Mode.FAST]`
  - `modes.LABELS = {ACCURATE: "أشخاص / منتجات", MAX: "دقة قصوى (شماغ، شعر، حواف)", LOGO: "شعار / QR / ملصق", FAST: "سريع"}`; `modes.MENU_TITLE = "إزالة الخلفية"`.
  - `modes.ModeSettings` (frozen dataclass): `model: str | None`, `tta_flip: bool`, `refine: bool`, `decontaminate: bool`, `gf_eps: float`.
  - `modes.SETTINGS`: ACCURATE=`("birefnet-general", False, True, False, 1e-3)`, MAX=`("birefnet-general", True, True, True, 1e-4)`, LOGO=`(None, False, False, False, 0.0)`, FAST=`("birefnet-lite", False, False, False, 0.0)`.
  - `modes.MODEL_FILES = {"birefnet-general": "BiRefNet-general-epoch_244.onnx", "birefnet-lite": "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"}`
  - `modes.PROVIDER_PREFERENCE: dict[str, list[str]]` = both models → `["DmlExecutionProvider", "CPUExecutionProvider"]` (Task 8 may change).
  - `imageio.SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}`
  - `imageio.LoadedImage` (dataclass): `rgb: np.ndarray` (H,W,3 uint8), `alpha: np.ndarray | None` (H,W uint8), `icc: bytes | None`.
  - `imageio.load_image(path: Path) -> LoadedImage`
  - `imageio.output_path_for(src: Path) -> Path`
  - `imageio.save_rgba(path: Path, rgba: np.ndarray, icc: bytes | None) -> None`

- [ ] **Step 1: Scaffold.** `pyproject.toml` (setuptools, `src` layout, deps per Global Constraints, `[project.scripts] bgremover = "bgremover.cli:main"`, pytest marker `models: needs real ONNX models`). `.gitignore`: `models/*.onnx`, `dist/`, `build/`, `__pycache__/`, `.venv/`. `__main__.py` calls `bgremover.cli.main()` (cli lands in Task 6; until then `__main__` can be a stub). Create venv and `pip install -e .[test]`.

- [ ] **Step 2: Write the failing tests** in `tests/test_imageio.py` and `tests/test_modes.py`:

```python
def test_arabic_path_roundtrip(tmp_path):
    d = tmp_path / "صور"; d.mkdir()
    src = d / "أحمد بالشماغ.jpg"
    Image.new("RGB", (40, 30), (200, 10, 10)).save(src)
    img = load_image(src)
    assert img.rgb.shape == (30, 40, 3) and img.alpha is None
    out = output_path_for(src)
    assert out == d / "أحمد بالشماغ_nobg.png"
    save_rgba(out, np.dstack([img.rgb, np.full((30, 40), 255, np.uint8)]), None)
    assert Image.open(out).mode == "RGBA"

def test_exif_orientation_applied(tmp_path):
    im = Image.new("RGB", (40, 30), "white"); exif = im.getexif(); exif[0x0112] = 6
    p = tmp_path / "phone.jpg"; im.save(p, exif=exif)
    assert load_image(p).rgb.shape == (40, 30, 3)   # rotated: H=40, W=30

def test_output_name_collision(tmp_path):
    src = tmp_path / "a.png"; Image.new("RGB", (2, 2)).save(src)
    (tmp_path / "a_nobg.png").write_bytes(b"x")
    (tmp_path / "a_nobg (2).png").write_bytes(b"x")
    assert output_path_for(src) == tmp_path / "a_nobg (3).png"

def test_existing_alpha_and_palette(tmp_path):
    rgba = Image.new("RGBA", (4, 4), (0, 255, 0, 128)); rgba.save(tmp_path / "t.png")
    img = load_image(tmp_path / "t.png"); assert img.alpha[0, 0] == 128
    rgba.convert("P").save(tmp_path / "p.png", transparency=0)
    assert load_image(tmp_path / "p.png").alpha is not None

def test_cmyk_and_16bit_gray(tmp_path):
    Image.new("CMYK", (4, 4), (0, 255, 255, 0)).save(tmp_path / "c.jpg")
    r, g, b = load_image(tmp_path / "c.jpg").rgb[0, 0]; assert r > 200 and g < 60 and b < 60
    Image.new("I;16", (4, 4), 65535).save(tmp_path / "g.png")
    assert (load_image(tmp_path / "g.png").rgb == 255).all()

def test_icc_profile_kept(tmp_path): ...  # save JPEG with icc_profile=b"..." from PIL.ImageCms.createProfile("sRGB"); load → icc equal; save_rgba → output .info["icc_profile"] equal

def test_save_is_atomic_and_leaves_no_temp(tmp_path): ...  # after save_rgba only the target file exists in the folder
```

`tests/test_modes.py`: `MENU_ORDER` has 4 distinct modes; every `SETTINGS[m].model` is `None` or a key of `MODEL_FILES`; `LABELS[Mode.FAST] == "سريع"`.

- [ ] **Step 3: Run tests, expect FAIL** — `python -m pytest tests/test_imageio.py tests/test_modes.py -v` → ImportError.

- [ ] **Step 4: Implement** `paths.py`, `modes.py`, `imageio.py`. `load_image`: `ImageOps.exif_transpose`, then convert by mode: `CMYK`→RGB; `I;16`/`I`→ scale to 8-bit (`>> 8` for I;16); `P`/`LA`/`RGBA`/transparency → RGBA and split alpha (alpha `None` if all 255); else RGB. `save_rgba`: write to `<path>.tmp` in the same folder, `os.replace` onto target; `icc_profile` passed when not None.

- [ ] **Step 5: Run tests, expect PASS.**

- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: scaffold, modes, unicode-safe image io"`

---

### Task 2: Full-resolution mask refinement

**Files:**
- Create: `src/bgremover/refine.py`
- Test: `tests/test_refine.py`

**Interfaces:**
- Produces:
  - `refine.guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray` — guide and src are (H,W) float32; result float32. Standard He et al. grey guided filter with `cv2.boxFilter` (normalized, ksize `2r+1`).
  - `refine.gf_radius(h: int, w: int) -> int` = `max(4, round(4 * max(h, w) / 1024))`.
  - `refine.upsample_alpha(alpha_lr: np.ndarray, rgb: np.ndarray, refine: bool, eps: float) -> np.ndarray` — `alpha_lr` float32 in [0,1] any size; returns (H,W) float32 in [0,1]. Bilinear `cv2.resize` to (W,H); if `refine`, guided filter with guide = grey of `rgb` / 255, radius `gf_radius`, `eps`; then clip and snap `<0.02→0`, `>0.98→1`.
  - `refine.estimate_foreground(rgb: np.ndarray, alpha: np.ndarray, tile: int = 2048) -> np.ndarray` — returns uint8 (H,W,3) with background colour bleed removed at semi-transparent edges.

- [ ] **Step 1: Write the failing tests:**

```python
def test_upsample_keeps_full_size_and_range():
    rgb = np.zeros((3000, 2000, 3), np.uint8); a = np.random.rand(1024, 1024).astype(np.float32)
    out = upsample_alpha(a, rgb, refine=True, eps=1e-3)
    assert out.shape == (3000, 2000) and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1

def test_guided_refine_snaps_edge_to_image_edge():
    # image: left half black, right half white (edge at x=500); coarse mask edge blurred over ±40 px
    ...  # after upsample_alpha(refine=True, eps=1e-4): alpha at x=490 < 0.1 and at x=510 > 0.9

def test_snapping_gives_exact_zero_and_one(): ...  # constant 0.01 → all 0.0; constant 0.99 → all 1.0

def test_foreground_removes_green_bleed():
    # red subject on green background, alpha ramps 0→1 over 20 px; observed = a*red + (1-a)*green
    fg = estimate_foreground(observed, alpha)
    # at pixels with 0.3 < alpha < 0.7: fg green channel < 60 and red channel > 180

def test_foreground_tiled_matches_untiled():
    # 2600x1800 random-smooth image + soft circular alpha
    assert np.abs(estimate_foreground(img, a, tile=1024).astype(int) - estimate_foreground(img, a, tile=10_000).astype(int)).max() <= 2

def test_foreground_untouched_where_opaque(): ...  # pixels with alpha == 1 equal input exactly
```

- [ ] **Step 2: Run, expect FAIL.**

- [ ] **Step 3: Implement.** `estimate_foreground` uses Forte & Pitié "blur fusion" (ICIP 2021), float32, image and alpha in [0,1], alpha shaped (H,W,1):

```python
def _fb_blur(image, F, B, alpha, r):
    ba = cv2.blur(alpha, (r, r))[..., None]
    bF = cv2.blur(F * alpha, (r, r)) / (ba + 1e-5)
    bB = cv2.blur(B * (1 - alpha), (r, r)) / ((1 - ba) + 1e-5)
    F = np.clip(bF + alpha * (image - alpha * bF - (1 - alpha) * bB), 0, 1)
    return F, bB
# r1 = max(15, round(90 * long_side / 2000)); r2 = max(3, round(6 * long_side / 2000))
# F, bB = _fb_blur(I, I, I, a, r1); F, _ = _fb_blur(I, F, bB, a, r2)
```
  Tiling: split into `tile`×`tile` cells; process only cells containing any `0 < alpha < 1`, each with an overlap margin of `2*r1` on every side (computed on the padded crop, written back unpadded); cells without partial alpha copy input. r1/r2 computed from the **full** image size so tiled == untiled. Finally set pixels with alpha == 1 back to the input exactly.

- [ ] **Step 4: Run, expect PASS.**

- [ ] **Step 5: Commit** — `feat: guided-filter alpha upsampling and blur-fusion edge decontamination`

---

### Task 3: Logo / QR / sticker colour keying

**Files:**
- Create: `src/bgremover/colorkey.py`
- Test: `tests/test_colorkey.py`

**Interfaces:**
- Produces:
  - `colorkey.BorderStats` (dataclass): `color: np.ndarray` (3,) float32 RGB 0–255, `uniform: bool`.
  - `colorkey.border_stats(rgb: np.ndarray) -> BorderStats` — samples the outer 2-px ring; `color` = per-channel median; `uniform` = 95th percentile of Euclidean RGB distance from `color` `< 20`.
  - `colorkey.color_key(rgb: np.ndarray, bg: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — returns (alpha float32 (H,W), unmixed rgb uint8). `d` = Euclidean RGB distance to `bg`; `alpha = clip((d - 12) / (40 - 12), 0, 1)`; unmixed `F = (C - (1 - a) * bg) / a` where `a > 0`, clipped, else `C`. Keys globally (holes in letters become transparent).
  - `colorkey.protect_qr(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray` — `cv2.QRCodeDetector().detectMulti`; for each found quad, expand about its centre by 15% of its side on each side, clip to image, fill alpha = 1 inside (`cv2.fillPoly`). Returns new alpha; unchanged if none found.

- [ ] **Step 1: Write the failing tests:**

```python
def test_uniform_white_detected(): assert border_stats(white_with_black_logo).uniform
def test_photo_background_not_uniform(): assert not border_stats(random_noise_img).uniform

def test_logo_hole_is_transparent():
    # black ring "O" on white: centre of ring → alpha 0, ring stroke → alpha 1

def test_antialiased_edge_unmixed():
    # pixel = 50% black over white (128,128,128) → alpha ≈ 0.5 (±0.1), unmixed ≈ (0,0,0) (±20)

def test_qr_still_scans_on_black():
    img = np.array(qrcode.make("https://example.com/test").convert("RGB"))
    bs = border_stats(img); a, fg = color_key(img, bs.color); a = protect_qr(img, a)
    comp = (fg * a[..., None] + 0 * (1 - a[..., None])).astype(np.uint8)   # on black
    text, *_ = cv2.QRCodeDetector().detectAndDecode(comp)
    assert text == "https://example.com/test"

def test_qr_scans_on_black_without_protect_fails_or_differs():  # documents why protect_qr exists
    ...  # same as above without protect_qr → decoded text != payload
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run, expect PASS.** If the second QR test passes even without protection, delete that test (it is documentation only) and keep the first.
- [ ] **Step 5: Commit** — `feat: colour-key mode with QR protection`

---

### Task 4: ONNX segmenter and model fetching

**Files:**
- Create: `src/bgremover/segment.py`, `scripts/fetch_models.py`, `models/SHA256SUMS` (after first fetch)
- Test: `tests/test_segment.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: `paths.models_dir()`, `modes.MODEL_FILES`, `modes.PROVIDER_PREFERENCE` (Task 1).
- Produces:
  - `segment.INPUT_SIZE = 1024`
  - `segment.Segmenter` (Protocol): `predict(self, rgb: np.ndarray) -> np.ndarray` — rgb (H,W,3) uint8 → float32 (1024,1024) in [0,1].
  - `segment.OnnxSegmenter(model_path: Path, providers: list[str])` with `.predict` and `.provider: str` (provider actually in use).
  - `segment.SegmenterFactory = Callable[[str], Segmenter]`
  - `segment.default_factory() -> SegmenterFactory` — caches one `OnnxSegmenter` per model key; path `models_dir() / MODEL_FILES[key]`; raises `FileNotFoundError` with the missing path in the message.

- [ ] **Step 1: Test fixture.** In `tests/conftest.py`, fixture `tiny_model(tmp_path) -> Path` builds an ONNX model with `onnx.helper` (opset 13): input `"input_image"` float32 `[1,3,1024,1024]` → `ReduceMean(axes=[1], keepdims=1)` → output `[1,1,1024,1024]`.

- [ ] **Step 2: Write the failing tests:**

```python
def test_predict_shape_and_sigmoid(tiny_model):
    s = OnnxSegmenter(tiny_model, ["CPUExecutionProvider"])
    white = s.predict(np.full((300, 500, 3), 255, np.uint8)); black = s.predict(np.zeros((300, 500, 3), np.uint8))
    assert white.shape == (1024, 1024) and white.dtype == np.float32
    assert white.mean() > 0.8 and black.mean() < 0.2

def test_falls_back_to_cpu_when_dml_fails(tiny_model, monkeypatch):
    # wrap ort.InferenceSession so construction raises if "DmlExecutionProvider" is in providers
    s = OnnxSegmenter(tiny_model, ["DmlExecutionProvider", "CPUExecutionProvider"])
    s.predict(np.zeros((10, 10, 3), np.uint8)); assert s.provider == "CPUExecutionProvider"

def test_falls_back_when_first_run_fails(tiny_model, monkeypatch): ...  # session.run raises once under DML → retried on CPU, result returned

def test_factory_caches_and_reports_missing(tmp_path, monkeypatch, tiny_model):
    # BGREMOVER_MODELS=tmp_path; copy tiny_model to MODEL_FILES["birefnet-lite"]
    f = default_factory(); assert f("birefnet-lite") is f("birefnet-lite")
    with pytest.raises(FileNotFoundError, match="BiRefNet-general-epoch_244.onnx"): f("birefnet-general")
```

- [ ] **Step 3: Run, expect FAIL.**

- [ ] **Step 4: Implement `OnnxSegmenter`.** Preprocess: `cv2.resize` to 1024×1024 `INTER_LINEAR`, `/255`, normalise mean `(0.485, 0.456, 0.406)` std `(0.229, 0.224, 0.225)`, NCHW float32. Run with `session.get_inputs()[0].name`; take `outputs[0][0, 0]`, apply sigmoid. Session options: `graph_optimization_level=ORT_ENABLE_ALL`; `intra_op_num_threads = os.cpu_count() // 2 or 1`; when DML is in providers set `enable_mem_pattern=False` and `execution_mode=ORT_SEQUENTIAL` (DirectML requirement). On construction failure or first-`run` failure with a non-CPU provider: log a warning, rebuild with `["CPUExecutionProvider"]`.

- [ ] **Step 5: Run, expect PASS.**

- [ ] **Step 6: `scripts/fetch_models.py`.** Downloads into `models/` (skip if present):
  - `https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx`
  - `https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx`

  Downloads to `.part`, then renames. If `models/SHA256SUMS` exists, verifies and exits non-zero on mismatch; with `--write-sums` writes it. Run `python scripts/fetch_models.py --write-sums` once. If github.com is blocked in this environment, run it on the owner's laptop instead. Commit `SHA256SUMS`, not the models.

- [ ] **Step 7: Commit** — `feat: ONNX segmenter with DirectML→CPU fallback; model fetch script`

---

### Task 5: Pipeline

**Files:**
- Create: `src/bgremover/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `LoadedImage` (T1), `Mode`, `SETTINGS` (T1), `upsample_alpha`, `estimate_foreground` (T2), `border_stats`, `color_key`, `protect_qr` (T3), `SegmenterFactory` (T4).
- Produces:
  - `pipeline.Result` (dataclass): `rgba: np.ndarray` (H,W,4 uint8), `note: str | None`.
  - `pipeline.remove_background(img: LoadedImage, mode: Mode, get_segmenter: SegmenterFactory) -> Result`

Behaviour:
- AI modes: `a_lr = seg.predict(rgb)`. If `tta_flip`, average it with `np.fliplr(seg.predict(np.fliplr(rgb)))`. Then `alpha = upsample_alpha(a_lr, rgb, refine, gf_eps)`. RGB = `estimate_foreground` if `decontaminate`, else the original.
- LOGO: if `border_stats(rgb).uniform`, use `color_key` + `protect_qr`, with RGB = unmixed. Otherwise run as ACCURATE and set `note = "logo: background not uniform, used accurate"`.
- If `img.alpha` is not None: `alpha *= img.alpha / 255`.
- `rgba = dstack(rgb, round(alpha*255))` as uint8.

- [ ] **Step 1: Write the failing tests** with a `FakeSegmenter` that returns a centred disc mask at 1024² and counts calls per model key:

```python
def test_accurate_full_size_and_model(): # 1500x900 input → rgba (1500,900,4); factory asked for "birefnet-general" once; predict called once
def test_max_uses_flip_tta(): # predict called twice; second call receives a horizontally flipped image
def test_fast_uses_lite_model(): # factory asked for "birefnet-lite"
def test_logo_uniform_uses_no_model(): # white bg + black square → factory never called; square alpha 255, corner alpha 0
def test_logo_nonuniform_falls_back(): # noisy bg → factory asked for "birefnet-general"; result.note startswith "logo:"
def test_existing_alpha_multiplied(): # img.alpha all 0 → output alpha all 0 in every mode
def test_opaque_region_rgb_unchanged_in_max(): # where output alpha==255, rgb equals input
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** per Behaviour.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: per-mode background removal pipeline`

---

### Task 6: Single-worker job queue, notifications, CLI

**Files:**
- Create: `src/bgremover/jobqueue.py`, `src/bgremover/notify.py`, `src/bgremover/cli.py`
- Modify: `src/bgremover/__main__.py` (call `cli.main`)
- Test: `tests/test_jobqueue.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `paths.app_home/log_path` (T1), `load_image/save_rgba/output_path_for/SUPPORTED_EXTS` (T1), `remove_background` (T5), `default_factory` (T4).
- Produces:
  - `jobqueue.Job` (dataclass): `path: str`, `mode: str`.
  - `jobqueue.WorkerReport` (dataclass): `ran: bool`, `done: list[str]`, `failed: list[tuple[str, str]]` (path, reason).
  - `jobqueue.enqueue(home: Path, jobs: list[Job]) -> None`: writes `home/jobs/<time_ns>-<pid>-<i>.json` atomically (`.tmp` then `os.replace`).
  - `jobqueue.run_worker(home: Path, handle: Callable[[Job], None], on_start: Callable[[], None] = lambda: None) -> WorkerReport`. Blocks on `FileLock(home/"worker.lock")` with no timeout. Once it holds the lock:
    - Any files already in `home/processing/` are stale from a crashed run. Report them as failed with reason `"انقطعت المعالجة"` and delete them.
    - Loop: take the oldest `jobs/*.json`, move it into `processing/`, call `handle`, record done or failed with `str(exc)`, then delete it. Stop when `jobs/` is empty.
    - Call `on_start` once, before the first job. `ran` is True only if at least one job or stale file was handled.
  - `notify.notify(title: str, message: str) -> None`: uses `windows_toasts` on Windows; otherwise it only logs. It never raises.
  - `notify.summary(report: WorkerReport) -> tuple[str, str]`:
    - Title is always `"إزالة الخلفية"`.
    - Message: `"تمت إزالة الخلفية من {n} صورة"`. If any failed, add a new line with `"تعذّرت معالجة {k}: {names}"`, where names are the first 3 file names joined by `"، "`, followed by `"…"` if there are more.
  - `cli.main(argv: list[str] | None = None) -> int`:
    - Arguments: `[--mode accurate|max|logo|fast] [--install | --uninstall] PATH...`. Mode defaults to `accurate`, so files dragged onto the exe use it.
    - Paths with unsupported extensions or that don't exist are not queued. They are reported in the final toast.
    - Logs to `log_path()` with timestamp, path, mode, provider, seconds and note.
    - On the worker's `on_start`, shows the toast `notify("إزالة الخلفية", "جارٍ المعالجة…")`. After the queue drains (if `ran`), shows the `summary` toast.
    - Return codes: 0 if everything succeeded, 1 if anything failed, 2 for a usage error.
    - `--install` / `--uninstall` call `shellmenu` (Task 7). Until Task 7 lands, they are a stub that returns 2.

- [ ] **Step 1: Write the failing tests:**

```python
def test_worker_processes_in_order(tmp_path): # enqueue 3 → handle sees paths in order; report.done has 3
def test_failure_does_not_stop_queue(tmp_path): # handle raises on 2nd → done 2, failed 1 with message
def test_stale_processing_reported(tmp_path): # pre-create processing/x.json → reported failed "انقطعت المعالجة"
def test_many_processes_one_model_load(tmp_path):
    # spawn 12 subprocesses (multiprocessing, 'spawn') each: enqueue its own job then run_worker with a handle
    # that records (pid, enter_ns, exit_ns) to home/intervals/<job>.json and writes an output marker.
    # assert all 12 markers exist, and no two handle intervals intersect (only one worker — one model — at a time)
def test_summary_text():
    assert summary(WorkerReport(True, ["a.jpg"] * 2, [("x/b.jpg", "e")]))[1] == "تمت إزالة الخلفية من 2 صورة\nتعذّرت معالجة 1: b.jpg"
```

  `tests/test_cli.py` runs everything with a FakeSegmenter (monkeypatch `cli.default_factory`), `BGREMOVER_HOME=tmp_path/home`, and `notify.notify` recorded:
  - `main(["--mode", "fast", str(img)])` returns 0, writes `img_nobg.png`, and records 2 toasts (start, summary).
  - `.gif` input: returns 1. The summary mentions the file. Nothing is queued.
  - Bare `main([])` returns 2.

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Models load lazily inside `handle` via a factory created once per `main` call, so processes waiting on the lock never load a model.
- [ ] **Step 4: Run, expect PASS** (`python -m pytest -v`, full suite).
- [ ] **Step 5: Commit** — `feat: single-worker queue, toasts, CLI`

---

### Task 7: Right-click menu install/uninstall

**Files:**
- Create: `src/bgremover/shellmenu.py`
- Modify: `src/bgremover/cli.py` (wire `--install/--uninstall`; on success, notify `"تم تثبيت قائمة إزالة الخلفية"` / `"تمت إزالة قائمة إزالة الخلفية"`)
- Test: `tests/test_shellmenu.py`

**Interfaces:**
- Consumes: `MENU_ORDER`, `LABELS`, `MENU_TITLE` (T1), `SUPPORTED_EXTS` (T1).
- Produces:
  - `shellmenu.RegValue` (frozen dataclass): `key: str` (relative to HKCU), `name: str` (`""` = default value), `value: str`.
  - `shellmenu.BASE = r"Software\Classes\SystemFileAssociations\{ext}\shell\BgRemover"`
  - `shellmenu.menu_entries(exe: Path) -> list[RegValue]`. For each ext in `SUPPORTED_EXTS`:
    - On `BASE`: `MUIVerb=MENU_TITLE`, `SubCommands=""`, `Icon="<exe>",0`.
    - For each mode at index i in `MENU_ORDER`, subkey `BASE\shell\{i+1}{mode.value}`: `MUIVerb=LABELS[mode]`.
    - The `\command` default value is `"<exe>" --mode {mode.value} "%1"`.
  - `shellmenu.install(exe: Path) -> None` / `shellmenu.uninstall() -> None`: on Windows these use `winreg`. Elsewhere they raise `OSError("Windows only")`. Uninstall deletes each `BgRemover` tree, ignoring trees that are missing.

- [ ] **Step 1: Write the failing tests:**
  - For `.jpg`, entries contain the four submenu labels in `MENU_ORDER`.
  - The command for fast is exactly `"C:\Apps\BgRemover\BgRemover.exe" --mode fast "%1"` (built from `Path(r"C:\Apps\BgRemover\BgRemover.exe")`, compared as a string).
  - All 7 extensions are covered.
  - `install` raises `OSError` on non-Windows (`skipif win32`).
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: HKCU context submenu install/uninstall`

---

### Task 8: Real-model check, benchmark, tuning

**Files:**
- Create: `scripts/benchmark.py`, `tests/test_real_models.py`, `docs/benchmark.md`
- Modify (only if results require): `src/bgremover/modes.py` (`PROVIDER_PREFERENCE`, `gf_eps`)

**Interfaces:**
- Consumes: `default_factory` (T4), `remove_background` (T5), `load_image/save_rgba` (T1).

- [ ] **Step 1: Real-model smoke test** (`@pytest.mark.models`, skip if the model files are missing):
  - Input: a 1600×1200 image with a vertical linear-gradient background and a filled solid-colour ellipse in the centre (≈40% of the area).
  - In accurate mode, mean alpha inside the ellipse must be > 0.9 and in the corners < 0.1.
  - Repeat for fast.
  - This confirms that output index 0 + sigmoid is the right post-processing. If it fails, inspect `session.get_outputs()`, fix `OnnxSegmenter`, and re-run Task 4's tests.

- [ ] **Step 2: Run** `python -m pytest -m models -v`. Expect PASS.

- [ ] **Step 3: `scripts/benchmark.py --images DIR --out DIR [--modes ...]`.**
  - For each image × mode, it writes the PNG and measures wall time and peak RSS.
  - Peak RSS is measured with `psutil`, sampled every 50 ms in a thread.
  - It also records the provider in use.
  - Prints a markdown table to stdout.

- [ ] **Step 4: Run on the owner's laptop** with their own photos, including shemagh/jacket portraits, one ~12 MP and one ~24 MP photo, a logo and a QR.
  - Running in this container first is fine as a CPU sanity check.
  - Gates on the laptop:
    - accurate, 12 MP: ≤ 20 s, peak RSS ≤ 4 GB
    - max, 24 MP: ≤ 90 s, peak RSS ≤ 5 GB
    - fast: ≤ 5 s
  - Also run each mode with `PROVIDER_PREFERENCE=["CPUExecutionProvider"]`. Keep DirectML for a model only if it is faster and its output matches CPU within mean |Δalpha| < 0.01.
  - If the 24 MP max gate fails on RAM, lower `estimate_foreground`'s `tile` to 1024 and re-measure.

- [ ] **Step 5: Owner visual review.** The owner opens the outputs and confirms:
  - shemagh tails and jacket edges are kept;
  - hair edges show no green or other background-colour fringe in max mode;
  - the QR scans from a phone when placed on a dark background.
  
  Record the results, timings and any `modes.py` changes in `docs/benchmark.md`.

- [ ] **Step 6: Commit** — `perf: benchmark results and provider/eps tuning`

---

### Task 9: Windows packaging, install, acceptance

**Files:**
- Create: `packaging/BgRemover.spec`, `packaging/build.ps1`, `packaging/README-ar.txt`

**Interfaces:**
- Consumes: `cli.main` (T6), `--install` (T7), `models/` (T4).

- [ ] **Step 1: PyInstaller spec.**
  - Onedir, `console=False`, name `BgRemover`, entry `src/bgremover/__main__.py`.
  - Collect onnxruntime binaries (`collect_dynamic_libs("onnxruntime")`, which covers `DirectML.dll`).
  - Collect `windows_toasts` data.
  - No models inside the bundle.

- [ ] **Step 2: `build.ps1`** (run on Windows, Python 3.11):
  - Create a venv and `pip install . pyinstaller`.
  - Run `pyinstaller packaging/BgRemover.spec`.
  - Copy `models\*.onnx` and `SHA256SUMS` to `dist\BgRemover\models\`.
  - Copy `README-ar.txt`.
  - Zip to `dist\BgRemover.zip`.
  
  Run it on the owner's laptop (via an attached computer folder, or the owner runs it). Expected: `dist\BgRemover\BgRemover.exe` exists and the zip is about 1.3–1.6 GB.

- [ ] **Step 3: `README-ar.txt`** (Arabic, short):
  - Unzip to `%LOCALAPPDATA%\Programs\BgRemover`.
  - Install: `BgRemover.exe --install`. Uninstall: `BgRemover.exe --uninstall`.
  - The menu is under "إظهار المزيد من الخيارات" (Shift+F10) on Windows 11.
  - Up to 15 files at once from the menu; for more, drag them onto `BgRemover.exe`.
  - Where the log file is.

- [ ] **Step 4: Acceptance on the laptop.** Check each item and note pass/fail in `docs/benchmark.md`:
  1. After `--install`, the right-click on a `.jpg` shows "إزالة الخلفية" with the 4 items in order.
  2. Each item produces `<name>_nobg.png` at the original size, with start and finish toasts and no window.
  3. Run on a file in a folder with an Arabic name.
  4. Select 10 photos and choose "أشخاص / منتجات": all 10 outputs appear and Task Manager shows only one BgRemover process using significant RAM.
  5. Run an image a second time and get `_nobg (2).png`; the original is unchanged.
  6. Rename a `.txt` to `.jpg` and run it: a failure toast appears and the log has the reason.
  7. `--uninstall` removes the menu.

- [ ] **Step 5: Commit** — `build: Windows packaging and Arabic install notes`
