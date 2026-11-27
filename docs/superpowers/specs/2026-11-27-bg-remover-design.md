# BgRemover — Right-click background removal for Windows (Design)

## Intent

A local Windows tool that removes image backgrounds from Explorer's right-click
menu, with no window to open and no web service. The owner uses it on a low-power
laptop and may give it to one colleague. It is not sold, but the output images
usually go to other parties (clients), so every model and library must allow
commercial use of outputs.

The main pain it solves: cheap online tools crop **shemagh (ghutra) and jackets
that stand out from the body**, because they use human-body/portrait models.
This tool must keep the whole subject — person plus everything they wear.

## Goals

- Right-click an image → "إزالة الخلفية" submenu → pick a level → a transparent
  PNG appears next to the original. No window opens during normal use.
- Output at the **original full resolution**; never downscale the result.
- Fully offline; no account, subscription, or upload.
- Four levels (owner's choice of names, in this order in the menu):
  1. **أشخاص / منتجات** (accurate, default) — general salient-object model
     (keeps shemagh/jacket), edges refined at full resolution.
  2. **دقة قصوى (شماغ، شعر، حواف)** (max) — as accurate, plus test-time
     augmentation and edge colour decontamination; slower.
  3. **شعار / QR / ملصق** (logo) — non-AI colour keying of a uniform background;
     crisp edges; QR codes must stay scannable.
  4. **سريع** (fast) — lightweight model, for simple images.
- Works on: AMD Ryzen 7 5700U, 8 GB RAM (7.36 usable), Radeon integrated GPU, no
  NVIDIA. Must not exhaust RAM.

## Non-goals

- No manual brush/touch-up editor (may come later).
- No HEIC/RAW input. No video. No batch folder watcher.
- No installer wizard; a zip + one install command is enough.
- No Windows 11 top-level (modern) context menu entry in v1; the entry lives
  under "Show more options" (Shift+F10). May be added later.

## Anti-goals (failure even if it "works")

- Cropping off shemagh tails, jacket edges, or hair.
- Any loss of resolution or visible quality versus the original.
- A QR code that no longer scans after processing.
- Freezing the laptop (e.g. many model copies loaded when many files are selected).
- Overwriting or modifying the original file.
- Using a model whose licence forbids commercial use of outputs (e.g. BRIA
  RMBG-1.4/2.0 — CC BY-NC).

## Constraints

- Models: BiRefNet (MIT). `BiRefNet-general` for accurate/max, `BiRefNet-general
  lite` (Swin-T) for fast. Run via ONNX Runtime. Not the portrait variant.
- Runtime: ONNX Runtime with DirectML (uses the Radeon iGPU) when it works,
  automatic fallback to CPU.
- Process starts on demand and exits when done; no resident background service.
- Unicode (Arabic) file and folder names must work.

## Approaches considered

1. **Python app packaged with PyInstaller + classic registry context menu**
   (chosen). Best image-processing ecosystem → fastest route to top quality;
   easy to tune. Costs: ~1.5 GB with models, ~2–3 s start-up, entry sits under
   "Show more options" on Windows 11.
2. **Native C# app** — lighter, faster start, can join the Windows 11 top-level
   menu; but much more work and edge-refinement code written from scratch.
3. **Wire existing `rembg` CLI to the menu** — least work, but no logo/QR mode,
   no full-resolution edge refinement, needs Python on the colleague's PC.

The owner picked approach 1 because quality is the priority and start-up time
is negligible next to processing time.

## Decided by the owner

- Local only; levels of isolation; the four levels above with "fast" added as
  the fourth; Python approach; right-click is the primary entry point.

## Builder's calls (marked so the owner can check)

- Output file name `<name>_nobg.png` beside the original; `<name>_nobg (2).png`
  etc. if taken.
- Completion/failure feedback by Windows toast notification; log file in
  `%LOCALAPPDATA%\BgRemover\log.txt`.
- Multi-selection: each Explorer invocation enqueues; one worker processes jobs
  one at a time (only one model copy in RAM).
- Logo mode falls back to the accurate AI level when the background is not a
  single uniform colour.
- Dragging images onto `BgRemover.exe` uses the accurate level.
- Distribution: a zip with `BgRemover.exe`, its files, and `models\`; install
  with `BgRemover.exe --install` (current user, no admin).
