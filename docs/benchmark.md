# Benchmark and tuning

## Memory fix (the big one)

The rembg BiRefNet ONNX exports implement every deformable convolution as an unrolled
gather. At the fixed 1024×1024 input this keeps several ~800 MB tensors alive at once:

| Model (CPU, arena off) | Peak RAM | Inference |
|---|---|---|
| BiRefNet-general, rembg export | 7.85 GB | 36 s |
| BiRefNet-general, `-dc` (native DeformConv) | **3.8 GB** | **25 s** |
| BiRefNet-lite, rembg export | 6.6 GB | 19 s |
| BiRefNet-lite, `-dc` | 2.0 GB | 8.4 s |
| IS-Net general-use | 0.73 GB | 1.7 s |

`scripts/fix_deformconv.py` rewrites the 20 deformable blocks into ONNX `DeformConv`
(opset 19). `test_converted_model_matches_original` checks that the output is unchanged
(max |Δ| < 0.002). Turning the ORT CPU memory arena off saves a further 0.7 GB
(4.46 → 3.8 GB) for ~10% speed.

Consequences:
- accurate / max use `BiRefNet-general-epoch_244-dc.onnx`;
- fast uses IS-Net (0.9 GB, ~2 s) instead of BiRefNet-lite;
- only one model is kept in RAM at a time.

## Container run (4 vCPU, CPU only, 2 inference threads; synthetic images)

| image | MP | level | seconds | peak RAM (MB) | note |
|---|---|---|---|---|---|
| photo_12mp | 12.0 | accurate | 27.8 | 4195 | |
| photo_24mp | 24.0 | accurate | 28.6 | 4246 | |
| photo_12mp | 12.0 | max | 57.3 | 4052 | |
| photo_24mp | 24.0 | max | 70.2 | 4215 | |
| logo | 1.9 | logo | 0.4 | 278 | |
| qr | 0.1 | logo | 0.1 | — | QR area kept opaque |
| photo_12mp | 12.0 | logo | 35.5 | 4318 | not uniform → used accurate |
| photo_12mp | 12.0 | fast | 2.2 | 906 | |
| photo_24mp | 24.0 | fast | 2.9 | 980 | |

Peak RAM includes the loaded model (~1.8 GB for BiRefNet). Max runs the model twice
(flip test-time augmentation), so it takes about twice as long as accurate.

Visual check of these outputs:
- a "head" shape sticking out beyond the body is kept at every AI level;
- the hole of the "O" is transparent in the logo;
- the QR keeps its quiet zone.

## DirectML

Not used: `onnxruntime-directml` (latest 1.24.4) has no `DeformConv` kernel, so the
low-memory BiRefNet fails to load with it (found by the Windows CI portable test). The app
ships plain `onnxruntime` (CPU) on Windows.

## On the owner's laptop (Ryzen 7 5700U, 8 GB) — TO DO

```bash
python scripts/fetch_models.py
python scripts/benchmark.py --images <folder with your photos> --out <output folder>
python scripts/benchmark.py --images <same folder> --out <output folder 2> --dml
```

Use real photos: shemagh/jacket portraits, one ~12 MP and one ~24 MP, a logo, and a QR.

Gates:

| level | photo | max time | max peak RAM |
|---|---|---|---|
| accurate | 12 MP | 20 s | 4 GB |
| max | 24 MP | 90 s | 5 GB |
| fast | any | 5 s | — |

- The app uses CPU by default. Switch a model to DirectML only if the `--dml` run is faster, its peak RAM is no higher (the Radeon iGPU's memory is system RAM), and its masks match the CPU run. To switch, put `"DmlExecutionProvider"` first in that model's `PROVIDER_PREFERENCE` in `src/bgremover/modes.py`.
- If max fails on RAM for 24 MP, lower `estimate_foreground(tile=...)` to 1024.

Visual review by the owner:
- shemagh tails and jacket edges are kept;
- no background-colour fringe on hair in max;
- the QR scans from a phone when placed on a dark background.

Record the results here.

## Acceptance on the laptop — TO DO

Build: `powershell -ExecutionPolicy Bypass -File packaging\build.ps1` → `dist\BgRemover.zip`.

- [ ] `BgRemover.exe --install` → right-click a .jpg (Shift+F10 on Windows 11) shows "إزالة الخلفية" with the 4 levels in order
- [ ] each level writes `<name>_nobg.png` at the original size, with start + finish toasts, no window
- [ ] works in a folder with an Arabic name
- [ ] select 10 photos → أشخاص / منتجات: all 10 outputs; Task Manager shows one BgRemover using significant RAM
- [ ] running again gives `_nobg (2).png`; the original is unchanged
- [ ] a .txt renamed to .jpg → failure toast, reason in the log
- [ ] `--uninstall` removes the menu

Already verified on GitHub's Windows runner (CI): registry install/uninstall, exe build,
logo level on an Arabic file name.
