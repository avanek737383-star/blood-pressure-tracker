# blood-pressure-tracker

Blood Pressure Tracker — always-available on Dan PC since December 22,
2026 (offshored from the Mac; the Mac copy is the untouched rollback).
Reads blood-pressure monitor LCD photos with on-device OCR and logs
the readings through a local web UI.

- Live (tailnet-only): https://fedora.taile72a68.ts.net:8521/
- Service: systemd user unit `blood-pressure-tracker.service`
  (linger on, auto-restart; no start/stop controls by design)
- Server: `server.py` on 127.0.0.1:8521 behind Tailscale Serve
- Page order (Dec 23, 2026, v1.1.2): picture upload (Add New Reading)
  at the top, then Review & Confirm, then Last Reading + summary stats,
  then the historical trend graph, with the History Log last. The DOM
  itself is in that order at every width (desktop shows upload/review
  side by side). Guarded by `tests/test_layout_order.py`.
- v1.1.6 (Dec 27, 2026): Aero app-ification — no in-app name header,
  full-width grid (upload/review side by side down to 860px), header is
  now a compact toolbar: VRAM graph stretching beside a narrow Print
  button, one row on phones too (the old same-size Print card wasted a
  full phone card). Auto light/dark kept; readings data untouched.
- v1.1.5 (Dec 24, 2026): VRAM graph history persists to disk and restores across service restarts (same fix as Scam Defense Dashboard v0.3.7), so coming back shows the full hour instead of a reset snippet.
- v1.1.4 (Dec 24, 2026): header now carries the Scam Defense Dashboard VRAM graph pattern
  beside a same-size Print box (large print emoji + "Print",
  doctor-friendly print/PDF view); Export CSV button removed (server-side 60-minute
  history at `/api/gpu`, sampled every 5s: nvidia-smi, Ollama model
  loaded/unloaded with unload countdown, FAH state) so the 5-minute
  model load/unload is visible. Add New Reading dropzone fills the
  whole card; after a drop the image + status replace it, a persistent
  "Done reading" indicator stays, thumbnail + Clear uploaded image sit
  on the heading line, and Clear/Save restore the full dropzone.

## OCR pipeline (Dan)

- `ocr_helper.py` — OCR helper with the same CLI/JSON contract as the
  old macOS Vision helper (`ocr_helper.swift`, kept for provenance).
  RapidOCR (PaddleOCR models via ONNX, `.venv` Python 3.13) reads the
  SYS/DIA/PULSE labels and digits; Tesseract is a label-only fallback.
  v1.1.3 (Dec 24, 2026): label-free multi-scale RapidOCR vote --
  full-frame 2000px (never shrink to 1600px: that read nothing on a
  blurry 142/81/61 photo), autocontrast center/wide crops upscaled
  to ~1200px, rows assigned top/middle/bottom to SYS/DIA/PULSE,
  pulse sanity 40-120. Tesseract/rotation fallbacks are deadline-
  bounded and skipped when the vote completes. UI shows centered
  truthful progress (% capped at 90 until the server answers,
  100% only on completion) with elapsed seconds.
  Images are EXIF-transposed for OCR, then boxes are mapped back to
  raw-pixel coordinates. HEIC is decoded with `heif-convert`
  (applies rotation, preserves EXIF) instead of macOS `sips`.
- `lcd_ocr.py` — 7-segment LCD decoder (pure PIL) anchored on the OCR
  label positions, with a framing-grid vote; it overrides any field
  it can decode itself.
- Locked form: detected SYS/DIA/PULSE fields are non-editable in the
  UI; missed fields unlock for manual entry. Accuracy was re-proven
  Dec 22, 2026 against all 17 archived monitor photos, compared with
  the Mac Vision pipeline on the same photos (several archived photos
  do not match their record's values on either engine — duplicate /
  reused photos — so engine-vs-engine agreement is the honest bar).

## Files

- `server.py` — the local web service and readings store
- `lcd_ocr.py` — the LCD-reading OCR pipeline
- `ocr_helper.py` — Dan OCR helper (RapidOCR + Tesseract fallback)
- `ocr_helper.swift` — the former macOS Vision helper source
- `requirements-ocr.txt` — pinned `.venv` OCR dependencies
- `static/index.html` — the web UI
- `scripts/` — helper scripts (portfolio stats sync)
- `tests/` — OCR, rotation-fallback, and layout-order tests

## NOT in this repo (by design)

- `data/` — the actual blood-pressure readings and monitor photos
  (personal health data); canonical copy lives on Dan, rollback on
  the Mac. Never commit it.
- `.venv/` — the RapidOCR Python 3.13 environment (rebuild from
  `requirements-ocr.txt`).
- `ocr_helper` — the compiled macOS OCR helper binary.
- Favicon/icon images — binary artifacts.
- `*.bak-*` — dated backup copies of the code files.

## Audit note

All files were scanned for embedded credentials before pushing
(Dec 5, 2026): none found — the app is local-only and uses no API keys
or tokens.
