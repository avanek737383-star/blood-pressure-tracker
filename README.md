# blood-pressure-tracker

Private backup of the Blood Pressure Tracker app on the Mac
(`~/Documents/AI Projects/BloodPressureTracker`). Reads blood-pressure
monitor LCD photos with on-device OCR and logs the readings through a
local web UI (port 8421).

## Files

- `server.py` — the local web service and readings store
- `lcd_ocr.py` — the LCD-reading OCR pipeline
- `ocr_helper.swift` — the Vision-framework OCR helper source
- `static/index.html` — the web UI
- `scripts/` — helper scripts (portfolio stats sync)
- `tests/` — OCR and rotation-fallback tests

## NOT in this repo (by design)

- `data/` — the actual blood-pressure readings (personal health data);
  they live only on the Mac.
- `ocr_helper` — the compiled OCR helper binary (the snapshot push is
  text-only); its Swift source is included.
- Favicon/icon images — binary artifacts.
- `*.bak-*` — dated backup copies of the code files.

## Audit note

All files were scanned for embedded credentials before pushing
(Dec 5, 2026): none found — the app is local-only and uses no API keys
or tokens. The live folder on the Mac remains the source of truth; this
repo is a safety copy, not a deploy source.
