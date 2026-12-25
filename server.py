#!/usr/bin/env python3
"""
Blood Pressure Tracker - Local Server (Dan PC, always-available)
Local HTTP server providing:
- Photo drag-and-drop & Tesseract OCR (ocr_helper.py) + 7-segment
  LCD decoding (lcd_ocr.py); formerly Apple Vision on the Mac
- EXIF capture timestamp extraction
- Persistent JSON record storage in data/ beside this file
  (canonical home on Dan since Dec 22, 2026; Mac copy is rollback)
- CSV export
- Web UI serving (tailnet-only via Tailscale Serve :8521)
"""

import os
import sys
import ssl
import json
import uuid
import re
import csv
import io
import mimetypes
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

try:
    from lcd_ocr import extract_7seg_readings, extract_row_vision_fallbacks
    from lcd_ocr import _detect_label_row, _find_label
except ImportError:
    extract_7seg_readings = None
    extract_row_vision_fallbacks = None
    _detect_label_row = None
    _find_label = None

CERT_FILE = os.path.expanduser("~/.mkcert/localhost.pem")
KEY_FILE = os.path.expanduser("~/.mkcert/localhost-key.pem")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PHOTOS_DIR = os.path.join(DATA_DIR, "photos")
RECORDS_FILE = os.path.join(DATA_DIR, "records.json")
_OCR_PY = os.path.join(BASE_DIR, "ocr_helper.py")
OCR_BIN = _OCR_PY if os.path.exists(_OCR_PY) else os.path.join(BASE_DIR, "ocr_helper")


def _ocr_cmd(image_path):
    if OCR_BIN.endswith(".py"):
        venv_py = os.path.join(BASE_DIR, ".venv", "bin", "python")
        return [venv_py if os.path.exists(venv_py) else sys.executable,
                OCR_BIN, image_path]
    return [OCR_BIN, image_path]


def _convert_image(src, dst):
    """HEIC/HEIF -> JPEG/PNG. heif-convert on Dan (applies rotation,
    preserves EXIF); sips was the Mac equivalent. Returns True on success."""
    for cmd in (["heif-convert", "-q", "95", src, dst],
                ["sips", "-s", "format",
                 "png" if dst.lower().endswith(".png") else "jpeg",
                 src, "--out", dst]):
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=60)
            if proc.returncode == 0 and os.path.exists(dst) \
                    and os.path.getsize(dst) > 0:
                return True
        except Exception:
            continue
    return False

os.makedirs(PHOTOS_DIR, exist_ok=True)
if not os.path.exists(RECORDS_FILE):
    with open(RECORDS_FILE, "w", encoding="utf-8") as f:
        json.dump([], f)

def _version():
    try:
        with open(os.path.join(BASE_DIR, "VERSION"), encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return "unknown"


def get_records():
    try:
        with open(RECORDS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def save_records(records):
    # Atomic write to avoid corruption
    tmp_file = RECORDS_FILE + ".tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    os.replace(tmp_file, RECORDS_FILE)

def calculate_stage(systolic, diastolic):
    """
    American Heart Association (AHA) blood pressure categories:
    - Normal: < 120 and < 80
    - Elevated: 120-129 and < 80
    - High Blood Pressure (Stage 1): 130-139 or 80-89
    - High Blood Pressure (Stage 2): >= 140 or >= 90
    - Hypertensive Crisis: > 180 and/or > 120
    """
    if systolic is None or diastolic is None:
        return {"code": "unknown", "label": "Unknown", "color": "#64748b"}
    
    if systolic > 180 or diastolic > 120:
        return {"code": "crisis", "label": "Hypertensive Crisis", "color": "#dc2626"}
    elif systolic >= 140 or diastolic >= 90:
        return {"code": "stage2", "label": "Stage 2 Hypertension", "color": "#ea580c"}
    elif (130 <= systolic <= 139) or (80 <= diastolic <= 89):
        return {"code": "stage1", "label": "Stage 1 Hypertension", "color": "#eab308"}
    elif (120 <= systolic <= 129) and diastolic < 80:
        return {"code": "elevated", "label": "Elevated", "color": "#3b82f6"}
    elif systolic < 120 and diastolic < 80:
        return {"code": "normal", "label": "Normal", "color": "#16a34a"}
    else:
        return {"code": "normal", "label": "Normal", "color": "#16a34a"}

def parse_ocr_output(ocr_json):
    """
    Parses OCR lines and bounding boxes to identify Systolic, Diastolic, and Pulse.
    """
    lines = ocr_json.get("lines", [])
    observations = ocr_json.get("observations", [])
    raw_text = " ".join(lines)
    
    systolic = None
    diastolic = None
    pulse = None
    
    # 1. Regex pattern matching on raw text (e.g., "SYS 128 DIA 82 PUL 65" or "128/82")
    slash_match = re.search(r'\b(1\d\d|[7-9]\d)\s*/\s*([4-9]\d|1[0-3]\d)\b', raw_text)
    if slash_match:
        systolic = int(slash_match.group(1))
        diastolic = int(slash_match.group(2))
    
    sys_match = re.search(r'\bSYS(?:TOLIC)?[\s.:=-]*(\d{2,3})\b', raw_text, re.IGNORECASE)
    if sys_match:
        val = int(sys_match.group(1))
        if 70 <= val <= 260:
            systolic = val
            
    dia_match = re.search(r'\bDIA(?:STOLIC)?[\s.:=-]*(\d{2,3})\b', raw_text, re.IGNORECASE)
    if dia_match:
        val = int(dia_match.group(1))
        if 40 <= val <= 160:
            diastolic = val
            
    pul_match = re.search(r'\b(?:PUL(?:SE)?|HR|BPM)[\s.:=-]*(\d{2,3})\b', raw_text, re.IGNORECASE)
    if pul_match:
        val = int(pul_match.group(1))
        if 40 <= val <= 120:
            pulse = val
            
    # 2. Positional fallback:
    # If not all values matched, examine individual numeric observations sorted vertically
    # Note: in Vision bounding boxes, y=1.0 is TOP of image, y=0.0 is BOTTOM.
    # Therefore, higher y means higher up on the screen!
    if systolic is None or diastolic is None or pulse is None:
        numeric_obs = []
        for obs in observations:
            txt = obs.get("text", "").strip()
            # Clean non-digits
            digits = re.sub(r'[^\d]', '', txt)
            if digits and len(digits) in (2, 3):
                num = int(digits)
                numeric_obs.append({
                    "num": num,
                    "y": obs.get("y", 0.0),
                    "height": obs.get("height", 0.0),
                    "confidence": obs.get("confidence", 0.0)
                })
        
        # Sort descending by Y (from topmost element down to bottommost)
        numeric_obs.sort(key=lambda item: item["y"], reverse=True)
        
        # Filter plausible candidates (distinct numbers)
        candidates = []
        for item in numeric_obs:
            n = item["num"]
            # Avoid duplicate identical readouts close in y
            if not candidates or candidates[-1]["num"] != n:
                candidates.append(item)
                
        if len(candidates) >= 3:
            # Usually topmost = SYS, middle = DIA, bottom = PULSE
            c0, c1, c2 = candidates[0]["num"], candidates[1]["num"], candidates[2]["num"]
            if systolic is None and (70 <= c0 <= 260):
                systolic = c0
            if diastolic is None and (40 <= c1 <= 150):
                diastolic = c1
            if pulse is None and (40 <= c2 <= 120):
                pulse = c2
        elif len(candidates) == 2:
            c0, c1 = candidates[0]["num"], candidates[1]["num"]
            if systolic is None and (70 <= c0 <= 260):
                systolic = c0
            if diastolic is None and (40 <= c1 <= 150):
                diastolic = c1

    return {
        "systolic": systolic,
        "diastolic": diastolic,
        "pulse": pulse,
        "raw_lines": lines
    }


def apply_ocr_fallbacks(parsed, ocr_output, image_path):
    # Label-free RapidOCR multi-scale vote (Dec 24, 2026): fills only
    # fields the primary parse missed; label-anchored 7-segment
    # decoding below still overrides where it can decode.
    vote = (ocr_output or {}).get("reading") or {}
    if all(vote.get(k) is not None for k in ("systolic", "diastolic", "pulse")):
        # Complete multi-pass vote outranks the positional parse,
        # which can slot duplicate/garbled groups into wrong fields.
        parsed.update(vote)
    else:
        for key in ("systolic", "diastolic", "pulse"):
            if parsed.get(key) is None and vote.get(key) is not None:
                parsed[key] = vote[key]
    if extract_row_vision_fallbacks is not None:
        try:
            row_vals = extract_row_vision_fallbacks(ocr_output)
            for key in ("systolic", "diastolic", "pulse"):
                if row_vals.get(key) is not None:
                    parsed[key] = row_vals[key]
        except Exception as ex:
            print(f"Row Vision fallback error: {ex}", file=sys.stderr)

    if extract_7seg_readings is not None:
        try:
            lcd_vals = extract_7seg_readings(image_path, ocr_output, OCR_BIN)
            for key in ("systolic", "diastolic", "pulse"):
                if lcd_vals.get(key) is not None:
                    parsed[key] = lcd_vals[key]
        except Exception as ex:
            print(f"7-seg OCR error: {ex}", file=sys.stderr)


def _ocr_downscaled_temp(image_path, max_dim):
    """Temp JPEG copy capped at max_dim, or None if the image is already
    small enough (or cannot be converted). Vision coordinates are
    normalized, so downstream geometry is unaffected; EXIF is carried
    over so the capture timestamp still extracts."""
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        try:
            from PIL import Image

            img = Image.open(image_path)
            if max(img.size) <= max_dim:
                os.remove(tmp_path)
                return None
            exif = img.info.get("exif")
            img = img.convert("RGB")
            img.thumbnail((max_dim, max_dim))
            if exif:
                img.save(tmp_path, "JPEG", quality=92, exif=exif)
            else:
                img.save(tmp_path, "JPEG", quality=92)
            return tmp_path
        except Exception:
            pass
        # PIL cannot read HEIC/HEIF -- heif-convert can (Dan), and
        # preserves EXIF; downscale the decoded JPEG with PIL.
        fd2, conv_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd2)
        try:
            if _convert_image(image_path, conv_path):
                img = Image.open(conv_path)
                exif = img.info.get("exif")
                img = img.convert("RGB")
                if max(img.size) <= max_dim and not exif:
                    os.replace(conv_path, tmp_path)
                    return tmp_path
                img.thumbnail((max_dim, max_dim))
                if exif:
                    img.save(tmp_path, "JPEG", quality=92, exif=exif)
                else:
                    img.save(tmp_path, "JPEG", quality=92)
                return tmp_path
        finally:
            if os.path.exists(conv_path):
                os.remove(conv_path)
    except Exception:
        pass
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return None


def run_ocr_helper(image_path):
    """Run the OCR helper (Tesseract on Dan) on an image; returns its JSON dict or {}.

    Full-resolution photos are downscaled to 2000px first: on Dec 12, 2026
    Vision on the raw 12MP HEIC and JPEG both blew the 30s timeout while
    the Mac was busy (UTM + Demucs), leaving the UI spinning. The same
    photo OCRs in under a second at 2000px. A timeout retries once at
    1200px before giving up."""
    if not os.path.exists(OCR_BIN):
        return {}
    for max_dim in (2000, 1200):
        tmp_path = _ocr_downscaled_temp(image_path, max_dim)
        try:
            proc = subprocess.run(
                _ocr_cmd(tmp_path or image_path),
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode == 0:
                return json.loads(proc.stdout)
            print(f"OCR stderr: {proc.stderr}", file=sys.stderr)
            return {}
        except subprocess.TimeoutExpired:
            print(
                f"OCR timed out at {max_dim}px cap; "
                + ("retrying smaller" if max_dim == 2000 else "giving up"),
                file=sys.stderr,
            )
            continue
        except Exception as ex:
            print(f"OCR error: {ex}", file=sys.stderr)
            return {}
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    return {}


def run_ocr_pipeline(image_path, ocr_output):
    """Full single-orientation analysis: Vision parse + row/7-seg fallbacks."""
    parsed = parse_ocr_output(ocr_output)
    apply_ocr_fallbacks(parsed, ocr_output, image_path)
    return parsed


def score_reading(parsed):
    """Rank a candidate reading: completeness first, then plausibility.
    A complete, physiologically plausible SYS/DIA pair (in sane ranges,
    SYS above DIA by a real pulse pressure) outranks partial or garbled ones."""
    s = parsed.get("systolic")
    d = parsed.get("diastolic")
    p = parsed.get("pulse")
    score = 0
    if s is not None:
        score += 3
    if d is not None:
        score += 3
    if p is not None:
        score += 1
    if (
        s is not None and d is not None
        and 60 <= s <= 260 and 30 <= d <= 180
        and s > d and (s - d) >= 10
        and (p is None or 40 <= p <= 120)
    ):
        score += 4
    elif s is not None and d is not None:
        # Complete but physiologically implausible (e.g. DIA duplicated
        # from SYS, Dec 12, 2026: 143/143/75) is a garbled read, not a
        # reading -- it must not outrank a correct partial (143/-/63)
        # just for having all three fields filled.
        score = 1 if p is not None else 0
    return score


def reading_is_acceptable(parsed):
    """True when SYS/DIA are both present and physiologically plausible.
    A pair like 99/96 (pulse pressure of 3) is a garbled read, not a reading."""
    s = parsed.get("systolic")
    d = parsed.get("diastolic")
    if s is None or d is None:
        return False
    if not (60 <= s <= 260 and 30 <= d <= 180):
        return False
    if s <= d or (s - d) < 10:
        return False
    return True


def sanitize_reading(parsed):
    """Final guard on the assembled reading: a DIA that fails sanity checks
    (outside 30–180, or at/above SYS — e.g. a positional fallback slotting
    the SYS digits into the DIA field) is a garbled read, not a reading.
    Clear it so the UI leaves DIA open as a missed, editable field instead
    of locking it in and misclassifying the reading's stage."""
    # Pulse sanity (Dec 24, 2026): a SYS value slotted into PULSE
    # (142 bpm) is a row-assignment garble, not a pulse. Resting
    # monitor pulses outside 40-120 are refused, field left open.
    pulse = parsed.get("pulse")
    if pulse is not None and not (40 <= pulse <= 120):
        parsed["pulse"] = None
    d = parsed.get("diastolic")
    if d is None:
        return parsed
    s = parsed.get("systolic")
    if not (30 <= d <= 180) or (s is not None and d >= s):
        parsed["diastolic"] = None
    return parsed


def _load_image_for_rotation(image_path):
    """Load an image with PIL for rotation (EXIF-transposed upright,
    matching ocr_helper.py coordinates). PIL cannot read HEIC/HEIF, so
    decode with heif-convert first (same approach as lcd_ocr)."""
    from PIL import Image, ImageOps

    try:
        img = Image.open(image_path)
        img.load()
        if max(img.size) > 2000:
            img.thumbnail((2000, 2000))
        return img
    except Exception:
        pass
    fd, tmp_png = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        if _convert_image(image_path, tmp_png):
            img = Image.open(tmp_png)
            img.load()
            if max(img.size) > 2000:
                img.thumbnail((2000, 2000))
            return img
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_png):
            os.remove(tmp_png)
    return None


def _parse_display_crop(crop_ocr, label_xs=None, crop_x0=0.0, crop_w=1.0):
    """Assign the numeric groups in a tight display crop to SYS/DIA/PULSE.
    Stray single digits (memory indicators etc.) are dropped. When the
    label positions are known, each group is matched to the nearest label
    column — on this monitor each value sits a consistent small offset to
    the right of its label's left edge, which stays reliable even when one
    value is missing. Without label positions, groups are matched to the
    readings left-to-right, the order the labels are printed.
    (Vision's line boxes on LCD digits are too bloated for row/baseline
    reasoning, so only x positions are used.)"""
    groups = []
    for obs in crop_ocr.get("observations", []):
        digits = re.sub(r"[^\d]", "", obs.get("text", ""))
        if not digits or not 2 <= len(digits) <= 3:
            continue
        groups.append({
            "digits": digits,
            "x": float(obs.get("x", 0.0)),
            "fx": crop_x0 + float(obs.get("x", 0.0)) * crop_w,
        })
    if len(groups) < 2:
        return {}

    ranges = {"systolic": (60, 260), "diastolic": (30, 180), "pulse": (40, 120)}
    keys = ("systolic", "diastolic", "pulse")
    assigned = {}

    if label_xs and len(label_xs) == 3:
        if len(groups) > 3:
            groups.sort(key=lambda g: min(abs(g["fx"] - lx) for lx in label_xs))
            groups = groups[:3]
        pairs = []
        for gi, g in enumerate(groups):
            for ki, lx in enumerate(label_xs):
                pairs.append((abs(g["fx"] - lx), gi, ki))
        pairs.sort()
        used_g, used_k = set(), set()
        for _dist, gi, ki in pairs:
            if gi in used_g or ki in used_k:
                continue
            used_g.add(gi)
            used_k.add(ki)
            assigned[keys[ki]] = groups[gi]
    else:
        groups.sort(key=lambda g: g["x"])
        if len(groups) > 3:
            return {}
        for key, g in zip(keys, groups):
            assigned[key] = g

    out = {}
    for key, g in assigned.items():
        lo, hi = ranges[key]
        v = int(g["digits"])
        if lo <= v <= hi:
            out[key] = v
    return out


def _display_crop_candidate(rot_img, rot_ocr, deadline=None):
    """Second decode route for a rotated photo: crop the LCD display region
    (anchored on the SYS/DIA/PULSE label row Vision found in the rotated
    image) and OCR the crop up close. Vision misses this monitor's
    low-contrast digits at full-frame size but reads them in a tight crop.
    Returns the best-scoring readings dict found, or {}."""
    if _find_label is None or _detect_label_row is None:
        return {}
    from PIL import Image

    observations = rot_ocr.get("observations", [])
    det = _detect_label_row(
        _find_label(observations, "SYS"),
        _find_label(observations, "DIA"),
        _find_label(observations, "PUL"),
    )
    if not det:
        return {}
    boxes, _direction = det
    mean_h = sum(b["height"] for b in boxes) / 3.0
    row_x0 = min(b["x"] for b in boxes)
    row_right = max(b["x"] + 2.2 * b["height"] for b in boxes)
    row_top = min(1.0 - (b["y"] + b["height"]) for b in boxes)

    w, h = rot_img.size
    # Vision is right at its detection threshold on this LCD: slightly
    # different framings read different digits correctly, so try a small
    # grid of crops (plus upscaled passes at the most reliable framing)
    # and assemble the best reading from all of them.
    # Dan: 6 framings, not 14 -- each framing is a fresh OCR helper
    # process (~2-3s under load), and the middle framing was the
    # reliable one on the Mac.
    variants = [(6.1, 0.055, False, 1), (6.1, 0.055, True, 1),
                (5.6, 0.03, False, 1), (6.6, 0.055, False, 1),
                (6.1, 0.055, False, 2), (6.1, 0.055, True, 2)]

    candidates = []
    best, best_score = {}, 0
    for dh_mult, rpad, enhance, scale in variants:
        if deadline is not None and __import__("time").time() > deadline:
            break
        x0 = int(max(0.0, row_x0 - 0.05) * w)
        x1 = int(min(1.0, row_right + rpad) * w)
        y1 = int(max(0.0, row_top - 0.005) * h)
        y0 = int(max(0.0, row_top - 0.005 - dh_mult * mean_h) * h)
        if x1 <= x0 + 20 or y1 <= y0 + 20:
            continue
        crop = rot_img.crop((x0, y0, x1, y1)).convert("L")
        if enhance:
            from PIL import ImageOps

            crop = ImageOps.autocontrast(crop, cutoff=1)
        if scale != 1:
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            crop.convert("RGB").save(tmp_path)
            cand = _parse_display_crop(
                run_ocr_helper(tmp_path),
                label_xs=[b["x"] for b in boxes],
                crop_x0=x0 / w,
                crop_w=(x1 - x0) / w,
            )
        except Exception as ex:
            print(f"Display-crop pass error: {ex}", file=sys.stderr)
            cand = {}
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
        if cand:
            candidates.append(cand)
            sc = score_reading(cand)
            if sc > best_score:
                best, best_score = cand, sc
            if reading_is_acceptable(best) and best.get("pulse") is not None:
                return best

    # No single framing read everything: assemble field-by-field from the
    # candidates (all are reads of the same display region), best first.
    if candidates:
        assembled = dict(best)
        by_score = sorted(candidates, key=score_reading, reverse=True)
        for key in ("systolic", "diastolic", "pulse"):
            if assembled.get(key) is None:
                for cand in by_score:
                    if cand.get(key) is not None:
                        assembled[key] = cand[key]
                        break
        if score_reading(assembled) > best_score:
            best = assembled
    return best


def apply_rotation_fallback(parsed, image_path, ocr_output=None):
    """Orientation-robust retry: when the primary pass is incomplete (any of
    SYS/DIA/pulse missing) or implausible (e.g. DIA >= SYS, near-zero pulse
    pressure, out-of-range values) — the signature of an upside-down or
    sideways monitor photo, whose inverted 7-segment digits Vision misreads —
    re-run the full pipeline on the photo rotated 180, then 90, then 270
    degrees, and keep the best-scoring result."""
    if reading_is_acceptable(parsed) and parsed.get("pulse") is not None:
        return parsed
    if ocr_output:
        # Labels found upright => the photo is not rotated; an
        # incomplete read here is glare/framing, and three rotated
        # re-analyses (Dec 22, 2026: ~40s on Dan) cannot fix it.
        texts = [o.get("text", "").upper()
                 for o in ocr_output.get("observations", [])]
        labels = sum(any(t.startswith(p) for t in texts)
                     for p in ("SYS", "DIA", "PUL"))
        if labels >= 3 or (labels >= 2 and reading_is_acceptable(parsed)):
            return parsed

    try:
        img = _load_image_for_rotation(image_path)
    except Exception as ex:
        print(f"Rotation fallback unavailable: {ex}", file=sys.stderr)
        return parsed
    if img is None:
        return parsed

    best = parsed
    best_score = score_reading(parsed)
    # Bounded effort: rotated re-analysis is a fallback, not a hang.
    # (Dec 22, 2026 Dan: unbounded rotation + display-crop passes ran
    # minutes under load; the Mac worst case was ~43s.)
    import time as _time
    deadline = _time.time() + 30
    for angle in (180, 90, 270):
        if _time.time() > deadline:
            break
        if reading_is_acceptable(best) and best.get("pulse") is not None:
            break
        tmp_path = None
        try:
            rotated = img.rotate(angle, expand=True).convert("RGB")
            fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            rotated.save(tmp_path, "JPEG", quality=92)
            rot_ocr = run_ocr_helper(tmp_path)
            if not rot_ocr:
                continue
            rot_texts = [o.get("text", "").upper()
                         for o in rot_ocr.get("observations", [])]
            if sum(any(t.startswith(p) for t in rot_texts)
                   for p in ("SYS", "DIA", "PUL")) < 2:
                continue  # not the upright orientation; skip pipeline
            cand = run_ocr_pipeline(tmp_path, rot_ocr)
            if not (reading_is_acceptable(cand) and cand.get("pulse") is not None):
                # Display-crop reads OCR digit groups -- only useful
                # when the helper returns them (Vision did; the Dan
                # Tesseract helper drops numerics on purpose).
                has_digits = any(
                    re.search(r"\d", o.get("text", ""))
                    for o in rot_ocr.get("observations", [])
                )
                crop_cand = (_display_crop_candidate(rotated, rot_ocr, deadline)
                             if has_digits else {})
                if score_reading(crop_cand) > score_reading(cand):
                    cand = crop_cand
            cand_score = score_reading(cand)
            print(
                f"Rotation fallback: {angle}deg pass score {cand_score}",
                file=sys.stderr,
            )
            if cand_score > best_score:
                best, best_score = cand, cand_score
        except Exception as ex:
            print(f"Rotation fallback error ({angle}deg): {ex}", file=sys.stderr)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    if best is not parsed:
        print("Rotation fallback selected a rotated read", file=sys.stderr)
    return best



# --- VRAM graph (Andrew, Dec 24 2026): same persistent 60-minute
# server-side history pattern as the Scam Defense Dashboard, replacing
# the Print for Doctor button in the header so the Llama 5-minute
# load/unload lifecycle is visible here too. Sampling is read-only
# (nvidia-smi, Ollama /api/ps, fahctl state); viewing never loads a model.
GPU_SAMPLE_SECONDS = 5
GPU_HISTORY_MINUTES = 60
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b-instruct-q3_K_M")
_gpu_history = deque(maxlen=GPU_HISTORY_MINUTES * 60 // GPU_SAMPLE_SECONDS)
_gpu_current = None
# Andrew, Dec 24 2026: history must survive service restarts too, not
# just page reloads -- persist the ring buffer to disk (data/ is
# gitignored) and restore it on start, same as the dashboard.
GPU_HISTORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gpu-history.json")

def _restore_gpu_history():
    global _gpu_current
    try:
        with open(GPU_HISTORY_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        cutoff = int(time.time() * 1000) - GPU_HISTORY_MINUTES * 60 * 1000
        for pt in saved if isinstance(saved, list) else []:
            if isinstance(pt, dict) and isinstance(pt.get("t"), (int, float)) and pt["t"] >= cutoff:
                _gpu_history.append(pt)
        _gpu_current = _gpu_history[-1] if _gpu_history else None
    except Exception:
        pass  # first run / unreadable: start fresh, never crash

def _persist_gpu_history():
    try:
        os.makedirs(os.path.dirname(GPU_HISTORY_PATH), exist_ok=True)
        tmp = GPU_HISTORY_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(_gpu_history), f)
        os.replace(tmp, GPU_HISTORY_PATH)
    except Exception:
        pass  # disk hiccup must never break sampling

_restore_gpu_history()
_gpu_lock = threading.Lock()
_gpu_tick = 0
_gpu_last_fah = None

def _parse_nvidia_smi(csv_text):
    parts = [x.strip() for x in str(csv_text or "").strip().split(",")]
    if len(parts) < 5:
        return None
    try:
        used, total = float(parts[1]), float(parts[2])
    except ValueError:
        return None
    if total <= 0:
        return None
    def _num(v):
        try: return float(v)
        except ValueError: return None
    return {"name": parts[0], "usedMiB": used, "totalMiB": total,
            "utilPct": _num(parts[3]), "tempC": _num(parts[4])}

def _sample_gpu():
    global _gpu_current, _gpu_tick, _gpu_last_fah
    gpu, error = None, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
        gpu = _parse_nvidia_smi(out)
        if not gpu: error = "nvidia-smi output not understood"
    except Exception:
        error = "nvidia-smi unavailable"
    model_loaded, model_vram, model_expires = None, None, None
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8"))
        hit = next((m for m in data.get("models", [])
                    if m.get("name") == OLLAMA_MODEL or m.get("model") == OLLAMA_MODEL), None)
        model_loaded = hit is not None
        if hit:
            if isinstance(hit.get("size_vram"), (int, float)):
                model_vram = round(hit["size_vram"] / 1048576)
            model_expires = hit.get("expires_at")
    except Exception:
        pass
    if _gpu_tick % 3 == 0:
        try:
            out = subprocess.run(["fahctl", "state"], capture_output=True, text=True, timeout=10).stdout
            paused = json.loads(out).get("groups", {}).get("", {}).get("config", {}).get("paused")
            _gpu_last_fah = paused if isinstance(paused, bool) else None
        except Exception:
            _gpu_last_fah = None
    _gpu_tick += 1
    point = {"t": int(time.time() * 1000),
             "usedMiB": gpu["usedMiB"] if gpu else None,
             "totalMiB": gpu["totalMiB"] if gpu else None,
             "utilPct": gpu["utilPct"] if gpu else None,
             "tempC": gpu["tempC"] if gpu else None,
             "name": gpu["name"] if gpu else None,
             "modelLoaded": model_loaded, "modelVramMiB": model_vram,
             "modelExpiresAt": model_expires, "fahPaused": _gpu_last_fah,
             "error": error}
    with _gpu_lock:
        _gpu_current = point
        _gpu_history.append(point)
        _persist_gpu_history()
    return point

def _gpu_sampler_loop():
    while True:
        try: _sample_gpu()
        except Exception: pass
        time.sleep(GPU_SAMPLE_SECONDS)

def gpu_snapshot():
    with _gpu_lock:
        return {"available": True, "sampleSeconds": GPU_SAMPLE_SECONDS,
                "historyMinutes": GPU_HISTORY_MINUTES,
                "current": _gpu_current, "history": list(_gpu_history)}

class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self):
        return self.client_address[0]

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == "/" or path == "/index.html":
            self.serve_file(os.path.join(BASE_DIR, "static", "index.html"), "text/html; charset=utf-8")
        elif path in ("/favicon.ico", "/favicon.png", "/apple-touch-icon.png"):
            icon_name = path.lstrip("/")
            icon_path = os.path.join(BASE_DIR, "static", icon_name)
            if os.path.isfile(icon_path):
                ctype = "image/x-icon" if icon_name.endswith(".ico") else "image/png"
                self.serve_file(icon_path, ctype)
            else:
                svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text y=".9em" font-size="90">❤️</text></svg>'
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(svg)))
                self.end_headers()
                self.wfile.write(svg.encode("utf-8"))
        elif path.startswith("/static/"):
            rel_path = path[len("/static/"):]
            safe_path = os.path.normpath(os.path.join(BASE_DIR, "static", rel_path))
            if safe_path.startswith(os.path.join(BASE_DIR, "static")):
                self.serve_file(safe_path)
            else:
                self.send_error(403)
        elif path.startswith("/photos/"):
            filename = os.path.basename(path)
            photo_path = os.path.join(PHOTOS_DIR, filename)
            
            # If requesting a .jpg but only .heic exists, convert it!
            if not os.path.exists(photo_path) and filename.lower().endswith(".jpg"):
                base_name = os.path.splitext(filename)[0]
                heic_candidate = os.path.join(PHOTOS_DIR, base_name + ".heic")
                if os.path.exists(heic_candidate):
                    _convert_image(heic_candidate, photo_path)

            # If requesting .heic directly, convert to jpg and serve as jpeg for browser compatibility
            if os.path.exists(photo_path) and (filename.lower().endswith(".heic") or filename.lower().endswith(".heif")):
                jpg_name = os.path.splitext(filename)[0] + ".jpg"
                jpg_path = os.path.join(PHOTOS_DIR, jpg_name)
                if not os.path.exists(jpg_path):
                    _convert_image(photo_path, jpg_path)
                if os.path.exists(jpg_path):
                    self.serve_file(jpg_path, "image/jpeg")
                    return

            if os.path.exists(photo_path):
                self.serve_file(photo_path)
            else:
                self.send_error(404, "Photo not found")
        elif path == "/healthz":
            self.send_json({
                "ok": True,
                "service": "blood-pressure-tracker",
                "version": _version(),
                "records": len(get_records()),
            })
        elif path == "/api/gpu":
            self.send_json(gpu_snapshot())
        elif path == "/api/records":
            records = get_records()
            # Sort newest first
            records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
            self.send_json(records)
        elif path == "/api/export/csv":
            self.export_csv()
        else:
            self.send_error(404)

    def do_POST(self):
        path = urlparse(self.path).path
        
        if path == "/api/upload":
            self.handle_upload()
        elif path == "/api/gpu":
            self.send_json(gpu_snapshot())
        elif path == "/api/records":
            self.handle_save_record()
        else:
            self.send_error(404)

    def do_DELETE(self):
        path = urlparse(self.path).path
        if path.startswith("/api/records/"):
            rec_id = path.split("/")[-1]
            records = get_records()
            new_records = [r for r in records if str(r.get("id")) != str(rec_id)]
            save_records(new_records)
            self.send_json({"success": True, "deleted": rec_id})
        else:
            self.send_error(404)

    def handle_upload(self):
        try:
            content_type = self.headers.get("Content-Type", "")
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)

            ext = ".jpg"
            file_data = b""

            if "multipart/form-data" in content_type:
                # Parse multipart
                boundary = content_type.split("boundary=")[-1].strip()
                if boundary.startswith('"') and boundary.endswith('"'):
                    boundary = boundary[1:-1]
                parts = body.split(b"--" + boundary.encode())
                for part in parts:
                    if b'filename="' in part:
                        headers_part, data_part = part.split(b"\r\n\r\n", 1)
                        # Remove trailing \r\n
                        data_part = data_part.rstrip(b"\r\n")
                        header_str = headers_part.decode("latin1", errors="ignore")
                        fn_match = re.search(r'filename="([^"]+)"', header_str)
                        if fn_match:
                            orig_fn = fn_match.group(1)
                            _, orig_ext = os.path.splitext(orig_fn)
                            if orig_ext:
                                ext = orig_ext.lower()
                        file_data = data_part
                        break
            elif "application/json" in content_type:
                import base64
                req_data = json.loads(body.decode("utf-8"))
                b64 = req_data.get("image", "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                file_data = base64.b64decode(b64)
                ext = req_data.get("ext", ".jpg")
            else:
                file_data = body

            if not file_data:
                self.send_json({"error": "No file received"}, status=400)
                return

            unique_id = str(uuid.uuid4())[:12]
            safe_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{unique_id}{ext}"
            saved_path = os.path.join(PHOTOS_DIR, safe_filename)

            with open(saved_path, "wb") as f:
                f.write(file_data)

            ocr_image_path = saved_path
            # Run native macOS OCR helper (downscaled first -- see
            # run_ocr_helper; raw 12MP OCR timed out Dec 12, 2026)
            ocr_output = run_ocr_helper(saved_path)

            # If HEIC or HEIF, create a browser-friendly JPEG for Chrome.
            # Only OCR the JPEG too when the HEIC pass produced nothing:
            # running both full pipelines doubled analysis time for no
            # extra information when the first pass already read labels.
            jpeg_ocr_output = None
            if ext in (".heic", ".heif"):
                jpg_filename = f"{os.path.splitext(safe_filename)[0]}.jpg"
                jpg_path = os.path.join(PHOTOS_DIR, jpg_filename)
                _convert_image(saved_path, jpg_path)
                if os.path.exists(jpg_path):
                    safe_filename = jpg_filename
                    saved_path = jpg_path
                    if not ocr_output.get("observations"):
                        jpeg_ocr_output = run_ocr_helper(saved_path) or None

            parsed = run_ocr_pipeline(ocr_image_path, ocr_output)

            if jpeg_ocr_output is not None:
                jpeg_parsed = run_ocr_pipeline(saved_path, jpeg_ocr_output)
                for key in ("systolic", "diastolic", "pulse"):
                    if parsed[key] is None:
                        parsed[key] = jpeg_parsed[key]

            # Guard against positional fallback shifting DIA/PULSE into SYS when SYS was missed
            if (
                parsed["systolic"] is not None
                and parsed["diastolic"] is not None
                and parsed["systolic"] < parsed["diastolic"]
            ):
                parsed["systolic"], parsed["diastolic"] = parsed["diastolic"], parsed["systolic"]

            # Orientation fallback: an incomplete or implausible result is the
            # signature of an upside-down/sideways monitor photo — retry rotated.
            parsed = apply_rotation_fallback(parsed, saved_path, ocr_output)

            # Final guard: never hand the UI a DIA that cannot be real.
            parsed = sanitize_reading(parsed)

            # Timestamp fallback
            extracted_ts = ocr_output.get("timestamp")
            ts_source = ocr_output.get("timestampSource")
            if not extracted_ts:
                extracted_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ts_source = "Current Time"

            stage = calculate_stage(parsed["systolic"], parsed["diastolic"])

            response_payload = {
                "success": True,
                "filename": safe_filename,
                "photo_url": f"/photos/{safe_filename}",
                "timestamp": extracted_ts,
                "timestamp_source": ts_source,
                "systolic": parsed["systolic"],
                "diastolic": parsed["diastolic"],
                "pulse": parsed["pulse"],
                "stage": stage,
                "raw_lines": parsed["raw_lines"],
                "engine": ocr_output.get("engine", "RapidOCR"),
            }
            self.send_json(response_payload)
        except Exception as e:
            self.send_json({"error": str(e)}, status=500)

    def handle_save_record(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            item = json.loads(body.decode("utf-8"))

            # Comments are mandatory (Andrew, Nov 30, 2026): reject before any write
            if not str(item.get("comments") or "").strip():
                self.send_json({"error": "Comments / Notes are required."}, status=400)
                return
            
            # Format/validate record
            rec_id = item.get("id") or str(uuid.uuid4())[:8]
            sys_val = int(item["systolic"]) if item.get("systolic") is not None and str(item["systolic"]).isdigit() else None
            dia_val = int(item["diastolic"]) if item.get("diastolic") is not None and str(item["diastolic"]).isdigit() else None
            pulse_val = int(item["pulse"]) if item.get("pulse") is not None and str(item["pulse"]).isdigit() else None
            
            timestamp = item.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            stage = calculate_stage(sys_val, dia_val)
            
            record = {
                "id": rec_id,
                "timestamp": timestamp,
                "systolic": sys_val,
                "diastolic": dia_val,
                "pulse": pulse_val,
                "stage": stage,
                "comments": item.get("comments", "").strip(),
                "photo_filename": item.get("photo_filename", ""),
                "photo_url": item.get("photo_url", "")
            }
            
            records = get_records()
            def _norm_ts(v):
                return str(v or "").replace("T", " ").strip()[:19]
            if sys_val is not None and dia_val is not None and pulse_val is not None and any(
                r.get("id") != rec_id and r.get("systolic") == sys_val and r.get("diastolic") == dia_val
                and r.get("pulse") == pulse_val and _norm_ts(r.get("timestamp")) == _norm_ts(timestamp)
                for r in records):
                self.send_json({"error": "Listing entry record already present. Please select another image", "duplicate": True}, status=409)
                return
            # If update, replace; else append
            existing_idx = next((i for i, r in enumerate(records) if r.get("id") == rec_id), None)
            if existing_idx is not None:
                records[existing_idx] = record
            else:
                records.append(record)
                
            save_records(records)
            self.send_json({"success": True, "record": record})
        except Exception as e:
            self.send_json({"error": str(e)}, status=500)

    def export_csv(self):
        records = get_records()
        records.sort(key=lambda r: r.get("timestamp", ""))
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Timestamp", "Systolic (mmHg)", "Diastolic (mmHg)", "Pulse (BPM)", "AHA Category", "Comments", "Photo Attached"])
        
        for r in records:
            writer.writerow([
                r.get("timestamp", ""),
                r.get("systolic", ""),
                r.get("diastolic", ""),
                r.get("pulse", ""),
                r.get("stage", {}).get("label", ""),
                r.get("comments", ""),
                "Yes" if r.get("photo_filename") else "No"
            ])
            
        csv_bytes = output.getvalue().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="Blood_Pressure_Log.csv"')
        self.send_header("Content-Length", str(len(csv_bytes)))
        self.end_headers()
        self.wfile.write(csv_bytes)

    def serve_file(self, filepath, content_type=None):
        if not os.path.isfile(filepath):
            self.send_error(404, "File not found")
            return
        if not content_type:
            content_type, _ = mimetypes.guess_type(filepath)
            if not content_type:
                content_type = "application/octet-stream"
        try:
            with open(filepath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                self.send_error(500, str(e))
            except Exception:
                pass

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        # Keep logs clean and handle single-arg error logs safely
        if len(args) >= 2:
            sys.stderr.write(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]} - {args[1]}\n")
        else:
            msg = format % args if args else format
            sys.stderr.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")


class SecureThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, ssl_context=None):
        self.ssl_context = ssl_context
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self):
        # Skip HTTPServer's socket.getfqdn() reverse-DNS lookup (can stall 30s+ on 127.0.0.1)
        ThreadingHTTPServer.allow_reuse_address = True
        import socketserver
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port

    def process_request_thread(self, request, client_address):
        if self.ssl_context is not None:
            try:
                request = self.ssl_context.wrap_socket(request, server_side=True)
            except (ssl.SSLError, OSError):
                super().shutdown_request(request)
                return
        super().process_request_thread(request, client_address)

    def shutdown_request(self, request):
        if isinstance(request, ssl.SSLSocket):
            try:
                request.unwrap()
            except Exception:
                pass
        super().shutdown_request(request)

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ssl.SSLError)):
            return
        super().handle_error(request, client_address)


def run(port=8421):
    server_address = ("127.0.0.1", port)
    ssl_context = None
    scheme = "http"
    if os.path.exists(CERT_FILE) and os.path.exists(KEY_FILE):
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(certfile=CERT_FILE, keyfile=KEY_FILE)
        scheme = "https"
    threading.Thread(target=_gpu_sampler_loop, daemon=True, name="gpu-sampler").start()
    httpd = SecureThreadingHTTPServer(server_address, RequestHandler, ssl_context=ssl_context)
    print(f"Blood Pressure Tracker server running at {scheme}://127.0.0.1:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server cleanly...")
        httpd.server_close()

if __name__ == "__main__":
    port = 8421
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    run(port)
