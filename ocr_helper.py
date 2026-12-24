#!/usr/bin/env python3
"""Dan (Linux) OCR helper for the Blood Pressure Tracker.

Drop-in replacement for the macOS Vision helper (ocr_helper.swift):
same CLI (one image path) and same JSON shape -- lines, observations
{text, confidence, x, y, height} with normalized coordinates and y
measured from the BOTTOM (Vision convention), plus the EXIF capture
timestamp.

Engine: RapidOCR (PaddleOCR models via ONNX, .venv Python 3.13) for
label anchors and digit reads -- it reads this monitor's printed
labels and 7-segment digits far more reliably than Tesseract, which
remains as a label-only fallback. The 7-segment decoder in
lcd_ocr.py (pure PIL) still cross-checks/overrides digit fields.
Images are EXIF-transposed before OCR (Tesseract needs upright text),
then observation boxes are mapped back to raw-pixel space -- the same
coordinate space Apple Vision reported and lcd_ocr.py crops in.

HEIC/HEIF: decoded with heif-convert (libheif), which applies the
stored rotation and preserves EXIF -- the Linux counterpart of the
old macOS `sips` conversions.
"""

import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime

from PIL import Image, ImageOps

# Tesseract regularly mangles the small printed LCD labels in a few
# predictable ways. Canonicalize only unambiguous variants so the
# label anchors (SYS/DIA/PULSE) survive; anything shorter (SY, YS)
# is too easily noise and is left alone.
LABEL_VARIANTS = {
    "SVS": "SYS",
    "SY5": "SYS",
    "5YS": "SYS",
    "D1A": "DIA",
    "ULSE": "PULSE",
    "PU1SE": "PULSE",
    "PUL5E": "PULSE",
}


def _load_image(image_path):
    """Open an image (HEIC via heif-convert). Returns (PIL image, tmp|None)."""
    try:
        img = Image.open(image_path)
        img.load()
        return img, None
    except Exception:
        pass
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    proc = subprocess.run(
        ["heif-convert", "-q", "95", image_path, tmp],
        capture_output=True, timeout=60,
    )
    if proc.returncode != 0 or os.path.getsize(tmp) == 0:
        os.remove(tmp)
        raise IOError(f"could not decode image: {image_path}")
    img = Image.open(tmp)
    img.load()
    return img, tmp


def _exif_timestamp(img, image_path):
    """EXIF DateTimeOriginal -> DateTimeDigitized -> TIFF DateTime,
    mirroring ocr_helper.swift. Falls back to file mtime."""
    try:
        exif = img.getexif()
        if exif:
            try:
                ifd = exif.get_ifd(0x8769)
            except Exception:
                ifd = {}
            for tag, source in (
                (36867, "EXIF DateTimeOriginal"),
                (36868, "EXIF DateTimeDigitized"),
            ):
                raw = ifd.get(tag)
                if raw:
                    return _format_exif_date(str(raw)), source
            raw = exif.get(306)
            if raw:
                return _format_exif_date(str(raw)), "TIFF DateTime"
    except Exception:
        pass
    try:
        mtime = os.path.getmtime(image_path)
        return (
            datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "File Modification Date",
        )
    except Exception:
        return None, None


def _format_exif_date(raw):
    # EXIF format is "YYYY:MM:DD HH:MM:SS"
    parts = raw.strip().split(" ")
    if len(parts) == 2:
        return parts[0].replace(":", "-") + " " + parts[1]
    return raw.strip()


def _tesseract_words(img):
    """One Tesseract pass (sparse text) -> word dicts in pixel coords."""
    fd, tmp = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        img.save(tmp)
        proc = subprocess.run(
            ["tesseract", tmp, "stdout", "--psm", "11", "tsv"],
            capture_output=True, text=True, timeout=15,
        )
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if proc.returncode != 0:
        return []
    words = []
    reader = csv.DictReader(
        io.StringIO(proc.stdout), delimiter="\t", quoting=csv.QUOTE_NONE
    )
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        try:
            conf = float(row.get("conf") or -1)
            left, top = int(row["left"]), int(row["top"])
            width, height = int(row["width"]), int(row["height"])
        except (TypeError, ValueError, KeyError):
            continue
        if conf < 20 or width <= 0 or height <= 0:
            continue
        words.append({
            "text": text, "conf": conf,
            "left": left, "top": top, "width": width, "height": height,
        })
    return words


_RAPID_ENGINE = None


def _rapid_engine():
    global _RAPID_ENGINE
    if _RAPID_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_ENGINE = RapidOCR()
    return _RAPID_ENGINE


def _rapid_words(img, max_dim=2000):
    """RapidOCR pass -> word dicts in pixel coords, or None if the
    engine is unavailable (no .venv / import failure).

    Dec 24, 2026: do NOT shrink to 1600px. RapidOCR is sharply
    scale-sensitive on this LCD -- Andrew's 142/81/61 photo read
    142+81 at 2000px, 142 at 1200px, and NOTHING at 1600px, which
    sent the pipeline into 17s of Tesseract garbage plus a 67s
    rotation-fallback thrash before giving up."""
    try:
        engine = _rapid_engine()
    except Exception:
        return None
    scale = 1.0
    work = img
    if max(img.size) > max_dim:
        work = img.copy()
        work.thumbnail((max_dim, max_dim))
        scale = img.width / work.width
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        work.save(tmp, quality=92)
        result, _elapse = engine(tmp)
    except Exception:
        return None
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    words = []
    for box, text, conf in (result or []):
        text = str(text).strip()
        if not text:
            continue
        xs = [p[0] * scale for p in box]
        ys = [p[1] * scale for p in box]
        words.append({
            "text": text, "conf": float(conf) * 100.0,
            "left": int(min(xs)), "top": int(min(ys)),
            "width": int(max(xs) - min(xs)),
            "height": int(max(ys) - min(ys)),
            "source": "rapid",
        })
    return words


def _numeric_groups(words, w, h):
    """Pure 2-3 digit RapidOCR groups as (value, conf, cy, cx, hfrac)
    in normalized upright coordinates. Digit rows on this monitor are
    tall; tiny numeric noise (carpet, bezel print) is filtered by
    height."""
    groups = []
    for word in words:
        text = str(word.get("text", "")).strip()
        if not re.fullmatch(r"\d{2,3}", text):
            continue
        hfrac = word["height"] / h
        if hfrac < 0.025:
            continue
        groups.append((
            int(text), word["conf"] / 100.0,
            (word["top"] + word["height"] / 2) / h,
            (word["left"] + word["width"] / 2) / w,
            hfrac,
        ))
    return groups


def _vote_reading(groups):
    """Label-free reading from numeric groups across passes/scales.

    The SYS/DIA/PULSE labels are tiny print that blur and the cuff
    cable routinely hide (Dec 24, 2026), while the digits are huge.
    Cluster groups into rows by vertical position, vote per row
    (confidence-weighted, so repeat reads across scales win), then
    assign top/middle/bottom to SYS/DIA/PULSE with plausibility
    checks. Returns a possibly-partial dict; never invents a field
    no pass actually read."""
    if not groups:
        return {}
    rows = []
    for value, conf, cy, cx, hfrac in sorted(groups, key=lambda g: g[2]):
        for row in rows:
            if abs(cy - row["cy"]) < 0.045:
                row["votes"][value] = row["votes"].get(value, 0.0) + 0.5 + conf
                row["cy"] = (row["cy"] * row["n"] + cy) / (row["n"] + 1)
                row["n"] += 1
                break
        else:
            rows.append({"cy": cy, "n": 1, "votes": {value: 0.5 + conf}})
    decided = []
    for row in rows:
        value, score = max(row["votes"].items(), key=lambda kv: kv[1])
        decided.append({"cy": row["cy"], "value": value, "score": score})
    decided.sort(key=lambda r: r["cy"])

    ranges = ((70, 260), (40, 160), (40, 120))
    keys = ("systolic", "diastolic", "pulse")

    def plausible(vals):
        if len(vals) >= 2 and not (vals[0] > vals[1] and vals[0] - vals[1] >= 10):
            return False
        return all(lo <= v <= hi for v, (lo, hi) in zip(vals, ranges))

    # Best window of up to 3 consecutive rows.
    best = {}
    best_score = -1.0
    for start in range(len(decided)):
        window = decided[start:start + 3]
        if len(window) < 3 and start > 0:
            continue  # a partial window must start at the top row
        vals = [r["value"] for r in window]
        if not plausible(vals):
            continue
        score = sum(r["score"] for r in window) + 2.0 * len(vals)
        if score > best_score:
            best_score = score
            best = {keys[i]: vals[i] for i in range(len(vals))}
    if len(best) == 1 and decided and decided[0]["cy"] >= 0.45:
        # A lone low numeric group is as likely PULSE as SYS; only
        # prefill a single read when it sits in the top row zone.
        return {}
    return best


def _reading_complete(reading):
    return all(reading.get(k) is not None
               for k in ("systolic", "diastolic", "pulse"))


def _map_crop_words(words, x0, y0, sx, sy):
    return [{
        "text": w["text"], "conf": w["conf"],
        "left": int(x0 + w["left"] * sx), "top": int(y0 + w["top"] * sy),
        "width": int(w["width"] * sx), "height": int(w["height"] * sy),
        "source": "rapid",
    } for w in words]


def _canonical_text(text):
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    return LABEL_VARIANTS.get(cleaned, text)


def _label_count(words):
    texts = [_canonical_text(w["text"]).upper() for w in words]
    return sum((
        any(t.startswith("SYS") for t in texts),
        any(t.startswith("DIA") for t in texts),
        any(t.startswith("PUL") for t in texts),
    ))


def _to_raw(xt, yt, orientation):
    """Upright (EXIF-transposed) point -> raw-pixel point, normalized,
    top-left origin. Inverse of PIL ImageOps.exif_transpose."""
    if orientation == 2:
        return (1.0 - xt, yt)
    if orientation == 3:
        return (1.0 - xt, 1.0 - yt)
    if orientation == 4:
        return (xt, 1.0 - yt)
    if orientation == 5:
        return (yt, xt)
    if orientation == 6:
        return (yt, 1.0 - xt)
    if orientation == 7:
        return (1.0 - yt, 1.0 - xt)
    if orientation == 8:
        return (1.0 - yt, xt)
    return (xt, yt)


def run_ocr(image_path):
    img, tmp = _load_image(image_path)
    try:
        timestamp, timestamp_source = _exif_timestamp(img, image_path)
        try:
            orientation = img.getexif().get(274) or 1
        except Exception:
            orientation = 1
        img = ImageOps.exif_transpose(img).convert("RGB")
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)

    # Tesseract reads the small printed labels best with the long edge
    # in the 1600-2000px range; upscale small crops, cap huge photos.
    longest = max(img.size)
    if longest > 2000:
        img.thumbnail((2000, 2000))
    elif longest < 1600:
        factor = min(3, -(-1600 // longest))
        img = img.resize(
            (img.width * factor, img.height * factor), Image.LANCZOS
        )
    w, h = img.size
    gray = img.convert("L")

    # Multi-pass merge: color, hard threshold, and (only if a label is
    # still missing) autocontrast. Different passes read different
    # labels on glare/tilt photos -- the union is what makes the
    # anchor set reliable enough for the 7-segment decoder.
    # RapidOCR first; Tesseract passes only fill in missing label
    # anchors. Two anchors are enough (the decoder infers a third).
    deadline = time.time() + float(
        os.environ.get("BP_OCR_DEADLINE_SECS", "18"))
    words = _rapid_words(img) or []
    reading = _vote_reading(_numeric_groups(words, w, h))
    if _label_count(words) < 2 and not _reading_complete(reading):
        # Label-free multi-scale/crop vote: RapidOCR reads different
        # rows at different scales and framings (Dec 24, 2026:
        # full-frame 2000px read SYS+DIA, an autocontrast center
        # crop read all three). Stop as soon as the vote completes.
        variants = []
        for box in ((0.25, 0.35, 0.65, 0.65), (0.20, 0.25, 0.80, 0.75)):
            x0, y0 = int(box[0] * w), int(box[1] * h)
            x1, y1 = int(box[2] * w), int(box[3] * h)
            crop = img.crop((x0, y0, x1, y1))
            # Upscale small crops to ~1200px: at native crop size
            # (~600px from the 2000px cap) RapidOCR missed PULSE;
            # 2x upscale + autocontrast read all three rows.
            scale = 1200 / max(crop.size)
            if scale != 1.0:
                crop = crop.resize(
                    (max(1, int(crop.width * scale)),
                     max(1, int(crop.height * scale))), Image.LANCZOS)
            variants.append((
                ImageOps.autocontrast(crop.convert("L"), cutoff=1).convert("RGB"),
                x0, y0, (x1 - x0) / crop.width, (y1 - y0) / crop.height))
        small = img.copy()
        small.thumbnail((1200, 1200))
        variants.append((small, 0, 0, w / small.width, h / small.height))
        vote_groups = _numeric_groups(words, w, h)
        for variant, x0, y0, sx, sy in variants:
            if time.time() > deadline:
                break
            mapped = _map_crop_words(_rapid_words(variant) or [], x0, y0, sx, sy)
            # Crop words feed ONLY the digit vote; adding them to the
            # observation list pollutes label anchors / positional
            # parsing for the label-anchored 7-segment path.
            vote_groups.extend(_numeric_groups(mapped, w, h))
            reading = _vote_reading(vote_groups)
            if _reading_complete(reading):
                break
    if _label_count(words) < 2 and not _reading_complete(reading):
        # Tesseract is a label-only fallback and slow garbage on
        # carpet texture; only spend it when RapidOCR found neither
        # label anchors nor a complete digit vote, and never past
        # the deadline.
        passes = [img, gray.point(lambda v: 0 if v < 150 else 255),
                  ImageOps.autocontrast(gray, cutoff=1)]
        for variant in passes:
            if time.time() > deadline:
                break
            words.extend(_tesseract_words(variant))
            if _label_count(words) >= 2:
                break
    if (_label_count(words) < 2 and not _reading_complete(reading)
            and time.time() <= deadline):
        # Small/distant labels: OCR overlapping tiles upscaled 2x and
        # map boxes back to full-image coordinates. (Dec 22, 2026:
        # the Nov 23 photo's DIA label only reads in a tile.)
        for ty in (0.0, 0.35):
            for tx in (0.0, 0.35):
                if _label_count(words) >= 2 or time.time() > deadline:
                    break
                x0, y0 = int(tx * w), int(ty * h)
                x1 = int(min(1.0, tx + 0.65) * w)
                y1 = int(min(1.0, ty + 0.65) * h)
                tile = img.crop((x0, y0, x1, y1))
                tile = tile.resize(
                    (tile.width * 2, tile.height * 2), Image.LANCZOS)
                for word in _tesseract_words(tile):
                    words.append({
                        "text": word["text"], "conf": word["conf"],
                        "left": x0 + word["left"] // 2,
                        "top": y0 + word["top"] // 2,
                        "width": word["width"] // 2,
                        "height": word["height"] // 2,
                    })

    # Dedupe the same word found by multiple passes (same text, near
    # same center), keeping the most confident instance.
    merged = []
    for word in sorted(words, key=lambda x: -x["conf"]):
        cx = (word["left"] + word["width"] / 2) / w
        cy = (word["top"] + word["height"] / 2) / h
        text = _canonical_text(word["text"])
        duplicate = False
        for kept in merged:
            if kept["text"].upper() != text.upper():
                continue
            kcx = (kept["left"] + kept["width"] / 2) / w
            kcy = (kept["top"] + kept["height"] / 2) / h
            if abs(cx - kcx) < 0.02 and abs(cy - kcy) < 0.02:
                duplicate = True
                break
        if not duplicate:
            word = dict(word, text=text)
            merged.append(word)

    # Drop Tesseract pure-numeric observations: its reads of
    # 7-segment digits are garbled-but-plausible. RapidOCR digit
    # reads are kept (like Vision's were), and the 7-segment decoder
    # in lcd_ocr.py overrides any field it can decode itself.
    merged = [w for w in merged
              if w.get("source") == "rapid"
              or not re.fullmatch(r"[0-9][0-9.,%]*", w["text"])]
    observations = []
    for word in merged:
        # Box in upright (transposed) space, top-left origin.
        xt0, yt0 = word["left"] / w, word["top"] / h
        xt1 = (word["left"] + word["width"]) / w
        yt1 = (word["top"] + word["height"]) / h
        # Map both corners back to raw-pixel space.
        corners = [_to_raw(xt0, yt0, orientation),
                   _to_raw(xt1, yt1, orientation)]
        xr0 = min(c[0] for c in corners)
        xr1 = max(c[0] for c in corners)
        yr0 = min(c[1] for c in corners)
        yr1 = max(c[1] for c in corners)
        observations.append({
            "text": word["text"],
            "confidence": round(word["conf"] / 100.0, 4),
            "x": xr0,
            # Vision convention: y is the box's bottom edge, 0 at the
            # image bottom, 1 at the top.
            "y": 1.0 - yr1,
            "width": xr1 - xr0,
            "height": yr1 - yr0,
        })
    # Reading order: top to bottom, then left to right.
    observations.sort(key=lambda o: (-o["y"], o["x"]))
    # The vote is a label-free fallback only: when label anchors
    # exist, the 7-segment path is trusted and the vote must not
    # override it.
    if _label_count(words) >= 2:
        reading = {}
    return {
        "engine": "RapidOCR",
        "reading": reading,
        "timestamp": timestamp,
        "timestampSource": timestamp_source,
        "lines": [o["text"] for o in observations],
        "observations": observations,
    }


def main(argv):
    if len(argv) < 2:
        print("Usage: ocr_helper.py <image-path>", file=sys.stderr)
        return 1
    try:
        result = run_ocr(argv[1])
    except Exception as ex:
        print(f"OCR error: {ex}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
