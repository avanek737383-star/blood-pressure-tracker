"""
7-segment LCD blood pressure monitor decoder and multi-pass OCR merger.
Uses Apple Vision label coordinates (SYS / DIA / PULSE) to orient and isolate
the LCD screen, removes dark bezel edges, and decodes 7-segment digits.
"""

import json
import os
import re
import subprocess
import tempfile
from collections import deque
from PIL import Image, ImageFilter

SEGMENTS = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 0, 1, 1, 1, 1, 0): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 0, 0, 1, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
    (1, 1, 1, 0, 0, 1, 1): "9",
}


# A segment counts as ON only when its sample window is convincingly full,
# and OFF only when convincingly empty. A fill in between is glare, shadow,
# or a partial stroke -- guessing there is how a "3" becomes a "9"
# (Dec 7, 2026: the upper-left segment of a SYS "3" filled to 0.31, just
# over the old 0.25 cutoff, while every genuine segment in that same read
# measured >= 0.70 full or <= 0.13 empty). A marginal segment makes the
# digit unreadable ("?") so other framings / read paths can supply the
# value instead of a confident wrong one.
SEG_ON_FILL = 0.45
SEG_OFF_FILL = 0.20


def _digit_from_fills(fills):
    bits = []
    for f in fills:
        if f >= SEG_ON_FILL:
            bits.append(1)
        elif f <= SEG_OFF_FILL:
            bits.append(0)
        else:
            return "?"
    return SEGMENTS.get(tuple(bits), "?")


def _otsu_thresh(vals):
    hist = [0] * 256
    for v in vals:
        hist[v] += 1
    total = len(vals)
    sum_all = sum(i * hist[i] for i in range(256))
    sum_b, w_b, max_var, best = 0, 0, 0.0, 128
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        var = w_b * w_f * (sum_b / w_b - (sum_all - sum_b) / w_f) ** 2
        if var > max_var:
            max_var, best = var, t
    return best


def _find_label(observations, prefix):
    p = prefix.upper()
    matches = [
        o for o in observations
        if o.get("text", "").strip().upper().startswith(p)
    ]
    if not matches:
        return None
    matches.sort(key=lambda o: o.get("confidence", 0.0), reverse=True)
    return matches[0]


def _decode_lcd_crop(crop):
    crop = crop.resize(
        (260, max(120, int(crop.height * 260 / max(1, crop.width)))),
        Image.Resampling.BICUBIC,
    )
    cw, ch = crop.size
    bg = crop.filter(ImageFilter.MaxFilter(25))
    cp, bp = crop.load(), bg.load()
    diff = Image.new("L", (cw, ch), 255)
    dp = diff.load()
    for y in range(ch):
        for x in range(cw):
            dp[x, y] = max(0, 255 - (bp[x, y] - cp[x, y]) * 3)

    t = _otsu_thresh(list(diff.getdata()))
    bw = diff.point(lambda v: 0 if v < min(t, 205) else 255)
    bwp = bw.load()

    # Clear dark bezel/shadow components connected to crop edges
    q = deque()
    for x in range(cw):
        if bwp[x, 0] == 0:
            q.append((x, 0))
            bwp[x, 0] = 255
        if bwp[x, ch - 1] == 0:
            q.append((x, ch - 1))
            bwp[x, ch - 1] = 255
    for y in range(ch):
        if bwp[0, y] == 0:
            q.append((0, y))
            bwp[0, y] = 255
        if bwp[cw - 1, y] == 0:
            q.append((cw - 1, y))
            bwp[cw - 1, y] = 255
    while q:
        cx, cy = q.popleft()
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < cw and 0 <= ny < ch and bwp[nx, ny] == 0:
                bwp[nx, ny] = 255
                q.append((nx, ny))

    bw = bw.filter(ImageFilter.MinFilter(3))
    bcp = bw.load()

    row_counts = [sum(1 for x in range(cw) if bcp[x, y] == 0) for y in range(ch)]
    bands, in_b, by0 = [], False, 0
    for y, c in enumerate(row_counts):
        if c >= 6 and not in_b:
            in_b, by0 = True, y
        elif c < 6 and in_b:
            in_b = False
            if y - by0 >= 22:
                bands.append((by0, y))
    if in_b and ch - by0 >= 22:
        bands.append((by0, ch))

    seg_vals = []
    for r0, r1 in bands:
        col_counts = [sum(1 for y in range(r0, r1) if bcp[x, y] == 0) for x in range(cw)]
        spans, in_s, sx0 = [], False, 0
        for x, c in enumerate(col_counts):
            if c >= 4 and not in_s:
                in_s, sx0 = True, x
            elif c < 4 and in_s:
                in_s = False
                if x - sx0 >= 4:
                    spans.append((sx0, x))
        if in_s and cw - sx0 >= 4:
            spans.append((sx0, cw))

        boxes = []
        for a0, a1 in spans:
            ys = [y for y in range(r0, r1) for x in range(a0, a1) if bcp[x, y] == 0]
            if ys:
                boxes.append((a0, min(ys), a1, max(ys) + 1))
        if not boxes:
            continue

        max_dh = max(dy1 - dy0 for _, dy0, _, dy1 in boxes)
        digits = []
        for dx0, dy0, dx1, dy1 in boxes:
            dw, dh = dx1 - dx0, dy1 - dy0
            if dh < max_dh * 0.65:
                continue
            if dw / dh < 0.36:
                digits.append("1")
                continue

            def seg_fill(rx0, ry0, rx1, ry1):
                ax0, ax1 = dx0 + int(rx0 * dw), dx0 + max(int(rx0 * dw) + 1, int(rx1 * dw))
                ay0, ay1 = dy0 + int(ry0 * dh), dy0 + max(int(ry0 * dh) + 1, int(ry1 * dh))
                tot = max(1, (ax1 - ax0) * (ay1 - ay0))
                cnt = sum(
                    1
                    for yy in range(ay0, min(dy1, ay1))
                    for xx in range(ax0, min(dx1, ax1))
                    if bcp[xx, yy] == 0
                )
                return cnt / tot

            fills = (
                seg_fill(0.28, 0.00, 0.78, 0.18),
                seg_fill(0.68, 0.14, 1.00, 0.45),
                seg_fill(0.64, 0.55, 0.96, 0.86),
                seg_fill(0.20, 0.82, 0.72, 1.00),
                seg_fill(0.02, 0.55, 0.36, 0.86),
                seg_fill(0.05, 0.14, 0.38, 0.45),
                seg_fill(0.25, 0.42, 0.75, 0.58),
            )
            digits.append(_digit_from_fills(fills))
        if digits:
            seg_vals.append("".join(digits))
    return seg_vals


def _complete_vertical_labels(sys_b, dia_b, pul_b):
    labels = [sys_b, dia_b, pul_b]
    anchors = [(index, label) for index, label in enumerate(labels) if label]
    if len(anchors) < 2:
        return None
    if len(anchors) == 3:
        return labels

    first_index, first = anchors[0]
    last_index, last = anchors[-1]
    step = (last["y"] - first["y"]) / (last_index - first_index)
    if not -0.5 < step < -0.015:
        return None

    label_x = sum(label["x"] for _, label in anchors) / len(anchors)
    completed = []
    for index, label in enumerate(labels):
        y = label["y"] if label else first["y"] + step * (index - first_index)
        if not 0 <= y <= 1:
            return None
        completed.append(label or {"x": label_x, "y": y})
    return completed


def _detect_label_row(sys_b, dia_b, pul_b):
    """Detect SYS/DIA/PULSE labels arranged in a horizontal row (e.g. printed
    under the display, or a sideways photo of such a monitor).
    Returns (boxes, direction): boxes = 3 label dicts in SYS, DIA, PUL order
    with any missing label extrapolated from the other two; direction = +1 if
    label order ascends along +x, -1 if it descends. None if not a row."""
    pts = [(i, b) for i, b in enumerate((sys_b, dia_b, pul_b)) if b]
    if len(pts) < 2:
        return None
    xs = [b["x"] for _, b in pts]
    ys = [b["y"] for _, b in pts]
    x_spread = max(xs) - min(xs)
    y_spread = max(ys) - min(ys)
    if x_spread <= 2.0 * max(0.01, y_spread):
        return None
    by_x = sorted(pts, key=lambda p: p[1]["x"])
    idxs = [i for i, _ in by_x]
    if idxs == sorted(idxs):
        direction = 1
    elif idxs == sorted(idxs, reverse=True):
        direction = -1
    else:
        return None
    known = {i: b for i, b in pts}
    lo_i, hi_i = min(known), max(known)
    step_x = (known[hi_i]["x"] - known[lo_i]["x"]) / (hi_i - lo_i)
    mean_y = sum(b["y"] for b in known.values()) / len(known)
    mean_h = sum(b["height"] for b in known.values()) / len(known)
    boxes = []
    for i in range(3):
        if i in known:
            boxes.append(known[i])
        else:
            boxes.append({
                "x": known[lo_i]["x"] + step_x * (i - lo_i),
                "y": mean_y,
                "height": mean_h,
                "text": "",
                "confidence": 0.0,
            })
    return boxes, direction


def _score_band_window(vals):
    """Score decoded band strings as a SYS/DIA/PULSE window; returns
    (score, values dict). Slides over extra spurious bands."""
    best_score, best_vals = 0, {}
    ranges = (("systolic", 70, 260), ("diastolic", 40, 160), ("pulse", 35, 220))
    for start in range(len(vals)):
        window = vals[start:start + 3]
        cand, ok = {}, 0
        for pos, (key, lo, hi) in enumerate(ranges):
            if pos < len(window) and window[pos].isdigit():
                v = int(window[pos])
                if lo <= v <= hi:
                    cand[key] = v
                    ok += 1
        if "systolic" in cand and "diastolic" in cand and cand["systolic"] <= cand["diastolic"]:
            ok -= 1
        if ok > best_score:
            best_score, best_vals = ok, cand
    return best_score, best_vals


def _extract_label_row_readings(img, sys_b, dia_b, pul_b):
    """Decode readings when the SYS/DIA/PULSE labels form a row rather than
    a vertical stack beside the display. Tries the display region beside the
    row (upright photo) and beside the rotated label stack (sideways photo),
    keeping the best-scoring decode."""
    det = _detect_label_row(sys_b, dia_b, pul_b)
    if not det:
        return {}
    boxes, direction = det
    mean_h = sum(b["height"] for b in boxes) / 3.0

    def tl_pt(b):
        return (b["x"], 1.0 - (b["y"] + b["height"]))

    pts = [tl_pt(b) for b in boxes]
    w, h = img.size
    best_score, best_vals = 0, {}
    candidates = []

    def try_crop(source, box):
        nonlocal best_score, best_vals
        x0, y0, x1, y1 = box
        if x1 <= x0 + 10 or y1 <= y0 + 10:
            return False
        try:
            vals = _decode_lcd_crop(source.crop((x0, y0, x1, y1)))
        except Exception:
            return False
        score, cand = _score_band_window(vals)
        if score >= 2:
            candidates.append((score, cand))
        if score > best_score:
            best_score, best_vals = score, cand
        return best_score >= 3

    # Variant A: photo upright — display sits beside the label row
    # (above it in the usual layout, below if the monitor is upside down).
    row_x0 = min(p[0] for p in pts)
    row_x1 = max(p[0] for p in pts) + mean_h * 1.4
    row_top = min(p[1] for p in pts)
    row_bot = max(p[1] for p in pts) + mean_h
    for dh_mult in (3.8, 4.7, 5.6):
        for widen in (0.0, 0.03):
            x0 = int(max(0.0, row_x0 - widen) * w)
            x1 = int(min(1.0, row_x1 + widen) * w)
            y1 = int(max(0.0, row_top - 0.01) * h)
            y0 = int(max(0.0, row_top - 0.01 - dh_mult * mean_h) * h)
            if try_crop(img, (x0, y0, x1, y1)):
                return best_vals
            y0b = int(min(1.0, row_bot + 0.01) * h)
            y1b = int(min(1.0, row_bot + 0.01 + dh_mult * mean_h) * h)
            if try_crop(img, (x0, y0b, x1, y1b)):
                return best_vals

    # Variant B: photo sideways — rotate so the row becomes a vertical
    # stack in SYS, DIA, PULSE order, then crop beside the stack.
    rot = -90 if direction > 0 else 90
    rimg = img.rotate(rot, expand=True)
    rw, rh = rimg.size

    def tf(fx, fy):
        return (1.0 - fy, fx) if rot == -90 else (fy, 1.0 - fx)

    tpts = [tf(p[0], p[1]) for p in pts]
    stack_x = sum(p[0] for p in tpts) / 3.0
    stack_top = min(p[1] for p in tpts)
    stack_bot = max(p[1] for p in tpts) + mean_h
    for side in ("right", "left"):
        for wid in (0.20, 0.25, 0.31):
            for pad in (0.0, 0.03, 0.06):
                if side == "right":
                    x0 = int((stack_x + 0.02) * rw)
                    x1 = int((stack_x + 0.02 + wid) * rw)
                else:
                    x1 = int((stack_x - 0.02) * rw)
                    x0 = int((stack_x - 0.02 - wid) * rw)
                y0 = int(max(0.0, stack_top - pad) * rh)
                y1 = int(min(1.0, stack_bot + pad) * rh)
                if try_crop(rimg, (x0, y0, x1, y1)):
                    return best_vals

    if best_score >= 3:
        return best_vals
    # No single framing read all three values, but different framings of
    # this display often read different rows cleanly -- assemble the
    # missing fields from the other candidates (best first), skipping any
    # candidate that disagrees with the best read on a shared field.
    if candidates:
        assembled = dict(best_vals)
        for _score, cand in sorted(candidates, key=lambda c: -c[0]):
            if any(
                key in assembled and key in cand and assembled[key] != cand[key]
                for key in ("systolic", "diastolic", "pulse")
            ):
                continue
            for key in ("systolic", "diastolic", "pulse"):
                if assembled.get(key) is None and cand.get(key) is not None:
                    assembled[key] = cand[key]
        if assembled:
            return assembled
    return best_vals if best_score >= 2 else {}


def extract_7seg_readings(image_path, ocr_output, ocr_bin):
    """Attempt 7-segment LCD decoding using SYS/DIA/PULSE label anchors."""
    if not os.path.exists(image_path):
        return {}
    observations = ocr_output.get("observations", [])
    sys_b = _find_label(observations, "SYS")
    dia_b = _find_label(observations, "DIA")
    pul_b = _find_label(observations, "PUL")
    ordered_anchors = [(index, label) for index, label in enumerate((sys_b, dia_b, pul_b)) if label]
    anchors = [label for _, label in ordered_anchors]
    if len(anchors) < 2:
        return {}

    try:
        img = Image.open(image_path).convert("L")
    except Exception:
        img = None
    if img is None:
        # PIL cannot read HEIC/HEIF — convert with macOS sips first
        # (sips preserves the raw pixel orientation the OCR boxes refer to).
        tmp_png = None
        try:
            fd, tmp_png = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            proc = subprocess.run(
                ["sips", "-s", "format", "png", image_path, "--out", tmp_png],
                capture_output=True, timeout=30,
            )
            if proc.returncode == 0:
                img = Image.open(tmp_png).convert("L")
                img.load()
        except Exception:
            img = None
        finally:
            if tmp_png and os.path.exists(tmp_png):
                os.remove(tmp_png)
    if img is None:
        return {}

    row_vals = _extract_label_row_readings(img, sys_b, dia_b, pul_b)
    if row_vals:
        return row_vals

    # Orient sideways photos upright using label positions
    dx = max(anchors, key=lambda a: a["x"])["x"] - min(anchors, key=lambda a: a["x"])["x"]
    dy = max(anchors, key=lambda a: a["y"])["y"] - min(anchors, key=lambda a: a["y"])["y"]
    if abs(dx) > abs(dy):
        direction = ordered_anchors[-1][1]["x"] - ordered_anchors[0][1]["x"]
        img = img.rotate(-90 if direction > 0 else 90, expand=True)
        if os.path.exists(ocr_bin):
            fd, tmp_rot = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            try:
                img.save(tmp_rot)
                proc = subprocess.run([ocr_bin, tmp_rot], capture_output=True, text=True, timeout=20)
                if proc.returncode == 0:
                    observations = json.loads(proc.stdout).get("observations", [])
                    sys_b = _find_label(observations, "SYS")
                    dia_b = _find_label(observations, "DIA")
                    pul_b = _find_label(observations, "PUL")
            finally:
                if os.path.exists(tmp_rot):
                    os.remove(tmp_rot)
        else:
            return {}

    completed = _complete_vertical_labels(sys_b, dia_b, pul_b)
    if not completed:
        return {}
    sys_b, dia_b, pul_b = completed
    if sys_b["y"] <= pul_b["y"]:
        return {}

    w, h = img.size
    lx = max(o["x"] for o in (sys_b, dia_b, pul_b) if o)
    x0 = int((lx + 0.11) * w)
    y0 = int(max(0, (1.0 - (sys_b["y"] + 0.06)) * h))
    y1 = int(min(h, (1.0 - (pul_b["y"] - 0.06)) * h))
    if y1 <= y0 + 10:
        return {}

    # The values are right-aligned in the display and can extend past the
    # standard crop's right edge; a digit clipped by the edge is erased by
    # the decoder's bezel clearing, so retry wider framings (standard width
    # first, so photos that already decode are unchanged) and keep the
    # fullest plausible read.
    best, best_rank = {}, (False, 0)
    for x1_frac in (0.42, 0.50, 0.58):
        x1 = int(min(1.0, lx + x1_frac) * w)
        if x1 <= x0 + 10:
            continue
        vals = _decode_lcd_crop(img.crop((x0, y0, x1, y1)))
        result = {}
        if len(vals) >= 1 and vals[0].isdigit():
            v = int(vals[0])
            if 70 <= v <= 260:
                result["systolic"] = v
        if len(vals) >= 2 and vals[1].isdigit():
            v = int(vals[1])
            if 40 <= v <= 160:
                result["diastolic"] = v
        if len(vals) >= 3 and vals[2].isdigit():
            v = int(vals[2])
            if 35 <= v <= 220:
                result["pulse"] = v
        rank = ("systolic" in result and "diastolic" in result, len(result))
        if rank > best_rank:
            best, best_rank = result, rank
        if rank[0]:
            break
    return best


def extract_row_vision_fallbacks(ocr_output):
    """Match SYS / DIA / PULSE labels to their aligned Vision observations (upright or sideways)."""
    observations = ocr_output.get("observations", [])
    sys_b = _find_label(observations, "SYS")
    dia_b = _find_label(observations, "DIA")
    pul_b = _find_label(observations, "PUL")
    if not (sys_b or dia_b or pul_b):
        return {}

    sideways = False
    if sys_b and pul_b and abs(pul_b["x"] - sys_b["x"]) > abs(pul_b["y"] - sys_b["y"]):
        sideways = True
    elif sys_b and dia_b and abs(dia_b["x"] - sys_b["x"]) > abs(dia_b["y"] - sys_b["y"]):
        sideways = True

    def match_for_label(label_b, lo, hi, allow_trim4=False):
        if not label_b:
            return None
        for obs in observations:
            if obs is label_b:
                continue
            if sideways:
                aligned = abs(obs.get("x", 0) - label_b.get("x", 0)) < 0.06
                in_lcd = obs.get("y", 0) > label_b.get("y", 0) + 0.04
            else:
                aligned = abs(obs.get("y", 0) - label_b.get("y", 0)) < 0.06
                in_lcd = obs.get("x", 0) > label_b.get("x", 0) + 0.04
            if not (aligned and in_lcd):
                continue
            digits = re.sub(r"[^\d]", "", obs.get("text", ""))
            if len(digits) in (2, 3):
                v = int(digits)
                if lo <= v <= hi:
                    return v
            elif allow_trim4 and len(digits) == 4:
                v = int(digits[:3])
                if lo <= v <= hi:
                    return v
        return None

    out = {}
    sv = match_for_label(sys_b, 70, 260, allow_trim4=True)
    dv = match_for_label(dia_b, 40, 160)
    pv = match_for_label(pul_b, 35, 220)
    if sv is not None:
        out["systolic"] = sv
    if dv is not None:
        out["diastolic"] = dv
    if pv is not None:
        out["pulse"] = pv
    return out
