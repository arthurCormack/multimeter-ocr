"""
Read two temperatures from a dual-display thermometer.
Input: pre-extracted frames in /app/selection/ (adj_frame_NNNNN.png)
Output: CSV with time_s, t1_C, t2_C

Strategy:
1. Background subtraction isolates digit segments on dark LCD
2. Horizontal projection finds two display rows
3. Template matching: synthetic seven-segment templates slid across each row
   to find best digit positions — avoids the segmentation problem entirely
4. Non-maximum suppression selects final digit positions
"""

import csv
import os
import re

import cv2
import numpy as np

SEGMENT_PATTERNS = {
    '0': (1, 1, 1, 1, 1, 1, 0),
    '1': (0, 1, 1, 0, 0, 0, 0),
    '2': (1, 1, 0, 1, 1, 0, 1),
    '3': (1, 1, 1, 1, 0, 0, 1),
    '4': (0, 1, 1, 0, 0, 1, 1),
    '5': (1, 0, 1, 1, 0, 1, 1),
    '6': (1, 0, 1, 1, 1, 1, 1),
    '7': (1, 1, 1, 0, 0, 0, 0),
    '8': (1, 1, 1, 1, 1, 1, 1),
    '9': (1, 1, 1, 1, 0, 1, 1),
}


def make_segment_template(digit_char, height, width=None):
    """Generate a synthetic seven-segment digit template.

    Returns a binary image (0/255) of the digit.
    """
    if width is None:
        width = int(height * 0.6)

    h, w = height, width
    template = np.zeros((h, w), dtype=np.uint8)

    pattern = SEGMENT_PATTERNS[digit_char]
    # Segment thickness
    t = max(2, int(h * 0.12))
    # Margins
    mx = max(1, int(w * 0.08))
    my = max(1, int(h * 0.04))

    # Segment positions
    # a: top horizontal
    if pattern[0]:
        template[my:my+t, mx:w-mx] = 255
    # b: top-right vertical
    if pattern[1]:
        template[my:h//2, w-mx-t:w-mx] = 255
    # c: bottom-right vertical
    if pattern[2]:
        template[h//2:h-my, w-mx-t:w-mx] = 255
    # d: bottom horizontal
    if pattern[3]:
        template[h-my-t:h-my, mx:w-mx] = 255
    # e: bottom-left vertical
    if pattern[4]:
        template[h//2:h-my, mx:mx+t] = 255
    # f: top-left vertical
    if pattern[5]:
        template[my:h//2, mx:mx+t] = 255
    # g: middle horizontal
    if pattern[6]:
        template[h//2-t//2:h//2+t//2+1, mx:w-mx] = 255

    return template


def make_minus_template(height, width=None):
    """Generate a minus sign template."""
    if width is None:
        width = int(height * 0.6)
    h, w = height, width
    template = np.zeros((h, w), dtype=np.uint8)
    t = max(2, int(h * 0.12))
    mx = max(1, int(w * 0.08))
    template[h//2-t//2:h//2+t//2+1, mx:w-mx] = 255
    return template


def load_frames(frame_dir):
    pattern = re.compile(r'adj_frame_(\d+)\.png$')
    frames = []
    for fname in os.listdir(frame_dir):
        m = pattern.match(fname)
        if m:
            frames.append((int(m.group(1)), os.path.join(frame_dir, fname)))
    frames.sort()
    return frames


def make_binary(img):
    """Background subtraction to isolate digit segments."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = max(1, 400 // h)
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = gray.shape

    blur_size = max(101, (min(h, w) // 3) | 1)
    background = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    diff = cv2.subtract(gray, background)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    diff_enhanced = clahe.apply(diff)
    _, binary = cv2.threshold(diff_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Remove border-touching and oversized components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for i in range(1, num_labels):
        sx = stats[i, cv2.CC_STAT_LEFT]
        sy = stats[i, cv2.CC_STAT_TOP]
        sw = stats[i, cv2.CC_STAT_WIDTH]
        sh = stats[i, cv2.CC_STAT_HEIGHT]
        if sx == 0 or sy == 0 or sx + sw >= w or sy + sh >= h:
            binary[labels == i] = 0
        elif stats[i, cv2.CC_STAT_AREA] > h * w * 0.15:
            binary[labels == i] = 0

    return binary, scale


def find_two_rows(binary):
    """Find two display rows using horizontal projection."""
    h, w = binary.shape
    h_proj = np.sum(binary, axis=1) / 255.0
    threshold = max(np.max(h_proj) * 0.05, 1.0)
    active = h_proj > threshold

    regions = []
    in_r = False
    start = 0
    for i in range(len(active)):
        if active[i] and not in_r:
            start = i
            in_r = True
        elif not active[i] and in_r:
            regions.append((start, i))
            in_r = False
    if in_r:
        regions.append((start, len(active)))

    regions = [(s, e) for s, e in regions if (e - s) > h * 0.05]
    if len(regions) < 2:
        return None

    regions.sort(key=lambda r: r[1] - r[0], reverse=True)
    return sorted(regions[:2], key=lambda r: r[0])


def check_segment(digit_img, segment_name):
    h, w = digit_img.shape
    if h < 5 or w < 3:
        return 0.0
    regions = {
        'a': (0.00, 0.18, 0.12, 0.88),
        'b': (0.05, 0.48, 0.58, 1.00),
        'c': (0.52, 0.95, 0.58, 1.00),
        'd': (0.82, 1.00, 0.12, 0.88),
        'e': (0.52, 0.95, 0.00, 0.42),
        'f': (0.05, 0.48, 0.00, 0.42),
        'g': (0.40, 0.60, 0.12, 0.88),
    }
    ys, ye, xs, xe = regions[segment_name]
    y1, y2 = int(h * ys), int(h * ye)
    x1, x2 = int(w * xs), int(w * xe)
    y1, y2 = max(0, y1), min(h, y2)
    x1, x2 = max(0, x1), min(w, x2)
    if y2 <= y1 or x2 <= x1:
        return 0.0
    region = digit_img[y1:y2, x1:x2]
    return np.mean(region) / 255.0 if region.size > 0 else 0.0


def recognize_digit(digit_img):
    """Recognize a 7-segment digit. Returns (char, score)."""
    seg_names = 'abcdefg'
    densities = {name: check_segment(digit_img, name) for name in seg_names}

    vals = list(densities.values())
    max_d = max(vals)
    if max_d < 0.05:
        return '?', 0.0

    sorted_vals = sorted(vals)
    best_gap = 0
    best_gap_threshold = max_d * 0.55
    for k in range(len(sorted_vals) - 1):
        gap = sorted_vals[k + 1] - sorted_vals[k]
        if gap > best_gap:
            best_gap = gap
            best_gap_threshold = (sorted_vals[k] + sorted_vals[k + 1]) / 2.0

    if best_gap > 0.08:
        threshold = best_gap_threshold
    else:
        threshold = max_d * 0.55
    threshold = max(threshold, 0.12)

    segments = tuple(1 if densities[name] > threshold else 0 for name in seg_names)

    for digit, pattern in SEGMENT_PATTERNS.items():
        if segments == pattern:
            on_segs = [densities[seg_names[j]] for j in range(7) if pattern[j] == 1]
            off_segs = [densities[seg_names[j]] for j in range(7) if pattern[j] == 0]
            contrast = (np.mean(on_segs) if on_segs else 0) - (np.mean(off_segs) if off_segs else 0)
            return digit, contrast + 1.0

    best_digit = '?'
    best_hamming = 999
    best_score = -999
    for digit, pattern in SEGMENT_PATTERNS.items():
        hamming = sum(1 for j in range(7) if segments[j] != pattern[j])
        score = sum(densities[seg_names[j]] if pattern[j] == 1 else (1.0 - densities[seg_names[j]])
                    for j in range(7))
        if hamming < best_hamming or (hamming == best_hamming and score > best_score):
            best_hamming = hamming
            best_score = score
            best_digit = digit

    if best_hamming > 2:
        return '?', best_score - best_hamming
    return best_digit, best_score - best_hamming * 0.5


def find_digit_positions(row_img):
    """Use template matching with '8' template to find digit x-positions.

    '8' has all segments lit, so it matches best against any digit shape,
    providing the best position detection regardless of which digit it is.

    Returns list of (x, y, w, h) digit positions or empty list.
    """
    rh, rw = row_img.shape
    if rh < 10 or rw < 10:
        return []

    best_positions = []
    best_count = 0
    best_score = -1

    for height_frac in [0.85, 0.75, 0.65, 0.95, 0.55]:
        for width_ratio in [0.55, 0.50, 0.60, 0.45]:
            tmpl_h = max(15, int(rh * height_frac))
            tmpl_w = max(10, int(tmpl_h * width_ratio))

            if tmpl_h > rh or tmpl_w > rw:
                continue

            # Use '8' template for position finding (all segments = best general match)
            tmpl_8 = make_segment_template('8', tmpl_h, tmpl_w)
            # Also try minus sign
            tmpl_minus = make_minus_template(tmpl_h, tmpl_w)

            result_8 = cv2.matchTemplate(row_img, tmpl_8, cv2.TM_CCOEFF_NORMED)
            result_minus = cv2.matchTemplate(row_img, tmpl_minus, cv2.TM_CCOEFF_NORMED)

            # Find digit positions: local maxima above threshold
            min_score = 0.15
            positions = []  # (x, y_offset, score, is_minus)

            for result, is_minus in [(result_8, False), (result_minus, True)]:
                for y in range(result.shape[0]):
                    for x in range(result.shape[1]):
                        if result[y, x] >= min_score:
                            positions.append((x, y, float(result[y, x]), is_minus))

            if not positions:
                continue

            # NMS: keep best match per x-region
            positions.sort(key=lambda p: p[2], reverse=True)
            selected = []
            for x, y, score, is_minus in positions:
                overlap = any(abs(x - sx) < tmpl_w * 0.6 for sx, _, _, _ in selected)
                if not overlap:
                    selected.append((x, y, score, is_minus))

            selected.sort(key=lambda p: p[0])

            # Check for minus at start
            has_minus = len(selected) >= 2 and selected[0][3]
            digit_positions = selected[1:] if has_minus else selected

            # Need 2-3 digit positions
            if len(digit_positions) < 2 or len(digit_positions) > 3:
                if len(digit_positions) > 3:
                    # Keep top 3 by score
                    digit_positions = sorted(
                        sorted(digit_positions, key=lambda p: p[2], reverse=True)[:3],
                        key=lambda p: p[0]
                    )
                if len(digit_positions) < 2 or len(digit_positions) > 3:
                    continue

            # Check spacing consistency
            if len(digit_positions) >= 3:
                gap1 = digit_positions[1][0] - digit_positions[0][0]
                gap2 = digit_positions[2][0] - digit_positions[1][0]
                if gap1 > 0 and gap2 > 0:
                    ratio = max(gap1, gap2) / max(min(gap1, gap2), 1)
                    if ratio > 2.5:
                        continue

            avg_score = np.mean([p[2] for p in digit_positions])
            n_digits = len(digit_positions)

            # Prefer more digits with decent score
            quality = avg_score * (1 + 0.2 * n_digits)
            if quality > best_score:
                best_score = quality
                best_positions = [(x, y, tmpl_w, tmpl_h, is_minus)
                                  for x, y, _, is_minus in
                                  ([selected[0]] if has_minus else []) + digit_positions]
                best_count = n_digits

    return best_positions


def match_digits_in_row(row_img):
    """Find digit positions via template matching, then read via 7-segment analysis.

    Returns (value_raw, chars_str, score) or (None, "", 0).
    """
    positions = find_digit_positions(row_img)
    if not positions:
        return None, "", 0

    negative = False
    digit_positions = positions
    if positions[0][4]:  # is_minus flag
        negative = True
        digit_positions = positions[1:]

    if len(digit_positions) < 2 or len(digit_positions) > 3:
        return None, "", 0

    # Read each digit using 7-segment analysis on the original binary
    chars = []
    scores = []
    for x, y, tw, th, _ in digit_positions:
        # Extract digit region with small padding
        pad = max(2, tw // 10)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(row_img.shape[1], x + tw + pad)
        y2 = min(row_img.shape[0], y + th + pad)
        digit_img = row_img[y1:y2, x1:x2]

        char, score = recognize_digit(digit_img)
        chars.append(char)
        scores.append(score)

    if not chars or '?' in chars:
        return None, ('-' if negative else '') + ''.join(chars), 0

    if all(c == '8' for c in chars) and len(chars) >= 3:
        return None, '888', 0

    try:
        value = int(''.join(chars))
    except ValueError:
        return None, ''.join(chars), 0

    if negative:
        value = -value

    min_score = min(scores) if scores else 0
    digit_str = ('-' if negative else '') + ''.join(chars)
    return value, digit_str, min_score


def read_frame(img, debug_path=None):
    binary, scale = make_binary(img)

    rows = find_two_rows(binary)
    if rows is None:
        return None, None, "could not find two rows"

    (y1_top, y2_top), (y1_bot, y2_bot) = rows

    row_top = binary[y1_top:y2_top, :]
    row_bot = binary[y1_bot:y2_bot, :]

    t1_raw, t1_str, t1_score = match_digits_in_row(row_top)
    t2_raw, t2_str, t2_score = match_digits_in_row(row_bot)

    if debug_path:
        vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        h, w = binary.shape
        cv2.line(vis, (0, y1_top), (w, y1_top), (255, 0, 0), 1)
        cv2.line(vis, (0, y2_top), (w, y2_top), (255, 0, 0), 1)
        cv2.line(vis, (0, y1_bot), (w, y1_bot), (0, 255, 0), 1)
        cv2.line(vis, (0, y2_bot), (w, y2_bot), (0, 255, 0), 1)
        label_t1 = f"T1: {t1_raw/10:.1f}" if t1_raw is not None else f"T1: FAIL ({t1_str})"
        label_t2 = f"T2: {t2_raw/10:.1f}" if t2_raw is not None else f"T2: FAIL ({t2_str})"
        cv2.putText(vis, label_t1, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 2)
        cv2.putText(vis, label_t2, (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
        cv2.imwrite(debug_path, vis)

    if t1_raw is None or t2_raw is None:
        return None, None, f"read failed: t1={t1_str or 'none'}, t2={t2_str or 'none'}"

    return t1_raw, t2_raw, f"t1={t1_raw/10:.1f} t2={t2_raw/10:.1f} scores={t1_score:.2f},{t2_score:.2f}"


def validate_reading(t1_raw, t2_raw, prev_t1, prev_t2, max_jump=50):
    for v in (t1_raw, t2_raw):
        if v < -400 or v > 1000:
            return False
    if prev_t1 is not None and abs(t1_raw - prev_t1) > max_jump:
        return False
    if prev_t2 is not None and abs(t2_raw - prev_t2) > max_jump:
        return False
    return True


def main():
    frame_dir = "/app/selection"
    output_csv = "/app/output/temperature_readings.csv"
    debug_dir = "/app/output/thermo_debug"
    os.makedirs("/app/output", exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    frames = load_frames(frame_dir)
    print(f"Found {len(frames)} frames")

    readings = []
    prev_t1 = None
    prev_t2 = None
    total = 0
    success = 0
    skipped = 0

    for frame_no, frame_path in frames:
        total += 1
        timestamp = frame_no / 10.0

        img = cv2.imread(frame_path)
        if img is None:
            skipped += 1
            continue

        debug_path = os.path.join(debug_dir, f"debug_{frame_no:05d}.png")
        t1_raw, t2_raw, info = read_frame(img, debug_path=debug_path)

        if t1_raw is None or t2_raw is None:
            print(f"  Frame {frame_no:5d} | t={timestamp:7.1f}s | SKIP: {info}")
            skipped += 1
            continue

        # Temporarily disable jump validation to see raw match quality
        # if not validate_reading(t1_raw, t2_raw, prev_t1, prev_t2):
        #     print(f"  Frame {frame_no:5d} | t={timestamp:7.1f}s | REJECT: jump too large ({info})")
        #     skipped += 1
        #     continue

        t1 = t1_raw / 10.0
        t2 = t2_raw / 10.0
        prev_t1 = t1_raw
        prev_t2 = t2_raw

        readings.append((timestamp, t1, t2))
        success += 1
        print(f"  Frame {frame_no:5d} | t={timestamp:7.1f}s | T1={t1:6.1f}°C  T2={t2:6.1f}°C")

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "t1_C", "t2_C"])
        for ts, t1, t2 in readings:
            writer.writerow([f"{ts:.1f}", f"{t1:.1f}", f"{t2:.1f}"])

    print(f"\n{'='*50}")
    print(f"Total frames:  {total}")
    print(f"Successful:    {success} ({100*success/total:.1f}%)")
    print(f"Skipped:       {skipped} ({100*skipped/total:.1f}%)")
    print(f"Output: {output_csv}")


if __name__ == "__main__":
    main()
