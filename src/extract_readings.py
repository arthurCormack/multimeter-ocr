"""
Extract voltage readings from multimeter video using OpenCV
with custom 7-segment digit recognition.
Target: Wavetek 85XT multimeter, 4-digit LCD, DC voltage (X.XXX format).
"""

import csv
import os
import subprocess

import cv2
import numpy as np


# 7-segment patterns: (a, b, c, d, e, f, g) -> digit
#  aaa
# f   b
#  ggg
# e   c
#  ddd
SEGMENT_PATTERNS = {
    '0': (1,1,1,1,1,1,0),
    '1': (0,1,1,0,0,0,0),
    '2': (1,1,0,1,1,0,1),
    '3': (1,1,1,1,0,0,1),
    '4': (0,1,1,0,0,1,1),
    '5': (1,0,1,1,0,1,1),
    '6': (1,0,1,1,1,1,1),
    '7': (1,1,1,0,0,0,0),
    '8': (1,1,1,1,1,1,1),
    '9': (1,1,1,1,0,1,1),
}


def extract_frames(video_path, fps=2):
    out_dir = "/app/output/frames"
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={fps}",
        f"{out_dir}/frame_%05d.png"
    ], capture_output=True, check=True)
    frames = sorted(
        os.path.join(out_dir, f)
        for f in os.listdir(out_dir)
        if f.endswith(".png")
    )
    print(f"Extracted {len(frames)} frames at {fps} fps")
    return frames


def find_display_region(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([15, 20, 140]), np.array([45, 180, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    img_area = img.shape[0] * img.shape[1]
    if area < img_area * 0.02 or area > img_area * 0.5:
        return None
    return cv2.boundingRect(largest)


def make_clean_threshold(img, roi):
    """Create a clean binary image of the LCD digits."""
    x, y, w, h = roi
    x1 = x + int(w * 0.15)
    y1 = y + int(h * 0.15)
    x2 = x + int(w * 0.95)
    y2 = y + int(h * 0.92)

    crop = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    scale = max(1, 300 // gray.shape[0])
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gh, gw = gray.shape

    # CLAHE + Otsu
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Clear border
    margin = 15
    thresh[:margin, :] = 0
    thresh[gh-margin:, :] = 0
    thresh[:, :margin] = 0
    thresh[:, gw-margin:] = 0

    # Remove large components (border) and wide horizontal lines
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        if area > gh * gw * 0.12 or cw > gw * 0.5:
            thresh[labels == i] = 0

    # Morphological opening to remove ghost segments
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return thresh, crop


def find_digit_bboxes(thresh):
    """Find digit bounding boxes using contour clustering."""
    h, w = thresh.shape
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = [cv2.boundingRect(c) for c in contours]

    # Separate decimal dots from digit segments
    digit_parts = []
    decimal_dots = []
    for bx, by, bw, bh in bboxes:
        area = bw * bh
        if area < 30:
            continue
        if bw < w * 0.06 and bh < h * 0.06 and by > h * 0.55:
            decimal_dots.append((bx, by, bw, bh))
        elif area >= 80:
            digit_parts.append((bx, by, bw, bh))

    if not digit_parts:
        return [], set()

    digit_parts.sort(key=lambda b: b[0])

    # Cluster by x-proximity
    clusters = []
    for bbox in digit_parts:
        bx, by, bw, bh = bbox
        merged = False
        for cluster in clusters:
            for cx, cy, cw, ch in cluster:
                if bx < cx + cw + 12 and bx + bw > cx - 12:
                    cluster.append(bbox)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            clusters.append([bbox])

    # Convert clusters to bounding boxes
    digit_bbs = []
    for cluster in clusters:
        xs = min(b[0] for b in cluster)
        ys = min(b[1] for b in cluster)
        xe = max(b[0] + b[2] for b in cluster)
        ye = max(b[1] + b[3] for b in cluster)
        digit_bbs.append((xs, ys, xe - xs, ye - ys))

    digit_bbs.sort(key=lambda b: b[0])

    # Filter tiny fragments
    if digit_bbs:
        med_h = np.median([b[3] for b in digit_bbs])
        digit_bbs = [b for b in digit_bbs if b[3] > med_h * 0.3]

    # Keep at most 5, prefer tallest
    if len(digit_bbs) > 5:
        digit_bbs.sort(key=lambda b: b[3], reverse=True)
        digit_bbs = sorted(digit_bbs[:5], key=lambda b: b[0])

    # Find decimal positions
    decimal_after = set()
    for dx, dy, dw, dh in decimal_dots:
        dot_cx = dx + dw // 2
        best_idx = -1
        best_dist = 999
        for i, (bx, by, bbw, bbh) in enumerate(digit_bbs):
            dist = abs(dot_cx - (bx + bbw))
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if 0 <= best_idx < len(digit_bbs) - 1:
            decimal_after.add(best_idx)

    return digit_bbs, decimal_after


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
    """Recognize using self-normalizing threshold with fallback."""
    seg_names = 'abcdefg'
    densities = {name: check_segment(digit_img, name) for name in seg_names}

    vals = list(densities.values())
    max_d = max(vals)
    if max_d < 0.05:
        return '?', densities, 0.0

    # Gap-based threshold: sort densities and find largest gap to separate ON/OFF
    sorted_vals = sorted(vals)
    best_gap = 0
    best_gap_threshold = max_d * 0.55  # fallback
    for k in range(len(sorted_vals) - 1):
        gap = sorted_vals[k + 1] - sorted_vals[k]
        if gap > best_gap:
            best_gap = gap
            best_gap_threshold = (sorted_vals[k] + sorted_vals[k + 1]) / 2.0

    # Use gap-based threshold if the gap is significant, otherwise fallback
    if best_gap > 0.08:
        threshold = best_gap_threshold
    else:
        threshold = max_d * 0.55
    threshold = max(threshold, 0.12)

    segments = tuple(1 if densities[name] > threshold else 0 for name in seg_names)

    # Exact match check
    for digit, pattern in SEGMENT_PATTERNS.items():
        if segments == pattern:
            on_segs = [densities[seg_names[j]] for j in range(7) if pattern[j] == 1]
            off_segs = [densities[seg_names[j]] for j in range(7) if pattern[j] == 0]
            contrast = (np.mean(on_segs) if on_segs else 0) - (np.mean(off_segs) if off_segs else 0)
            return digit, densities, contrast + 1.0

    # No exact match: find best by hamming distance, break ties by density match
    best_digit = '?'
    best_hamming = 999
    best_score = -999

    for digit, pattern in SEGMENT_PATTERNS.items():
        hamming = sum(1 for j in range(7) if segments[j] != pattern[j])
        # Density-based score for tiebreaking
        score = sum(densities[seg_names[j]] if pattern[j] == 1 else (1.0 - densities[seg_names[j]])
                    for j in range(7))

        if hamming < best_hamming or (hamming == best_hamming and score > best_score):
            best_hamming = hamming
            best_score = score
            best_digit = digit

    # Reject if too many mismatches
    if best_hamming > 2:
        return '?', densities, best_score - best_hamming

    return best_digit, densities, best_score - best_hamming * 0.5


def read_display(thresh, debug_path=None):
    """Read the full display value."""
    digit_bbs, decimal_after = find_digit_bboxes(thresh)

    if len(digit_bbs) < 3:
        return None, []

    digit_info = []
    chars = []

    for dx, dy, dw, dh in digit_bbs:
        # Small padding
        pad = 3
        x1 = max(0, dx - pad)
        y1 = max(0, dy - pad)
        x2 = min(thresh.shape[1], dx + dw + pad)
        y2 = min(thresh.shape[0], dy + dh + pad)
        digit_img = thresh[y1:y2, x1:x2]

        char, densities, score = recognize_digit(digit_img)
        digit_info.append((char, densities, score, (x1, y1, x2, y2)))
        chars.append(char)

    # Build text: always use X.XXX format (decimal after first digit)
    # The Wavetek 85XT on 2V DC range always shows X.XXX
    if len(chars) >= 4:
        text = chars[0] + "." + "".join(chars[1:4])
    elif len(chars) == 3:
        text = chars[0] + "." + chars[1] + chars[2]
    else:
        text = "".join(chars)

    if debug_path:
        vis = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        for char, _, score, (x1, y1, x2, y2) in digit_info:
            color = (0, 255, 0) if char != '?' else (0, 0, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{char}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(debug_path, vis)

    return text, digit_info


def parse_voltage(text):
    if not text or '?' in text:
        return None
    try:
        value = float(text)
        if value > 20:
            return None
        return value
    except ValueError:
        return None


def main():
    video_path = "/app/IMG_3052.mov"
    output_csv = "/app/output/voltage_readings.csv"
    debug_dir = "/app/output/debug"
    os.makedirs("/app/output", exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    fps = 2
    frames = extract_frames(video_path, fps=fps)

    readings = []
    last_roi = None

    for i, frame_path in enumerate(frames):
        timestamp = i / fps
        img = cv2.imread(frame_path)
        if img is None:
            continue

        roi = find_display_region(img)
        if roi is None:
            roi = last_roi
        if roi is None:
            print(f"  Frame {i}: could not find display")
            continue
        last_roi = roi

        thresh, crop = make_clean_threshold(img, roi)
        text, digit_info = read_display(thresh, debug_path=f"{debug_dir}/frame_{i:03d}_annotated.png")
        voltage = parse_voltage(text)

        n_digits = len(digit_info)
        status = f"{voltage:.3f}V" if voltage is not None else "FAILED"
        print(f"  Frame {i:3d} | t={timestamp:6.2f}s | d={n_digits} | text={str(text):>10s} | {status}")

        if voltage is None and digit_info:
            for d_idx, (char, dens, score, _) in enumerate(digit_info):
                segs = " ".join(f"{k}={v:.2f}" for k, v in dens.items())
                print(f"         digit {d_idx}: '{char}' ({score:.1f}) | {segs}")

        if voltage is not None:
            min_score = min(r[2] for r in digit_info) if digit_info else 0
            readings.append((timestamp, voltage, min_score))

    # Write CSV with confidence scores
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_s", "voltage_V", "min_digit_score"])
        for ts, v, min_score in readings:
            writer.writerow([f"{ts:.2f}", f"{v:.3f}", f"{min_score:.1f}"])

    print(f"\nDone! {len(readings)} readings from {len(frames)} frames")
    print(f"Output: {output_csv}")


if __name__ == "__main__":
    main()
