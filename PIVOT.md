# Thermometer OCR: Status Report & Pivot Recommendation

## What We Were Trying To Do

Read two temperatures (top and bottom) from a dual-display thermometer using computer vision, replicating the approach that worked for the Wavetek multimeter.

## What We Tried (10 approaches)

### 1. Direct port of the multimeter approach (Otsu + 7-segment recognition)
- **Result: ~8% success rate**
- The multimeter used HSV color-based display detection (yellow LCD). The thermometer has a grayscale LCD, so display detection failed frequently.
- When the display was found, horizontal projection to split into two rows was fragile.

### 2-4. Thresholding variations (adaptive, combined, morphological)
- **Result: 1-3% success rate**
- Tried adaptive thresholding, Otsu + adaptive intersection, and various morphological operations.
- The fundamental problem: any threshold that captures the bright digits also captures the bright housing/edges around the LCD.

### 5. Background subtraction (the breakthrough for image cleaning)
- **Result: Image quality was excellent, but digit segmentation still failed**
- Subtracting a heavily blurred version of the image from the original isolates locally-bright features. Uniform bright areas (housing) cancel out, while digits on the dark LCD stand out.
- This produced the cleanest binary images of all approaches — digits were clearly visible with minimal noise.
- However, extracting individual digits from the clean binary remained unsolved.

### 6-8. Digit segmentation attempts
- **Vertical projection**: Couldn't find inter-digit gaps because the horizontal bars of seven-segment digits bridge between adjacent digits (vertical projection never drops to zero between "22")
- **X-proximity clustering**: Merged all digits in a row into one blob (gaps between digits are similar size to gaps between segments within a digit)
- **Fixed-pitch column division**: Column boundaries didn't align because content bounds included non-digit elements (TYPE:K text, °C symbols)
- **Vertical morphological opening**: Promising idea (remove horizontal bars to expose inter-digit gaps), but gap-width distribution wasn't bimodal enough to reliably classify inter-digit vs intra-digit gaps

### 9. Template matching (best result)
- **Result: ~25% success rate (both rows read), ~50% for bottom row alone**
- Generated synthetic seven-segment digit templates and slid them across each row
- This bypassed the segmentation problem entirely — templates implicitly define digit boundaries
- Frame 308 correctly read as T1=22.3°C, T2=30.3°C
- Bottom row readings (34.5-35.7°C) were plausible and consistent across many frames
- **Main failure modes:**
  - Synthetic templates don't match real digit shapes well (different segment thickness, proportions, blur)
  - Digits "1" and "7" matched too easily as false positives (fewer segments = less to mismatch)
  - Top row (larger digits) had lower success than bottom row
  - Scores were low (0.3-0.6 correlation) suggesting poor template-to-reality match

### 10. Hybrid (template positioning + 7-segment reading)
- **Result: ~4% success rate**
- Used "8" template to find digit positions, then 7-segment analysis to read them
- Positioning was too imprecise — extracted regions didn't align with actual digits, so segment analysis failed

## The Core Problem

The multimeter task was easier because:
1. The LCD had a distinctive yellow/orange color for reliable detection
2. Digits were large relative to the display, well-separated, high contrast
3. Only one row of digits to read

The thermometer task is harder because:
1. **No color cue** — grayscale LCD on grayscale housing
2. **Two rows** of different-sized digits that must both be read
3. **Seven-segment digits touch** — horizontal bars bridge adjacent digits, making segmentation with 1D methods impossible
4. **Variable framing** — thermometer moves significantly between frames, sometimes partially out of frame
5. **Shadows** — heavy shadows affect large portions of the display
6. **Non-digit content** — TYPE:K label, °C markers, and frame edges pollute detection

## What We Achieved

- **Background subtraction works excellently** — cleanly isolates digit segments with minimal noise
- **Row detection works** on most frames (~85% of frames have two identifiable rows)
- **Template matching** is the most promising digit-reading approach, achieving ~25% success
- The bottom temperature (T2) reads correctly more often than the top (T1)

## Recommended Pivot: Claude Vision API

Instead of classical CV, send each cleaned frame image to Claude's vision model via the API. Claude can:
- Directly read seven-segment displays (it understands them natively)
- Handle varying sizes, positions, and shadows
- Distinguish digits from annotations (TYPE:K, °C)
- Detect and skip invalid frames (transitions, blanks)

### Implementation plan
1. Keep the background subtraction preprocessing (it produces clean images)
2. Keep the horizontal projection row detection
3. Crop each row and send to Claude's vision API with a prompt like:
   *"Read the seven-segment number in this image. Return just the digits, or SKIP if unclear."*
4. Parse the API response and build the CSV

### Trade-offs
- **Cost**: ~$0.01-0.03 per frame (vision API pricing), ~$15-50 for the full dataset at 10fps
- **Speed**: ~1-2 seconds per frame (API latency), vs milliseconds for local CV
- **Accuracy**: Expected to be much higher (>90%) based on Claude's vision capabilities
- **Reliability**: No fragile thresholding or template matching to tune

### Alternative pivots
- **Train a CNN digit classifier** on manually labeled examples from this display — high effort but fast at inference
- **Use ssocr more aggressively** with better preprocessing and per-row cropping
- **Manually label a few frames** to create digit templates extracted from the actual display (rather than synthetic ones)

## Files

- `src/read_thermometer.py` — current best attempt (template matching approach)
- `selection/` — 153 sample frames (edge cases overrepresented)
- `output/thermo_debug/` — debug visualizations for each frame
- `output/temperature_readings.csv` — results from latest run
