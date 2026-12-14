"""Candidate region proposal for road sign detection.

Three candidate sources, merged and de-duplicated by propose_candidates:

  1. Stable intensity regions: simplified MSER (Matas et al. 2002), sweeping
     intensity thresholds and tracking connected components whose area stays
     nearly constant over a range of thresholds. Color-independent.
  2. Edge/contour polygon candidates: Canny + contour polygon approximation,
     filtered by plausible sign size/aspect ratio.
  3. Color-blob candidates: HSV thresholding for red/yellow/blue/white sign
     colors, only attempted when saturation is high enough to be usable.

All return axis-aligned boxes (x, y, w, h).
"""

import cv2
import numpy as np

# Plausible sign size as a fraction of image area / dimensions, used to prune
# candidates that are obviously too small (noise) or too large (sky, road).
MIN_BOX_FRACTION = 0.0003   # ~15x15 px on a 704x480 frame
MAX_BOX_FRACTION = 0.08
MIN_ASPECT = 0.35
MAX_ASPECT = 2.0

# Below this mean HSV saturation, color thresholding is unreliable and skipped.
MIN_USABLE_SATURATION = 20.0


def _size_ok(w, h, img_w, img_h):
    area_frac = (w * h) / float(img_w * img_h)
    if not (MIN_BOX_FRACTION <= area_frac <= MAX_BOX_FRACTION):
        return False
    aspect = w / float(h)
    return MIN_ASPECT <= aspect <= MAX_ASPECT


def _stable_regions(gray, thresholds=range(10, 245, 8), max_track_gap=1,
                     min_track_len=3, stability_tol=0.25, min_iou=0.3):
    """Simplified MSER-style stable-region detector.

    A THRESH_BINARY_INV foreground mask only grows as the threshold rises,
    so components are linked across thresholds by bbox IoU (greedy max-IoU
    assignment) rather than centroid distance: a growing region's bbox
    overlaps its earlier self even as its centroid drifts. A track becomes
    a candidate where its area is stable for at least `min_track_len` steps.
    """
    h, w = gray.shape
    tracks = []  # list of dicts: {'history': [{'bbox','area'}, ...], 'gap': int}

    for t in thresholds:
        _, binary = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        current = []
        for i in range(1, n):  # skip background label 0
            x, y, bw, bh, area = stats[i]
            if area < 20:
                continue
            current.append({"bbox": (x, y, bw, bh), "area": area})

        # Greedy max-IoU assignment between existing tracks and this step's components.
        pairs = []
        for ti, track in enumerate(tracks):
            last_bbox = track["history"][-1]["bbox"]
            for ci, cand in enumerate(current):
                iou = _iou(last_bbox, cand["bbox"])
                if iou >= min_iou:
                    pairs.append((iou, ti, ci))
        pairs.sort(reverse=True)

        matched_tracks, matched_current = set(), set()
        for iou, ti, ci in pairs:
            if ti in matched_tracks or ci in matched_current:
                continue
            tracks[ti]["history"].append(current[ci])
            tracks[ti]["gap"] = 0
            matched_tracks.add(ti)
            matched_current.add(ci)

        for ti, track in enumerate(tracks):
            if ti not in matched_tracks:
                track["gap"] += 1

        tracks = [tr for tr in tracks if tr["gap"] <= max_track_gap]
        for ci, cand in enumerate(current):
            if ci not in matched_current:
                tracks.append({"history": [cand], "gap": 0})

    candidates = []
    for tr in tracks:
        hist = tr["history"]
        if len(hist) < min_track_len:
            continue
        areas = np.array([pt["area"] for pt in hist], dtype=float)
        # Growth rate at i = (area[i+1]-area[i-1])/area[i]; take the flattest
        # point of the track's area curve and accept it under `stability_tol`.
        if len(areas) < 3:
            continue
        growth = np.abs(areas[2:] - areas[:-2]) / np.maximum(areas[1:-1], 1.0)
        best_i = int(np.argmin(growth))
        if growth[best_i] <= stability_tol:
            x, y, bw, bh = hist[best_i + 1]["bbox"]
            if _size_ok(bw, bh, w, h):
                candidates.append((x, y, bw, bh))
    return candidates


def _contour_candidates(gray, is_low_saturation=True):
    """Canny edges -> contours -> polygon approximation, filtered by size.

    Preprocessing depends on saturation: on near-grayscale sources,
    histogram equalization plus median-based auto-Canny thresholds perform
    best. On color sources, equalization amplifies noise instead, so fixed
    Canny thresholds on the raw channel work better.
    """
    h, w = gray.shape
    if is_low_saturation:
        g = cv2.equalizeHist(gray)
        med = np.median(g)
        lo = int(max(0, 0.66 * med))
        hi = int(min(255, 1.33 * med))
    else:
        g = gray
        lo, hi = 50, 150
    edges = cv2.Canny(g, lo, hi)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not _size_ok(bw, bh, w, h):
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)
        # Sign shapes: triangle=3, diamond/rect=4, pentagon=5, octagon=8,
        # circle approximated by many vertices; reject very irregular polygons.
        if 3 <= len(approx) <= 10:
            candidates.append((x, y, bw, bh))
    return candidates


def _color_candidates(image):
    """HSV-threshold blob candidates for red/yellow/blue/white sign colors.

    Skipped entirely when the image's mean saturation is too low to carry
    reliable color information.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if hsv[:, :, 1].mean() < MIN_USABLE_SATURATION:
        return []

    h, w = image.shape[:2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    red_mask = (((h_ch <= 10) | (h_ch >= 170)) & (s_ch > 80) & (v_ch > 50))
    yellow_mask = ((h_ch >= 18) & (h_ch <= 35) & (s_ch > 80) & (v_ch > 80))
    blue_mask = ((h_ch >= 95) & (h_ch <= 130) & (s_ch > 60) & (v_ch > 50))

    candidates = []
    for mask in (red_mask, yellow_mask, blue_mask):
        mask_u8 = (mask.astype(np.uint8)) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 20:
                continue
            if _size_ok(bw, bh, w, h):
                candidates.append((x, y, bw, bh))
    return candidates


def _iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union


def _dedupe(boxes, iou_thresh=0.6):
    """Collapse near-duplicate boxes from different candidate sources,
    keeping the first (largest-area-first) box in each overlap cluster.
    """
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for box in boxes:
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


# A lit lamp is a small, nearly circular, highly saturated and bright blob,
# unlike a sign. Bounds set from the light dataset's own annotation sizes.
LIGHT_MIN_AREA = 40
LIGHT_MAX_AREA = 6000
LIGHT_MIN_ASPECT = 0.4
LIGHT_MAX_ASPECT = 1.8
LIGHT_MIN_CIRCULARITY = 0.5  # 4*pi*area/perimeter^2; 1.0 = perfect circle

# HSV thresholding only finds the bright glow core, smaller than the
# annotated housing box; expand by a factor calibrated against matched
# training lamps.
LIGHT_BOX_EXPAND_W = 3.0
LIGHT_BOX_EXPAND_H = 4.6


def propose_light_candidates(image):
    """Candidate boxes for lit traffic-light lamps: bright, saturated,
    roughly circular red/yellow/green blobs, found via HSV thresholding
    (tuned for a glowing lamp, not the duller/larger sign colors) followed
    by a circularity check on each blob's contour.
    """
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    red_mask = (((h_ch <= 10) | (h_ch >= 170)) & (s_ch > 120) & (v_ch > 180))
    yellow_mask = ((h_ch >= 15) & (h_ch <= 35) & (s_ch > 120) & (v_ch > 180))
    # Wide hue band: "go" lamps in this dataset often render cyan-ish rather
    # than pure green.
    green_mask = ((h_ch >= 40) & (h_ch <= 100) & (s_ch > 100) & (v_ch > 180))

    candidates = []
    for mask in (red_mask, yellow_mask, green_mask):
        mask_u8 = (mask.astype(np.uint8)) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not (LIGHT_MIN_AREA <= area <= LIGHT_MAX_AREA):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = bw / float(bh)
            if not (LIGHT_MIN_ASPECT <= aspect <= LIGHT_MAX_ASPECT):
                continue
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < LIGHT_MIN_CIRCULARITY:
                continue
            cx, cy = x + bw / 2.0, y + bh / 2.0
            ew, eh = bw * LIGHT_BOX_EXPAND_W, bh * LIGHT_BOX_EXPAND_H
            ex = int(max(0, cx - ew / 2.0))
            ey = int(max(0, cy - eh / 2.0))
            ew = int(min(w - ex, ew))
            eh = int(min(h - ey, eh))
            candidates.append((ex, ey, ew, eh))

    return _dedupe(candidates, iou_thresh=0.4)


def propose_candidates(image, use_stable_regions=False):
    """Return a de-duplicated list of candidate bounding boxes (x, y, w, h).

    Merges contour/shape and color-blob candidates. `_stable_regions` (the
    MSER-style detector) is implemented but off by default: dense background
    clutter absorbs candidate regions before they reach a stable plateau, so
    it measures ~0% recall on this dataset. Pass use_stable_regions=True to
    include it anyway.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    if image.ndim == 3:
        mean_saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
    else:
        mean_saturation = 0.0
    is_low_saturation = mean_saturation < MIN_USABLE_SATURATION

    candidates = []
    if use_stable_regions:
        candidates += _stable_regions(cv2.equalizeHist(gray))
    candidates += _contour_candidates(gray, is_low_saturation=is_low_saturation)
    if image.ndim == 3 and not is_low_saturation:
        candidates += _color_candidates(image)

    return _dedupe(candidates)
