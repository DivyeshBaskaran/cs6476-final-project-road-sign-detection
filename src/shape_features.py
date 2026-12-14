"""Shape verification and feature extraction for sign candidates.

US road signs (MUTCD) are drawn from a small set of regular polygon
families: octagon (stop), downward triangle (yield), diamond/rotated-square
(most warning signs), pentagon (school), and rectangle (regulatory signs,
speed limits). verify_shape rejects candidates whose dominant contour is not
plausibly one of these, mainly the highly irregular, non-convex contours
typical of foliage, which otherwise pass the color/size filters in
segmentation.py.
"""

import cv2
import numpy as np

# Loose by design: shape regularity alone is a weak discriminator here, since
# windows, grilles, and building edges are often as convex/regular as signs.
# These thresholds only reject the most degenerate non-polygon shapes;
# regularity_score is passed to the classifier as a feature instead.
MIN_CONVEXITY = 0.5    # contour area / convex hull area
MAX_ANGLE_STD = 60.0    # degrees; stddev of interior angles, regular polygons are low


def _polygon_angles(approx):
    """Interior angles (degrees) at each vertex of a polygon contour."""
    pts = approx.reshape(-1, 2).astype(float)
    n = len(pts)
    angles = []
    for i in range(n):
        p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[(i + 1) % n]
        v1, v2 = p_prev - p_cur, p_next - p_cur
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm == 0:
            continue
        cos_angle = np.clip(np.dot(v1, v2) / norm, -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cos_angle)))
    return angles


def _largest_contour(gray_crop):
    edges = cv2.Canny(gray_crop, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def shape_family(n_vertices):
    return {3: "triangle", 4: "quad", 5: "pentagon"}.get(n_vertices, "polygon" if n_vertices <= 10 else "irregular")


def shape_descriptors(crop):
    """Core shape measurements shared by verify_shape and extract_features.

    Returns dict with n_vertices, convexity, angle_std, regularity_score.
    A crop with no usable contour returns zeroed-out/worst-case values.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    contour = _largest_contour(gray)
    if contour is None or cv2.contourArea(contour) < 10:
        return {"n_vertices": 0, "convexity": 0.0, "angle_std": 180.0, "regularity_score": 0.0}

    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    convexity = area / hull_area if hull_area > 0 else 0.0

    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
    n_vertices = len(approx)

    if n_vertices >= 3:
        angles = _polygon_angles(approx)
        angle_std = float(np.std(angles)) if angles else 180.0
    else:
        angle_std = 180.0

    angle_score = max(0.0, 1.0 - angle_std / MAX_ANGLE_STD)
    regularity_score = 0.5 * convexity + 0.5 * angle_score

    return {
        "n_vertices": n_vertices,
        "convexity": convexity,
        "angle_std": angle_std,
        "regularity_score": regularity_score,
    }


def verify_shape(crop):
    """Check whether a candidate crop's dominant contour plausibly matches a
    regular sign shape.

    Returns (passes: bool, shape_label: str, regularity_score: float) where
    regularity_score in [0, 1] combines convexity and interior-angle
    consistency (1.0 = perfectly regular convex polygon). A crop with no
    usable contour returns (False, "none", 0.0).
    """
    d = shape_descriptors(crop)
    if d["n_vertices"] == 0:
        return False, "none", 0.0
    passes = (
        3 <= d["n_vertices"] <= 10
        and d["convexity"] >= MIN_CONVEXITY
        and d["angle_std"] <= MAX_ANGLE_STD
    )
    return passes, shape_family(d["n_vertices"]), d["regularity_score"]


# Canonical crop size features are computed on, so HOG/LBP/Hu-moment
# descriptors are a fixed length regardless of a candidate box's raw size.
FEATURE_CROP_SIZE = (32, 32)

_HOG = cv2.HOGDescriptor(
    _winSize=FEATURE_CROP_SIZE,
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def _lbp_histogram(gray, n_bins=256):
    """Basic (non-uniform) 8-neighbor, radius-1 local binary pattern
    histogram (Ojala et al., "Multiresolution Gray-Scale and Rotation
    Invariant Texture Classification with Local Binary Patterns", 2002).
    Vectorized over the image instead of a per-pixel Python loop.
    """
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = g[1 + dy:1 + dy + center.shape[0], 1 + dx:1 + dx + center.shape[1]]
        code |= ((neighbor >= center).astype(np.uint8)) << bit
    hist, _ = np.histogram(code, bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    return hist / max(hist.sum(), 1.0)


def _color_histogram(crop_bgr, h_bins=8, s_bins=4, v_bins=4):
    """Concatenated 1D HSV histograms (not a joint 3D histogram, for a
    compact fixed-length descriptor). Zeroed out upstream when the image's
    saturation is too low to be informative.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [v_bins], [0, 256]).flatten()
    hist = np.concatenate([h_hist, s_hist, v_hist])
    return hist / max(hist.sum(), 1.0)


def extract_features(candidate_image):
    """Feature vector for a cropped candidate region: HOG + Hu moments +
    LBP histogram + HSV color histogram + shape descriptors. Fixed length
    regardless of the crop's original size (all size-dependent descriptors
    are computed on a canonical FEATURE_CROP_SIZE resize).
    """
    gray_full = cv2.cvtColor(candidate_image, cv2.COLOR_BGR2GRAY) if candidate_image.ndim == 3 else candidate_image
    resized_gray = cv2.resize(gray_full, FEATURE_CROP_SIZE)

    hog = _HOG.compute(resized_gray).flatten()

    moments = cv2.moments(resized_gray)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

    lbp_hist = _lbp_histogram(resized_gray)

    if candidate_image.ndim == 3:
        hsv_mean_sat = cv2.cvtColor(candidate_image, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
        if hsv_mean_sat >= 20.0:  # matches segmentation.MIN_USABLE_SATURATION
            resized_bgr = cv2.resize(candidate_image, FEATURE_CROP_SIZE)
            color_hist = _color_histogram(resized_bgr)
        else:
            color_hist = np.zeros(8 + 4 + 4, dtype=np.float32)
    else:
        color_hist = np.zeros(8 + 4 + 4, dtype=np.float32)

    shape = shape_descriptors(candidate_image)
    shape_vec = np.array([
        shape["n_vertices"] / 10.0,
        shape["convexity"],
        shape["angle_std"] / 180.0,
        shape["regularity_score"],
    ], dtype=np.float32)

    return np.concatenate([hog, hu_log, lbp_hist, color_hist, shape_vec]).astype(np.float32)


def extract_light_features(crop_bgr):
    """Compact, color/brightness-focused feature vector for traffic-light
    lamp crops.

    A lamp's state is conveyed almost entirely by color and brightness, not
    texture, so this targets the lamp directly: a whole-crop HSV histogram
    plus the mean color/brightness of just the crop's brightest pixels (an
    approximation of the lamp, robust to how much of the crop is housing).
    """
    resized = cv2.resize(crop_bgr, FEATURE_CROP_SIZE)
    hist = _color_histogram(resized, h_bins=12, s_bins=6, v_bins=6)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    bright_thresh = np.percentile(v_ch, 90)
    bright_mask = v_ch >= bright_thresh
    if bright_mask.sum() > 0:
        bright_h = h_ch[bright_mask].mean() / 180.0
        bright_s = s_ch[bright_mask].mean() / 255.0
        bright_v = v_ch[bright_mask].mean() / 255.0
    else:
        bright_h = bright_s = bright_v = 0.0

    bright_u8 = bright_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(bright_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if perimeter > 0:
            circularity = min(4 * np.pi * area / (perimeter ** 2), 1.0)

    extra = np.array([
        bright_h, bright_s, bright_v,
        v_ch.mean() / 255.0, v_ch.max() / 255.0,
        circularity,
    ], dtype=np.float32)
    return np.concatenate([hist, extra]).astype(np.float32)
