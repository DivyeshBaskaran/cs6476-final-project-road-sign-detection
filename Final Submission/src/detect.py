"""Main pipeline: image in, {name: location} dict + annotated image out.

Runs two independent detection paths on the same image: road signs
(propose_candidates + shape verification + sign classifier) and traffic
lights (propose_light_candidates + light classifier), merging results into
one dictionary. Light keys are prefixed trafficLight_ to avoid colliding
with sign tags of the same name (e.g. sign "stop" vs. light "stop").
"""

import os

import cv2
import joblib
import numpy as np

from src import segmentation, shape_features
from src.classifier import BACKGROUND_LABEL, predict_proba
from src.eval_utils import nms

_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
SIGN_MODEL_PATH = os.path.join(_MODELS_DIR, "sign_classifier.pkl")
LIGHT_MODEL_PATH = os.path.join(_MODELS_DIR, "light_classifier.pkl")
MIN_CONFIDENCE = 0.4
LIGHT_MIN_CONFIDENCE = 0.4
LIGHT_LABEL_PREFIX = "trafficLight_"

_model_cache = {}


def _load_cached(path):
    if path not in _model_cache:
        _model_cache[path] = joblib.load(path)
    return _model_cache[path]


def load_model(path=SIGN_MODEL_PATH):
    return _load_cached(path)


def load_light_model(path=LIGHT_MODEL_PATH):
    return _load_cached(path)


def _crop_with_margin(image, x, y, w, h, margin_frac=0.1):
    img_h, img_w = image.shape[:2]
    mx, my = int(w * margin_frac), int(h * margin_frac)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(img_w, x + w + mx), min(img_h, y + h + my)
    return image[y1:y2, x1:x2]


def _detect_signs(image, model, min_confidence):
    candidates = segmentation.propose_candidates(image)
    detections = []
    for box in candidates:
        x, y, w, h = box
        crop = _crop_with_margin(image, x, y, w, h)
        if crop.size == 0:
            continue
        passes, _, _ = shape_features.verify_shape(crop)
        if not passes:
            continue
        feat = shape_features.extract_features(crop)
        probs = predict_proba(model, feat)
        label = max(probs, key=probs.get)
        score = probs[label]
        if label == BACKGROUND_LABEL or score < min_confidence:
            continue
        detections.append((box, label, score))
    return nms(detections, iou_thresh=0.3, class_agnostic=True)


def _detect_lights(image, model, min_confidence):
    # No shape_features.verify_shape here: that filter targets sign polygon
    # families (octagon/triangle/diamond/...); propose_light_candidates
    # already applies its own circularity check suited to round lamps.
    candidates = segmentation.propose_light_candidates(image)
    detections = []
    for box in candidates:
        x, y, w, h = box
        crop = image[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        feat = shape_features.extract_light_features(crop)
        probs = predict_proba(model, feat)
        label = max(probs, key=probs.get)
        score = probs[label]
        if label == BACKGROUND_LABEL or score < min_confidence:
            continue
        detections.append((box, LIGHT_LABEL_PREFIX + label, score))
    return nms(detections, iou_thresh=0.3, class_agnostic=True)


def process_image(image, model=None, light_model=None,
                   min_confidence=MIN_CONFIDENCE, light_min_confidence=LIGHT_MIN_CONFIDENCE):
    """Run the full sign + traffic-light detection pipeline on a single BGR
    image array.

    Returns:
        results: dict mapping a unique label -> (x, y, w, h). Sign labels
            are the raw tag (e.g. "stop"); light labels are prefixed
            "trafficLight_" (e.g. "trafficLight_stop"). When the same label
            appears more than once, keys are suffixed _2, _3, ... to stay
            distinct while still returning a flat dict as specified.
        annotated_image: copy of image with boxes/labels drawn on it (signs
            in green, traffic lights in blue).
    """
    if model is None:
        model = load_model()
    if light_model is None:
        light_model = load_light_model()

    sign_detections = _detect_signs(image, model, min_confidence)
    light_detections = _detect_lights(image, light_model, light_min_confidence)

    results = {}
    label_counts = {}
    for box, label, score in sign_detections + light_detections:
        label_counts[label] = label_counts.get(label, 0) + 1
        key = label if label_counts[label] == 1 else f"{label}_{label_counts[label]}"
        results[key] = tuple(box)

    annotated_image = draw_annotations(image, sign_detections, light_detections)
    return results, annotated_image


def draw_annotations(image, sign_detections, light_detections=()):
    """Draw bounding boxes with labels on a dark-background text patch for
    readability, as recommended by the project spec. Signs are drawn in
    green, traffic lights in blue, so the two object types stay visually
    distinct in the output image.
    """
    annotated = image.copy()
    for detections, color in ((sign_detections, (0, 255, 0)), (light_detections, (255, 180, 0))):
        for (x, y, w, h), label, score in detections:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            text = f"{label} ({score:.2f})"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(y - 6, th + 4)
            cv2.rectangle(annotated, (x, ty - th - 4), (x + tw + 4, ty + 2), (0, 0, 0), -1)
            cv2.putText(annotated, text, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return annotated
