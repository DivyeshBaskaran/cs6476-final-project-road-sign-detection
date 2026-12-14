"""Classifiers for sign and traffic-light type (no pre-trained models).

Two independently-trained classifiers share this module: build_training_data
and train() build a sign classifier (35 sign classes + background);
build_light_training_data and train() build a traffic-light classifier
(go/stop/warning + background). detect.py merges their outputs.

Sign training data has three parts:
  1. Positive crops: ground-truth sign boxes (classes with >=20 instances,
     see dataset.MIN_CLASS_COUNT), with a small margin added.
  2. Plain negatives: random crops from archive2/negatives/.
  3. Hard negatives: candidates from segmentation.propose_candidates on
     training frames that don't overlap any ground-truth box. These survive
     the candidate stage, making them more informative than random crops.

Light training data uses the same positive/hard-negative strategy, but has
no dedicated negative-image set, so negatives come entirely from
propose_light_candidates hard-negative mining.
"""

import os
import random

import cv2
import numpy as np

from src.dataset import DATASET_ROOT, classes_above_threshold, video_folder_of
from src.segmentation import propose_candidates, propose_light_candidates
from src.shape_features import extract_features, extract_light_features
from src.eval_utils import iou_xywh, xyxy_to_xywh

BACKGROUND_LABEL = "background"
NEGATIVES_DIR = os.path.join(DATASET_ROOT, "negatives", "negativePics")


def _crop_with_margin(image, x1, y1, x2, y2, margin_frac=0.1):
    h, w = image.shape[:2]
    mx = int((x2 - x1) * margin_frac)
    my = int((y2 - y1) * margin_frac)
    cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
    cx2, cy2 = min(w, x2 + mx), min(h, y2 + my)
    return image[cy1:cy2, cx1:cx2]


def build_training_data(annotations, target_classes=None, n_plain_negatives=2000,
                         n_hard_negative_frames=400, max_hard_negatives=3000, seed=0):
    """Assemble (X, y) from an {image_path: boxes} annotation dict.

    Returns (X, y): X is (n_samples, n_features) float32, y is a list of
    string labels (sign tag or BACKGROUND_LABEL).
    """
    rng = random.Random(seed)
    if target_classes is None:
        target_classes = set(classes_above_threshold(annotations))
    else:
        target_classes = set(target_classes)

    features, labels = [], []

    # 1. Positive crops.
    image_cache = {}
    for path, boxes in annotations.items():
        for tag, x1, y1, x2, y2 in boxes:
            if tag not in target_classes:
                continue
            img = image_cache.get(path)
            if img is None:
                img = cv2.imread(path)
                image_cache[path] = img
            if img is None:
                continue
            crop = _crop_with_margin(img, x1, y1, x2, y2)
            if crop.size == 0:
                continue
            features.append(extract_features(crop))
            labels.append(tag)

    # 2. Plain negatives from the dedicated negatives/ folder.
    neg_files = [
        os.path.join(NEGATIVES_DIR, f)
        for f in os.listdir(NEGATIVES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    rng.shuffle(neg_files)
    n_added = 0
    for f in neg_files:
        if n_added >= n_plain_negatives:
            break
        img = cv2.imread(f)
        if img is None:
            continue
        h, w = img.shape[:2]
        bw, bh = rng.randint(20, 70), rng.randint(20, 70)
        if bw >= w or bh >= h:
            continue
        x = rng.randint(0, w - bw - 1)
        y = rng.randint(0, h - bh - 1)
        crop = img[y:y + bh, x:x + bw]
        features.append(extract_features(crop))
        labels.append(BACKGROUND_LABEL)
        n_added += 1

    # 3. Hard negatives: candidates from real training frames that don't
    # overlap any ground-truth box.
    frame_paths = list(annotations.keys())
    rng.shuffle(frame_paths)
    hard_negatives = []
    for path in frame_paths[:n_hard_negative_frames]:
        img = image_cache.get(path)
        if img is None:
            img = cv2.imread(path)
        if img is None:
            continue
        gt_xywh = [xyxy_to_xywh(x1, y1, x2, y2) for _, x1, y1, x2, y2 in annotations[path]]
        for x, y, w, h in propose_candidates(img):
            if all(iou_xywh((x, y, w, h), gt) < 0.1 for gt in gt_xywh):
                hard_negatives.append((path, x, y, w, h))
    rng.shuffle(hard_negatives)
    for path, x, y, w, h in hard_negatives[:max_hard_negatives]:
        img = image_cache.get(path)
        if img is None:
            img = cv2.imread(path)
        crop = img[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        features.append(extract_features(crop))
        labels.append(BACKGROUND_LABEL)

    X = np.stack(features).astype(np.float32)
    return X, labels


def build_light_training_data(annotations, n_hard_negative_frames=300,
                               max_hard_negatives=2000, seed=0):
    """Assemble (X, y) for the traffic-light classifier from an
    {image_path: [(base_tag, x1, y1, x2, y2), ...]} dict (light_dataset.py's
    format). No dedicated sign-free negative image set exists for this
    dataset, so negatives come entirely from hard-negative mining: candidate
    lamp-colored blobs (propose_light_candidates) that don't overlap any
    ground-truth light.
    """
    rng = random.Random(seed)
    features, labels = [], []
    image_cache = {}

    for path, boxes in annotations.items():
        for tag, x1, y1, x2, y2 in boxes:
            img = image_cache.get(path)
            if img is None:
                img = cv2.imread(path)
                image_cache[path] = img
            if img is None:
                continue
            crop = _crop_with_margin(img, x1, y1, x2, y2)
            if crop.size == 0:
                continue
            features.append(extract_light_features(crop))
            labels.append(tag)

    frame_paths = list(annotations.keys())
    rng.shuffle(frame_paths)
    hard_negatives = []
    for path in frame_paths[:n_hard_negative_frames]:
        img = image_cache.get(path)
        if img is None:
            img = cv2.imread(path)
        if img is None:
            continue
        gt_xywh = [xyxy_to_xywh(x1, y1, x2, y2) for _, x1, y1, x2, y2 in annotations[path]]
        for x, y, w, h in propose_light_candidates(img):
            if all(iou_xywh((x, y, w, h), gt) < 0.1 for gt in gt_xywh):
                hard_negatives.append((path, x, y, w, h))
    rng.shuffle(hard_negatives)
    for path, x, y, w, h in hard_negatives[:max_hard_negatives]:
        img = image_cache.get(path)
        if img is None:
            img = cv2.imread(path)
        crop = img[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        features.append(extract_light_features(crop))
        labels.append(BACKGROUND_LABEL)

    X = np.stack(features).astype(np.float32)
    return X, labels


def train(X, y, n_estimators=300):
    """Train a RandomForestClassifier. Tree splits don't need feature
    scaling, so this tolerates the mixed-scale feature vector (HOG/LBP/color
    histograms alongside log-transformed Hu moments) without a scaler;
    class_weight='balanced' handles the background/sign class imbalance.
    """
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        n_jobs=-1,
        random_state=0,
    )
    clf.fit(X, y)
    return clf


def predict(model, feature_vector):
    """Return the predicted sign class name (or BACKGROUND_LABEL) for a
    single feature vector."""
    return model.predict(feature_vector.reshape(1, -1))[0]


def predict_proba(model, feature_vector):
    """Return dict: class_name -> probability for a single feature vector."""
    probs = model.predict_proba(feature_vector.reshape(1, -1))[0]
    return dict(zip(model.classes_, probs))
