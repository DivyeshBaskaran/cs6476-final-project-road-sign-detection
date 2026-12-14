"""Detection + classification evaluation: IoU-matched precision/recall/F1
per class, plus a confusion matrix for classification given correct
localization.

Ground-truth boxes for classes below dataset.MIN_CLASS_COUNT are masked out
entirely: never scored as missed detections, nor as false positives if a
detection lands on one.
"""

from collections import defaultdict

from src.detect import _detect_signs, _detect_lights, load_light_model, LIGHT_LABEL_PREFIX, LIGHT_MIN_CONFIDENCE, MIN_CONFIDENCE
from src.light_dataset import LIGHT_CLASSES
from src.eval_utils import iou_xywh, xyxy_to_xywh


def evaluate(test_annotations, target_classes, model, iou_thresh=0.5, image_loader=None, min_confidence=None):
    """Run the sign detection pipeline over test_annotations and score it.

    Calls _detect_signs directly rather than the full process_image, so
    results aren't mixed with unrelated trafficLight_* detections.

    image_loader(path) -> BGR image array; defaults to cv2.imread.
    Returns a dict with per-class TP/FP/FN counts, precision/recall/F1, and
    a confusion matrix (true_label -> predicted_label -> count) restricted
    to true positives at the box level (IoU>=iou_thresh) regardless of
    whether the predicted class label matches.
    """
    if image_loader is None:
        import cv2
        image_loader = cv2.imread
    conf = MIN_CONFIDENCE if min_confidence is None else min_confidence

    target_classes = set(target_classes)
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    confusion = defaultdict(lambda: defaultdict(int))

    for path, boxes in test_annotations.items():
        img = image_loader(path)
        if img is None:
            continue
        detections = [(box, label) for box, label, _score in _detect_signs(img, model, conf)]

        gt_all = [(tag, xyxy_to_xywh(x1, y1, x2, y2)) for tag, x1, y1, x2, y2 in boxes]
        gt_scored = [(tag, box) for tag, box in gt_all if tag in target_classes]
        gt_excluded = [(tag, box) for tag, box in gt_all if tag not in target_classes]

        matched_gt = set()
        for det_box, det_label in detections:
            best_i, best_iou = None, 0.0
            for i, (gt_tag, gt_box) in enumerate(gt_scored):
                if i in matched_gt:
                    continue
                iou = iou_xywh(det_box, gt_box)
                if iou >= iou_thresh and iou > best_iou:
                    best_i, best_iou = i, iou
            if best_i is not None:
                matched_gt.add(best_i)
                gt_tag = gt_scored[best_i][0]
                confusion[gt_tag][det_label] += 1
                if det_label == gt_tag:
                    tp[det_label] += 1
                else:
                    fp[det_label] += 1
                    fn[gt_tag] += 1
                continue
            # No scored GT match -- check whether it overlaps an excluded
            # (too-rare) GT box; if so, ignore it rather than counting FP.
            if any(iou_xywh(det_box, gt_box) >= iou_thresh for _, gt_box in gt_excluded):
                continue
            fp[det_label] += 1

        for i, (gt_tag, gt_box) in enumerate(gt_scored):
            if i not in matched_gt:
                fn[gt_tag] += 1

    classes = sorted(target_classes)
    per_class = {}
    for c in classes:
        p = tp[c] / max(tp[c] + fp[c], 1) if (tp[c] + fp[c]) > 0 else 0.0
        r = tp[c] / max(tp[c] + fn[c], 1) if (tp[c] + fn[c]) > 0 else 0.0
        f1 = 2 * p * r / max(p + r, 1e-9) if (p + r) > 0 else 0.0
        per_class[c] = {"tp": tp[c], "fp": fp[c], "fn": fn[c], "precision": p, "recall": r, "f1": f1}

    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    overall_p = total_tp / max(total_tp + total_fp, 1) if (total_tp + total_fp) > 0 else 0.0
    overall_r = total_tp / max(total_tp + total_fn, 1) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = 2 * overall_p * overall_r / max(overall_p + overall_r, 1e-9) if (overall_p + overall_r) > 0 else 0.0

    return {
        "per_class": per_class,
        "overall": {"tp": total_tp, "fp": total_fp, "fn": total_fn,
                     "precision": overall_p, "recall": overall_r, "f1": overall_f1},
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def evaluate_lights(test_annotations, model=None, iou_thresh=0.5, image_loader=None, min_confidence=None):
    """Same IoU-matched precision/recall/F1 methodology as evaluate(), for
    the traffic-light pipeline (go/stop/warning). Calls _detect_lights
    directly rather than the full process_image.
    """
    if image_loader is None:
        import cv2
        image_loader = cv2.imread
    if model is None:
        model = load_light_model()
    conf = LIGHT_MIN_CONFIDENCE if min_confidence is None else min_confidence

    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    confusion = defaultdict(lambda: defaultdict(int))

    for path, boxes in test_annotations.items():
        img = image_loader(path)
        if img is None:
            continue
        detections = _detect_lights(img, model, conf)
        gt = [(tag, xyxy_to_xywh(x1, y1, x2, y2)) for tag, x1, y1, x2, y2 in boxes]

        matched_gt = set()
        for det_box, det_label, _score in detections:
            det_label = det_label[len(LIGHT_LABEL_PREFIX):]
            best_i, best_iou = None, 0.0
            for i, (gt_tag, gt_box) in enumerate(gt):
                if i in matched_gt:
                    continue
                iou = iou_xywh(det_box, gt_box)
                if iou >= iou_thresh and iou > best_iou:
                    best_i, best_iou = i, iou
            if best_i is not None:
                matched_gt.add(best_i)
                gt_tag = gt[best_i][0]
                confusion[gt_tag][det_label] += 1
                if det_label == gt_tag:
                    tp[det_label] += 1
                else:
                    fp[det_label] += 1
                    fn[gt_tag] += 1
                continue
            fp[det_label] += 1

        for i, (gt_tag, _gt_box) in enumerate(gt):
            if i not in matched_gt:
                fn[gt_tag] += 1

    classes = sorted(LIGHT_CLASSES)
    per_class = {}
    for c in classes:
        p = tp[c] / max(tp[c] + fp[c], 1) if (tp[c] + fp[c]) > 0 else 0.0
        r = tp[c] / max(tp[c] + fn[c], 1) if (tp[c] + fn[c]) > 0 else 0.0
        f1 = 2 * p * r / max(p + r, 1e-9) if (p + r) > 0 else 0.0
        per_class[c] = {"tp": tp[c], "fp": fp[c], "fn": fn[c], "precision": p, "recall": r, "f1": f1}

    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    overall_p = total_tp / max(total_tp + total_fp, 1) if (total_tp + total_fp) > 0 else 0.0
    overall_r = total_tp / max(total_tp + total_fn, 1) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = 2 * overall_p * overall_r / max(overall_p + overall_r, 1e-9) if (overall_p + overall_r) > 0 else 0.0

    return {
        "per_class": per_class,
        "overall": {"tp": total_tp, "fp": total_fp, "fn": total_fn,
                     "precision": overall_p, "recall": overall_r, "f1": overall_f1},
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }
