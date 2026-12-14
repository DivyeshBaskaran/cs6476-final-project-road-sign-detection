"""Shared evaluation helpers (IoU, recall of candidates against ground truth)."""


def iou_xywh(box_a, box_b):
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


def xyxy_to_xywh(x1, y1, x2, y2):
    return (x1, y1, x2 - x1, y2 - y1)


def nms(detections, iou_thresh=0.3, class_agnostic=True):
    """Greedy non-max suppression.

    detections: list of (box_xywh, label, score). Highest-score detections
    are kept first; any lower-score detection overlapping a kept one above
    iou_thresh is suppressed. class_agnostic=True suppresses across
    different predicted labels too (since overlapping candidate boxes from
    the same physical sign can get classified slightly differently near
    their boundary); set False to only suppress within the same label.
    """
    ordered = sorted(detections, key=lambda d: d[2], reverse=True)
    kept = []
    for box, label, score in ordered:
        suppressed = False
        for kbox, klabel, kscore in kept:
            if not class_agnostic and klabel != label:
                continue
            if iou_xywh(box, kbox) >= iou_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append((box, label, score))
    return kept


def candidate_recall(gt_boxes_xyxy, candidate_boxes_xywh, iou_thresh=0.5):
    """Return (n_matched, n_total, matched_flags) for ground-truth boxes
    (in x1,y1,x2,y2 form) against proposed candidate boxes (x,y,w,h form).
    """
    gt_xywh = [xyxy_to_xywh(*b) for b in gt_boxes_xyxy]
    matched = []
    for gt in gt_xywh:
        best_iou = max((iou_xywh(gt, c) for c in candidate_boxes_xywh), default=0.0)
        matched.append(best_iou >= iou_thresh)
    return sum(matched), len(matched), matched
