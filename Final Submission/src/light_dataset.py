"""Loader for the LISA Traffic Light Dataset (archive/).

Annotation layout differs from the sign dataset: each clip has its own
frameAnnotationsBOX.csv under archive/Annotations/Annotations/<group>/<clip>/,
semicolon-delimited, with a `Filename` column whose basename (not its full
relative path, which uses different folder names than the actual frame
files) matches a frame under archive/<group>/<group>/<clip>/frames/.

Raw tags are directional light states (go, goLeft, goForward, stop,
stopLeft, warning, warningLeft), merged here into 3 base states (go, stop,
warning); the directional distinction is a separate, harder problem.

The full dataset spans 22 clips and tens of thousands of frames, far larger
than the sign dataset (6,618 frames); only a bounded subset is used here
(see LIGHT_SPLIT) to keep training and evaluation tractable.
"""

import csv
import os
from collections import Counter, defaultdict

LIGHT_DATASET_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "archive"))
ANNOT_ROOT = os.path.join(LIGHT_DATASET_ROOT, "Annotations", "Annotations")

LIGHT_CLASS_MAP = {
    "go": "go", "goLeft": "go", "goForward": "go",
    "stop": "stop", "stopLeft": "stop",
    "warning": "warning", "warningLeft": "warning",
}
LIGHT_CLASSES = ["go", "stop", "warning"]

# Video-level split, same reasoning as dataset.py's sign split: avoid
# leaking near-duplicate consecutive frames between splits. Uses a bounded
# subset of the 22 available clips; day/night and all 3 classes are present
# in every split.
LIGHT_SPLIT = {
    ("dayTrain", "dayClip1"): "train",
    ("dayTrain", "dayClip5"): "train",
    ("nightTrain", "nightClip1"): "train",
    ("nightTrain", "nightClip2"): "train",
    ("dayTrain", "dayClip13"): "val",
    ("nightTrain", "nightClip4"): "val",
    ("dayTrain", "dayClip3"): "test",
    ("nightTrain", "nightClip5"): "test",
}


def _frames_dir_for(group, clip):
    """archive/<group>/<group>/[<clip>/]frames -- clip is None for the
    daySequence*/nightSequence* groups, which have no sub-clip level."""
    if clip is None:
        return os.path.join(LIGHT_DATASET_ROOT, group, group, "frames")
    return os.path.join(LIGHT_DATASET_ROOT, group, group, clip, "frames")


def _iter_clip_csvs():
    """Yield (group, clip_or_None, csv_path) for every frameAnnotationsBOX.csv."""
    for root, _dirs, files in os.walk(ANNOT_ROOT):
        if "frameAnnotationsBOX.csv" not in files:
            continue
        rel = os.path.relpath(root, ANNOT_ROOT)
        parts = rel.split(os.sep)
        if len(parts) == 1:
            group, clip = parts[0], None
        else:
            group, clip = parts[0], parts[1]
        yield group, clip, os.path.join(root, "frameAnnotationsBOX.csv")


def load_light_annotations(only_keys=None):
    """Return dict: image_path (absolute) -> list of (base_tag, x1, y1, x2, y2).

    only_keys: optional iterable of (group, clip) tuples to restrict loading
    to (e.g. LIGHT_SPLIT.keys(), to avoid parsing/stat-ing all 22 clips when
    only a subset is used).
    """
    annotations = defaultdict(list)
    for group, clip, csv_path in _iter_clip_csvs():
        if only_keys is not None and (group, clip) not in only_keys:
            continue
        frames_dir = _frames_dir_for(group, clip)
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                raw_tag = row["Annotation tag"]
                base_tag = LIGHT_CLASS_MAP.get(raw_tag)
                if base_tag is None:
                    continue
                basename = os.path.basename(row["Filename"])
                image_path = os.path.join(frames_dir, basename)
                box = (
                    base_tag,
                    int(row["Upper left corner X"]),
                    int(row["Upper left corner Y"]),
                    int(row["Lower right corner X"]),
                    int(row["Lower right corner Y"]),
                )
                annotations[image_path].append(box)
    return dict(annotations)


def light_clip_key_of(image_path):
    """Return (group, clip_or_None) for an absolute frame path under
    LIGHT_DATASET_ROOT. Layout is archive/<group>/<group>/[<clip>/]frames/file
    (the group folder name is duplicated one level down), e.g. a path under
    archive/dayTrain/dayTrain/dayClip1/frames/ returns ('dayTrain', 'dayClip1');
    a path under archive/daySequence1/daySequence1/frames/ returns
    ('daySequence1', None).
    """
    rel = os.path.relpath(image_path, LIGHT_DATASET_ROOT)
    parts = rel.split(os.sep)
    group = parts[0]
    if len(parts) >= 4 and parts[3] == "frames":
        return group, parts[2]
    return group, None


def split_light_annotations(annotations):
    """Partition into train/val/test dicts using LIGHT_SPLIT."""
    splits = {"train": {}, "val": {}, "test": {}}
    for image_path, boxes in annotations.items():
        key = light_clip_key_of(image_path)
        split = LIGHT_SPLIT.get(key)
        if split is None:
            continue
        splits[split][image_path] = boxes
    return splits


def light_class_counts(annotations):
    return Counter(tag for boxes in annotations.values() for tag, *_ in boxes)
