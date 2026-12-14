"""Loader for the LISA Traffic Sign Dataset annotation CSV (archive2/).

CSV format (semicolon-delimited):
  Filename;Annotation tag;Upper left corner X;Upper left corner Y;
  Lower right corner X;Lower right corner Y;Occluded,On another road;
  Origin file;Origin frame number;Origin track;Origin track frame number

Multiple rows can share the same Filename (one scene frame can contain
several signs).
"""

import csv
import os
from collections import Counter, defaultdict

DATASET_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "archive2"))
ANNOTATIONS_CSV = os.path.join(DATASET_ROOT, "allAnnotations.csv")


def load_annotations(csv_path=ANNOTATIONS_CSV, root=DATASET_ROOT):
    """Return dict: image_path (absolute) -> list of (tag, x1, y1, x2, y2)."""
    annotations = defaultdict(list)
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            image_path = os.path.join(root, row["Filename"])
            box = (
                row["Annotation tag"],
                int(row["Upper left corner X"]),
                int(row["Upper left corner Y"]),
                int(row["Lower right corner X"]),
                int(row["Lower right corner Y"]),
            )
            annotations[image_path].append(box)
    return dict(annotations)


# Video-level train/val/test split (17 source videos total). Frame-level
# splitting would leak near-duplicate consecutive frames across splits, so
# whole videos are assigned instead, keeping grayscale and color sources and
# several rare classes in both val and test. ~74/12/13% by annotation count.
_VIDEO_SPLIT = {
    # test (1028 rows, 13.1%)
    "aiua120214-0": "test",
    "vid0": "test",
    "vid9": "test",
    "vid7": "test",
    # val (984 rows, 12.5%)
    "aiua120214-2": "val",
    "vid1": "val",
    "vid8": "val",
    "vid10": "val",
    "vid11": "val",
    # train (5843 rows, 74.4%)
    "aiua120306-1": "train",
    "aiua120306-0": "train",
    "aiua120214-1": "train",
    "vid2": "train",
    "vid3": "train",
    "vid4": "train",
    "vid5": "train",
    "vid6": "train",
}


def video_folder_of(image_path, root=DATASET_ROOT):
    """Return the top-level source-video folder name (e.g. 'vid0',
    'aiua120214-0') for an absolute image path under root."""
    rel = os.path.relpath(image_path, root)
    return rel.split(os.sep)[0]


def split_annotations(annotations, root=DATASET_ROOT):
    """Partition an {image_path: boxes} dict into train/val/test dicts
    using the fixed video-level split above.
    """
    splits = {"train": {}, "val": {}, "test": {}}
    for image_path, boxes in annotations.items():
        folder = video_folder_of(image_path, root)
        split = _VIDEO_SPLIT.get(folder)
        if split is None:
            raise KeyError(f"Unrecognized source video folder: {folder}")
        splits[split][image_path] = boxes
    return splits


# Minimum instance count for a sign class to be used for training/eval.
# Classes below this are too rare to train or evaluate reliably under any
# split, and must be masked out (not scored as FP/FN) during evaluation.
MIN_CLASS_COUNT = 20


def class_counts(annotations):
    """Return Counter: tag -> total instance count across annotations."""
    return Counter(tag for boxes in annotations.values() for tag, *_ in boxes)


def classes_above_threshold(annotations, min_count=MIN_CLASS_COUNT):
    """Return sorted list of tag names with at least min_count instances."""
    counts = class_counts(annotations)
    return sorted(tag for tag, c in counts.items() if c >= min_count)


def load_categories(path=os.path.join(DATASET_ROOT, "categories.txt")):
    """Return dict: category_name -> list of tag names."""
    categories = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, tags = line.split(":", 1)
            categories[name.strip()] = [t.strip() for t in tags.split(",")]
    return categories
