# Enhanced Road Sign Detection — CS 6476 Final Project

## Overview
Detects and classifies road signs **and traffic lights** in real-world scene
images (adverse lighting, partial occlusion; see `report/report.pdf` for a
note on difficult-weather coverage) without relying on pre-trained deep
learning models or Hough-only detection. Takes an image and returns a
dictionary of sign/light names and locations, plus an annotated output image
(signs boxed in green, traffic lights in blue).

## Environment setup
`cv_proj.yml` is the exact grading environment spec provided by the TAs (it will
be used as-is for grading on Linux). On Apple Silicon (osx-arm64), two of its
packages can't install locally:

- `tensorflow-gpu` — CUDA-only, never available on any Mac.
- `torchvision` (and by extension `pytorch`/`skorch`) — no arm64 build for
  these pinned versions.

None of these matter here: deep learning is banned for this project topic, so
the local dev env only needs `python`, `numpy`, `scipy`, `h5py`, `cython`,
`scikit-learn`, and `opencv-python`, all pinned to the same versions as
`cv_proj.yml`. To reproduce locally on Apple Silicon:

```bash
conda config --append channels conda-forge   # one-time, for arm64 builds of old pkgs
conda env create -f cv_proj.yml              # will fail on tensorflow-gpu/torchvision — expected
# install the packages we actually use, pinned to the same versions:
conda create -n cv_proj -c conda-forge python=3.8.8 numpy=1.21.2 scipy=1.7.1 \
  h5py=3.5.0 cython=0.29.24 scikit-learn=1.0.1 -y
conda run -n cv_proj pip install opencv-python==4.5.4.58
conda activate cv_proj
```

On the Linux grading machine, `conda env create -f cv_proj.yml` works directly
as given.

## Project structure
```
archive/                 # LISA Traffic Light Dataset (not committed; see Dataset below)
archive2/                # LISA Traffic Sign Dataset (not committed; see Dataset below)
src/
  dataset.py             # sign annotation loading, video-level train/val/test split, class filtering
  light_dataset.py        # traffic-light annotation loading, clip-level split, go/stop/warning merge
  segmentation.py          # candidate region proposal: sign (contour/shape, color-blob, MSER-style)
                           # and traffic-light (color + circularity) detectors
  shape_features.py       # sign shape verification + 607-d feature extraction; separate 30-d
                           # color/brightness-focused feature extraction for lights
  classifier.py            # training-set assembly (positives + hard negatives) and Random Forest,
                           # for both the sign classifier and the light classifier
  eval_utils.py            # IoU, non-max suppression, candidate-recall helpers
  evaluate.py              # end-to-end detection evaluation for both signs and lights
  detect.py                 # full pipeline entry point (process_image): runs both detectors,
                           # merges results (light keys prefixed trafficLight_)
models/                    # trained classifiers + cached feature arrays (not committed, regenerate below)
report/
  report.tex, report.pdf   # final write-up
  figures/                  # figures used in the report
run.py                      # CLI entry point: python run.py --image path.jpg
```

## Usage
```bash
python run.py --image path/to/image.jpg --output annotated.png
```
This loads `models/sign_classifier.pkl` and `models/light_classifier.pkl` and
prints a dictionary like `{"stop": (x, y, w, h), "trafficLight_go": (x, y, w, h)}`,
writing the annotated image to `--output`.

## Reproducing the trained models
Both trained classifiers are committed (`models/sign_classifier.pkl`, 24MB;
`models/light_classifier.pkl`, 2.3MB; saved via `joblib` with compression)
but are fully regenerable:

Sign classifier, from `archive2/`:
```python
from src.dataset import load_annotations, split_annotations, classes_above_threshold
from src.classifier import build_training_data, train
import joblib

anns = load_annotations()
splits = split_annotations(anns)
target_classes = classes_above_threshold(anns)
X, y = build_training_data(splits["train"], target_classes=target_classes)
clf = train(X, y)
joblib.dump(clf, "models/sign_classifier.pkl", compress=3)
```
Takes a few minutes (feature extraction over ~10k crops, including
hard-negative mining via the region-proposal stage).

Light classifier, from `archive/`:
```python
from src.light_dataset import load_light_annotations, split_light_annotations, LIGHT_SPLIT
from src.classifier import build_light_training_data, train
import joblib

anns = load_light_annotations(only_keys=set(LIGHT_SPLIT.keys()))
splits = split_light_annotations(anns)
X, y = build_light_training_data(splits["train"])
clf = train(X, y)
joblib.dump(clf, "models/light_classifier.pkl", compress=3)
```
Takes 1-2 minutes (~24k crops, smaller 30-d feature vector).

## Dataset
`archive2/` is the LISA Traffic Sign Dataset: 6,618 annotated frames, 7,855
box annotations across 47 sign classes, plus 11,636 sign-free negative
images. Source: https://git-disl.github.io/GTDLBench/datasets/lisa_traffic_sign_dataset/
(the original link may be unreliable; see `src/dataset.py` for the exact
schema this code expects: `allAnnotations.csv`, `categories.txt`,
`negatives/negativePics/`).

`archive/` is the LISA Traffic Light Dataset. It is much larger (22 clips,
>40,000 frames total); a bounded 8-clip subset (10,399 frames, 32,062
annotations) is used for tractability -- see `light_dataset.LIGHT_SPLIT` and
`report/report.pdf` Section 1 for the exact clips and rationale. Directional
light states (goLeft, stopLeft, etc.) are merged into 3 base states
(go/stop/warning); see `src/light_dataset.py` for the exact folder/CSV
schema this code expects.

## Notes
- No deep learning is used (per project rules); both classifiers are Random
  Forests (scikit-learn) trained on hand-crafted features.
- No OpenCV built-in sign/shape/MSER detectors are used for core functionality;
  segmentation.py's MSER-style detector is a from-scratch reimplementation.
- All paths are relative to the submission directory.
- See `report/report.pdf` for the full method description, results, and
  analysis of where and why the pipeline succeeds or fails -- for both signs
  and traffic lights, including an honest account of a feature-representation
  bug found and fixed in the light classifier during development.
