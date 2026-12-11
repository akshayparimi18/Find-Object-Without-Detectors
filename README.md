# Zero-Shot Classical Computer Vision Object Detector (Guardex AI — Task 2)

A lightweight, pure classical computer vision pipeline for **1-shot zero-training object detection** on CPU edge devices—built with **zero deep learning** (`torch`, `onnxruntime`, `tensorflow`, `YOLO`, `SAM`, `CLIP`, and `cv2.dnn` are strictly absent).

## Architecture Overview (`Search → Describe → Match`)

After bounded working-scale resize (`max_side: 800`) and halo-free per-cluster background illumination normalization (`src/preprocess.py`), inference runs in three purely classical stages:

1. **Search (`src/proposals.py`):** Builds multi-cluster `(L_norm, a*, b*)` background models, top-down exemplar backprojection maps `P_c(x, y)`, and multi-channel Sobel edge energy; strips cast shadows (radial-chroma constancy + penumbra-to-umbra hysteresis + outer shadow-wire pruning) and wet/specular glare; and splits touching instances via boundary- & class-aware seeded watershed + scale-gated `convexityDefects`.
2. **Describe (`src/descriptors.py`):** Extracts Gaussian-smoothed `16×16` CIE `a*b*` + `8`-bin `L_norm` reflectance PDFs (glare-masked), vectorized `RIU2-LBP` (10 bins) + interior gradient histograms (5 bins), contour shape descriptors (circularity, solidity, `minAreaRect` aspect ratio, extent, Hu moments `h1–h3`), plus conditional `SIFT` + `PCA-aligned HOG` when an exemplar has `>= 12` interior SIFT keypoints.
3. **Match (`src/matcher.py`):** Applies enrollment inter-class adaptive cue weighting `(color, texture, shape)` with hard per-cue floor gates, soft scale bounds, top-1 vs. top-2 class margin filtering, and pixel-level Mask-IoU NMS.

> Note: `src/preprocess.py` supports standard cross-platform JPEGs/PNGs natively via `cv2.imread`, with an optional Windows WIC fallback for `.HEIC`/`.HEIF`.

## Compact Repository Structure (9 Core Runtime Files)

```text
├── config.yaml                  # Pipeline hyperparameters and cue thresholds
├── enroll.py                    # 1-shot enrollment CLI (ROI, --bbox, or cropped image)
├── detect.py                    # Inference CLI with annotated PNG, JSON, & CPU latency
├── requirements.txt             # opencv-python, numpy, scipy, PyYAML only
├── src/
│   ├── __init__.py
│   ├── preprocess.py            # Halo-free illumination normalization & glare helpers
│   ├── proposals.py             # Multi-cluster BG, backprojection, watershed & concavity split
│   ├── descriptors.py           # Smoothed Lab/L_norm, RIU2-LBP, geometry, SIFT & PCA-HOG
│   └── matcher.py               # Weighted sum + hard cue floors, margin, Mask-IoU NMS
├── samples/
│   ├── demo1.jpg                # Real-photo scene 1 (4032x3024 cross-platform JPEG)
│   ├── demo2.jpg                # Real-photo scene 2 (4032x3024 cross-platform JPEG)
│   └── demo3.jpg                # Real-photo scene 3 w/ unripe guava distractor
├── assets/                      # Pre-generated enrollment preview, output overlays & JSON
└── tests/
    ├── test_synthetic_pipeline.py
    └── test_invariance.py
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run 1-shot enrollment (1 exemplar per class) on samples/demo1.jpg
python enroll.py --class tomato --image samples/demo1.jpg --bbox 1395,1075,250,255 --reset
python enroll.py --class citrus --image samples/demo1.jpg --bbox 2405,1270,280,272

# (Or select ROIs interactively on any image: --interactive, or pass cropped images)
# python enroll.py --class tomato --image samples/demo1.jpg --interactive --reset

# 2. Run zero-shot detection across all unseen cross-platform scenes
python detect.py --image samples/demo1.jpg --output assets/output_demo1.png --json assets/detections.json --show-masks
python detect.py --image samples/demo2.jpg --output assets/output_demo2.png --show-masks
python detect.py --image samples/demo3.jpg --output assets/output_demo3.png --show-masks --show-rejected
```

## Verification

```bash
python -m unittest discover -s tests -v
```

All 7 unit tests in `tests/` pass (`2.226s`), including `test_zero_dl_compliance_audit` (runtime `sys.modules` + AST `cv2.dnn` audit).

## Real-Photo 1-Shot Validation (`samples/demo1.jpg` – `demo3.jpg`)

Enrolled strictly from **1 exemplar per class** on `samples/demo1.jpg` (`4032×3024`, working scale `800×600`, stored in `gallery.yaml` and visualized in `assets/enrolled_preview.png`):

```bash
python enroll.py --class tomato --image samples/demo1.jpg --bbox 1395,1075,250,255 --reset
python enroll.py --class citrus --image samples/demo1.jpg --bbox 2405,1270,280,272
python detect.py --image samples/demo1.jpg --output assets/output_demo1.png --json assets/detections.json --show-masks
```

| Sample Image | Scene Condition | Detected Counts | Distractor / Artifact Rejections | Warm CPU Latency (Median of 5) | Cold CLI Latency |
|---|---|---|---|---|---|
| `samples/demo1.jpg` | Touching produce, leaf, two-tone floor/mat, zipper bag | `tomato: 4`, `citrus: 4` (8/8) | `2` rejected (zipper bag `color=0.38 < 0.65`, foreground edge `color=0.45 < 0.65`) | **`89.60 ms`** | `117.59 ms` |
| `samples/demo2.jpg` | Unseen scattered layout + wet water glare/puddles | `tomato: 4`, `citrus: 4` (8/8) | `0` false positives | **`73.92 ms`** | `101.98 ms` |
| `samples/demo3.jpg` | Unseen scattered layout + water glare + unripe green guava | `tomato: 4`, `citrus: 4` (8/8) | `3` rejected (green guava `color=0.64 < 0.65`, blue foreground edge `color=0.11 < 0.65`, top seam `color=0.45 < 0.65`) | **`77.85 ms`** | `111.86 ms` |

Tracked verification artifacts:
- `gallery.yaml`: 1-shot enrolled `tomato` & `citrus` descriptors
- `assets/enrolled_preview.png`: GrabCut exemplar mask previews (`circ=0.86` tomato, `circ=0.84` citrus)
- `assets/output_demo1.png` (`assets/output_labeled.png`), `assets/output_demo2.png`, `assets/output_demo3.png`: Annotated detection & mask overlays (including `--show-rejected` documentation on `demo3`)
- `assets/detections.json`: Per-instance bounding boxes, cue breakdown (`color`, `texture`, `shape`), and stage timings (`demo1.jpg`)
