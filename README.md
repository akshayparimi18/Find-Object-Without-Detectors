# Zero-Shot Classical Computer Vision Object Detector (Guardex AI — Task 2)

A lightweight, pure classical computer vision pipeline for **1-shot zero-training object detection** on CPU edge devices—built with **zero deep learning** (`torch`, `onnxruntime`, `tensorflow`, `YOLO`, `SAM`, `CLIP`, and `cv2.dnn` are strictly absent).

## Architecture Overview (`Normalize → Hybrid Search → Adaptive Describe → Gated Match`)

1. **Photometric Preprocessing (`src/preprocess.py`)**
   - Includes `load_image_bgr` with native Windows Imaging Component (WIC) `.HEIC`/`.HEIF` fallback decoding via `PresentationCore` alongside standard `cv2.imread`.
   - Resizes frames to a bounded working scale (`max_side: 800`) for sub-100 ms CPU inference.
   - Fits a halo-free, surface-aware background illumination field `L_illum` per background cluster (`bg_mask`-assigned normalized Gaussian convolution + degree-2 quadratic fallback) so bright tiles never bleed into adjacent colored surfaces.
   - Produces relative reflectance `L_norm`, CIE `Lab` chromaticity (`a*`, `b*`), and multi-channel Sobel edge magnitude.

2. **Hybrid Region Proposals & Touching-Object Splitting (`src/proposals.py`)**
   - Models multi-modal background clusters (`K=2`) in `(L_norm, a*, b*)` combined with edge density energy and top-down exemplar backprojection likelihood maps `P_c(x, y)`.
   - Suppresses cast shadows using local-cluster radial-chroma constancy (`a* - 128, b* - 128` projection for saturated colored mats/tables), penumbra-to-umbra hysteresis (`shadow_min_l_ratio: 0.35`, `shadow_umbra_min_l_ratio: 0.02`), outer shadow-wire pruning, and wet/specular glare suppression on saturated surfaces (while preserving sharp-edged dark products).
   - Separates touching same-class and cross-class items via **Boundary- & Class-Aware Seeded Watershed** (competitor-gated `class_seam` + path-valley checks prevent over-splitting cartons and unevenly ripened fruit) plus a **scale-gated `convexityDefects` split** (`area > 1.35 * min_ref_area`).

3. **Adaptive Classical Descriptors (`src/descriptors.py`)**
   - **Color:** Gaussian-smoothed `16×16` CIE `a*b*` chromaticity PDF + `8`-bin `L_norm` reflectance PDF (specular glare pixels excluded via contrast + low-chroma dual check; shape holes filled cleanly).
   - **Texture:** Vectorized 8-neighbor Rotation-Invariant Uniform LBP (`RIU2-LBP`, 10 bins) + interior gradient-magnitude histogram (5 bins).
   - **Geometry:** Circularity, solidity, `minAreaRect` aspect ratio, extent, and sign-log Hu moments `(h1, h2, h3)`.
   - **Conditional Local Structure:** Auto-activates `SIFT` keypoints + `PCA-aligned HOG` at enrollment only when an exemplar contains rich printed detail (`>= 12` interior keypoints).

4. **Gated Matcher & Mask-IoU NMS (`src/matcher.py`)**
   - Uses enrollment inter-class separability to gently adapt `(color, texture, shape)` weights, computes a **weighted sum**, enforces **hard per-cue floor gates**, soft scale bounds, and top-1 vs. top-2 class margin to reject distractors.
   - Applies pixel-level **Mask-IoU NMS** so diagonally touching items are never suppressed.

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
└── tests/
    ├── test_synthetic_pipeline.py
    └── test_invariance.py
```

## Quick Start

```bash
pip install -r requirements.txt

# Option A: Interactive ROI enrollment on a reference/scene photo
python enroll.py --class apple --image photo.jpg --interactive --reset
python enroll.py --class orange --image photo.jpg --interactive

# Option B: Non-interactive enrollment using bounding boxes (x,y,w,h)
python enroll.py --class apple --image photo.jpg --bbox 120,90,140,140 --reset
python enroll.py --class orange --image photo.jpg --bbox 480,110,145,145

# Option C: Standalone cropped exemplars
python enroll.py --class apple --image crops/apple.jpg --reset
python enroll.py --class orange --image crops/orange.jpg

# Run zero-shot detection
python detect.py --image photo.jpg --show-masks
```

## Verification

```bash
python -m unittest discover -s tests -v
```

All 7 unit tests in `tests/` pass (`2.152s`), including `test_zero_dl_compliance_audit` (runtime `sys.modules` + AST `cv2.dnn` audit).

## Real-Photo 1-Shot Validation (`example1.HEIC`, `example2.HEIC`, `example3.HEIC`)

Enrolled strictly from **1 exemplar per class** on `example1.HEIC` (`4032x3024`, working scale `800x600`, stored in `gallery.yaml` and visualized in `assets/enrolled_preview.png`):

```bash
python enroll.py --class tomato --image example1.HEIC --bbox 1395,1075,250,255 --reset
python enroll.py --class citrus --image example1.HEIC --bbox 2405,1270,280,272
python detect.py --image example1.HEIC --show-masks --show-rejected
```

| Image | Condition | Detected Counts | Distractor / Artifact Rejections | Warm CPU Latency |
|---|---|---|---|---|
| `example1.HEIC` | Touching produce, leaf, two-tone floor/mat, bag distractor | `tomato: 4`, `citrus: 4` (8/8) | `2` rejected (zipper bag `color=0.36 < 0.65`, mat/tile edge `color=0.40 < 0.65`) | **`85.69 ms`** (`114.96 ms` cold CLI) |
| `example2.HEIC` | Unseen scattered layout + wet water puddles/glare | `tomato: 4`, `citrus: 4` (8/8) | `0` false positives | **`72.18 ms`** (`102.68 ms` cold CLI) |
| `example3.HEIC` | Unseen scattered layout + water glare + unripe green guava + blue edge | `tomato: 4`, `citrus: 4` (8/8) | `3` rejected (green guava `color=0.62 < 0.65`, blue foreground edge `color=0.10 < 0.65`, top seam `color=0.42 < 0.65`) | **`84.85 ms`** (`111.77 ms` cold CLI) |

Tracked verification outputs in the repository:
- `gallery.yaml`: 1-shot enrolled `tomato` & `citrus` descriptors
- `assets/enrolled_preview.png`: GrabCut exemplar mask previews (`circ=0.86` tomato, `circ=0.85` citrus)
- `assets/output_labeled.png`: Annotated `example1.HEIC` detections, instance masks, and rejected boxes
- `assets/detections.json`: Per-instance bounding boxes, cue breakdown (`color`, `texture`, `shape`), and stage timings
