# Zero-Shot Classical Computer Vision Object Detector (Guardex AI — Task 2)

A lightweight, pure classical computer vision pipeline for **1-shot zero-training object detection** on CPU edge devices—built with **zero deep learning** (`torch`, `onnxruntime`, `tensorflow`, `YOLO`, `SAM`, `CLIP`, and `cv2.dnn` are strictly absent).

## Architecture Overview (`Normalize → Hybrid Search → Adaptive Describe → Gated Match`)

1. **Photometric Preprocessing (`src/preprocess.py`)**
   - Resizes frames to a bounded working scale (`max_side: 800`) for sub-100 ms CPU inference.
   - Fits a halo-free smooth background illumination field `L_illum` strictly from masked background pixels (normalized Gaussian convolution + degree-2 quadratic fallback) to remove uneven table lighting without bright halo rings around dark objects.
   - Produces relative reflectance `L_norm`, CIE `Lab` chromaticity (`a*`, `b*`), and multi-channel Sobel edge magnitude.

2. **Hybrid Region Proposals & Touching-Object Splitting (`src/proposals.py`)**
   - Models multi-modal background clusters (`K=2`) in `(L_norm, a*, b*)` combined with edge density energy and top-down exemplar backprojection likelihood maps `P_c(x, y)`.
   - Suppresses cast table shadows using luminance drop, background chromaticity constancy, edge softness, and top-down class gating (preserving pitch-black products).
   - Separates touching same-class and cross-class items via **Boundary- & Class-Aware Seeded Watershed** (path-valley checks prevent over-splitting elongated cartons/bottles) plus a **scale-gated `convexityDefects` split** (`area > 1.35 * min_ref_area`).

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
