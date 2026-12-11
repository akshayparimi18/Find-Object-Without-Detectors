# Zero-Shot Classical Computer Vision Object Detector

A lightweight, pure classical computer vision pipeline for **1-shot zero-training object detection** on CPU edge devices—built strictly without deep learning (`torch`, `onnxruntime`, `tensorflow`, `YOLO`, `SAM`, `CLIP`, and `cv2.dnn` are absent).

![Zero-Shot Classical CV Detection Showcase](assets/output_demo1.png)

*1-shot detection on `samples/demo1.jpg`: `tomato: 4`, `citrus: 4` (8/8 touching and isolated instances separated and classified from 1 enrolled exemplar per class).*

---

## Pipeline Overview (`Search → Describe → Match`)

Input frames (`4032×3024`) are resized to a bounded working scale (`max_side: 800`) and photometrically normalized via halo-free, per-cluster background illumination estimation (`src/preprocess.py`) before executing three classical stages:

1. **Search (`src/proposals.py`)**
   - Builds a multi-cluster `(L_norm, a*, b*)` background distance model (`K = 2`) fused with multi-channel Sobel edge energy and top-down exemplar backprojection maps `P_c(x, y)`.
   - Suppresses cast shadows using local-cluster radial-chroma constancy, penumbra-to-umbra hysteresis (`shadow_min_l_ratio: 0.35`, `shadow_umbra_min_l_ratio: 0.02`), outer shadow-wire pruning, and saturated-surface wet/specular glare suppression.
   - Separates touching same-class and cross-class objects using **Boundary- & Class-Aware Seeded Watershed** plus a **scale-gated `convexityDefects` split** (`area > 1.35 * min_ref_area`).
2. **Describe (`src/descriptors.py`)**
   - **Color:** Gaussian-smoothed `16×16` CIE `a*b*` chromaticity PDF + `8`-bin `L_norm` reflectance PDF (glare-masked).
   - **Texture:** Vectorized 8-neighbor Rotation-Invariant Uniform LBP (`RIU2-LBP`, 10 bins) + interior gradient-magnitude histogram (5 bins).
   - **Geometry:** Circularity, solidity, `minAreaRect` aspect ratio, extent, and sign-log Hu moments `(h1, h2, h3)`.
   - **Conditional Local Features:** Auto-activates `SIFT` keypoints + `PCA-aligned HOG` during enrollment only for richly textured/printed exemplars (`>= 12` interior SIFT keypoints).
3. **Match (`src/matcher.py`)**
   - Derives adaptive per-cue weights `(color, texture, shape)` from inter-class separability at enrollment, enforces **hard per-cue floor gates**, soft scale bounds, and top-1 vs. top-2 class margin filtering, and applies pixel-level **Mask-IoU NMS**.

> **Cross-platform I/O:** `src/preprocess.py` loads standard JPEGs/PNGs natively via `cv2.imread` on Linux, macOS, and Windows (with an optional Windows WIC fallback for `.HEIC`/`.HEIF`).

---

## Real-Photo 1-Shot Generalization (`samples/demo1.jpg` – `demo3.jpg`)

Enrolled strictly from **1 exemplar per class** on `samples/demo1.jpg` (`tomato` and `citrus` masks stored in [gallery.yaml](gallery.yaml)) and evaluated on unseen layouts, water puddles/glare, and distractors:

| Sample Image | Scene Condition | Detected Counts | Distractor / Artifact Rejections | Warm CPU Latency (Median of 5) | Cold CLI Latency |
|---|---|---|---|---|---|
| `samples/demo1.jpg` | Touching produce, leaf, two-tone floor/mat, zipper bag | `tomato: 4`, `citrus: 4` (8/8) | `2` rejected (zipper bag `color=0.38 < 0.65`, foreground edge `color=0.45 < 0.65`) | **`89.60 ms`** | `117.59 ms` |
| `samples/demo2.jpg` | Unseen scattered layout + wet water glare/puddles | `tomato: 4`, `citrus: 4` (8/8) | `0` false positives | **`73.92 ms`** | `101.98 ms` |
| `samples/demo3.jpg` | Unseen scattered layout + water glare + unripe green guava | `tomato: 4`, `citrus: 4` (8/8) | `3` rejected (green guava `color=0.64 < 0.65`, blue foreground edge `color=0.11 < 0.65`, top seam `color=0.45 < 0.65`) | **`77.85 ms`** | `111.86 ms` |

### Visual Verification

| 1-Shot Exemplars (`enrolled_preview.png`) | Unseen Glare Scene (`demo2`) | Unripe Guava Rejection (`demo3 --show-rejected`) |
| :---: | :---: | :---: |
| ![Enrolled Exemplars](assets/enrolled_preview.png) | ![Demo 2 Output](assets/output_demo2.png) | ![Demo 3 Output](assets/output_demo3.png) |

Tracked output summaries: [assets/detections.json](assets/detections.json) (`demo1.jpg` per-instance bounding boxes, cue breakdown, and stage timings).

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run 1-shot enrollment (1 exemplar per class) on samples/demo1.jpg
python enroll.py --class tomato --image samples/demo1.jpg --bbox 1395,1075,250,255 --reset
python enroll.py --class citrus --image samples/demo1.jpg --bbox 2405,1270,280,272

# (Or select exemplars interactively with --interactive, or provide cropped images)
# python enroll.py --class tomato --image samples/demo1.jpg --interactive --reset

# 2. Run zero-shot detection across unseen scenes
python detect.py --image samples/demo1.jpg --output assets/output_demo1.png --json assets/detections.json --show-masks
python detect.py --image samples/demo2.jpg --output assets/output_demo2.png --show-masks
python detect.py --image samples/demo3.jpg --output assets/output_demo3.png --show-masks --show-rejected
```

---

## Repository Structure (9 Core Runtime Files)

```text
├── config.yaml                  # Pipeline hyperparameters and cue floor gates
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
├── assets/                      # Enrolled mask preview, output overlays & detections JSON
└── tests/
    ├── test_synthetic_pipeline.py
    └── test_invariance.py
```

---

## Verification & Zero-DL Audit

```bash
python -m unittest discover -s tests -v
```

All **7 unit tests** in `tests/` pass (`2.132s`), covering illumination gradients, rotation and scale invariance, touching produce/packaging splits, GrabCut Otsu fallback, and `test_zero_dl_compliance_audit` (runtime `sys.modules` + AST `cv2.dnn` source audit).
