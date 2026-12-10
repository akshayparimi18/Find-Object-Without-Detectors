"""Synthetic end-to-end tests: touching same/cross-class, shadows, glare, distractors, Zero-DL audit."""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detect import annotate_image, detect_image
from enroll import _segment_roi_with_fallback, enroll_from_image, load_config, render_gallery_preview, save_gallery, load_gallery


def make_textured_table(width: int = 960, height: int = 720, seed: int = 42) -> np.ndarray:
    """Create a realistic table surface with uneven illumination gradient and wood-grain texture."""
    rng = np.random.default_rng(seed)
    x_grad = np.linspace(0.84, 1.12, width, dtype=np.float32)[None, :]
    y_grad = np.linspace(0.92, 1.06, height, dtype=np.float32)[:, None]
    illum = x_grad * y_grad

    # Subtle horizontal wood-grain texture
    grain = rng.normal(0.0, 4.5, (height // 3, width // 12)).astype(np.float32)
    grain = cv2.resize(grain, (width, height), interpolation=cv2.INTER_LINEAR)

    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :, 0] = 178.0 * illum + grain  # B
    base[:, :, 1] = 196.0 * illum + grain  # G
    base[:, :, 2] = 212.0 * illum + grain  # R (warm light beige/wood)
    return np.clip(base, 0, 255).astype(np.uint8)


def draw_cast_shadow(
    canvas: np.ndarray,
    center: Tuple[int, int],
    axes: Tuple[int, int],
    offset: Tuple[int, int] = (14, 16),
    darken: float = 0.62,
) -> None:
    """Render a soft-edged cast shadow onto the table surface."""
    h, w = canvas.shape[:2]
    shadow_mask = np.zeros((h, w), dtype=np.float32)
    sc = (center[0] + offset[0], center[1] + offset[1])
    cv2.ellipse(shadow_mask, sc, axes, 12.0, 0, 360, 1.0, thickness=cv2.FILLED)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), sigmaX=5.0)
    factor = 1.0 - (1.0 - darken) * shadow_mask[:, :, None]
    canvas[:] = np.clip(canvas.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def draw_apple(
    canvas: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    seed: int = 1,
    angle_deg: float = 0.0,
) -> Tuple[int, int, int, int]:
    """Render a shaded red apple with subtle green patch, stem indent, specular glare, and shadow."""
    draw_cast_shadow(canvas, center, (int(radius * 1.05), int(radius * 0.72)))

    h, w = canvas.shape[:2]
    cx, cy = center
    x1, y1 = max(0, cx - radius - 4), max(0, cy - radius - 4)
    x2, y2 = min(w, cx + radius + 5), min(h, cy + radius + 5)

    yy, xx = np.mgrid[y1:y2, x1:x2].astype(np.float32)
    dx = (xx - cx) / max(1.0, float(radius))
    dy = (yy - cy) / max(1.0, float(radius))

    # Rotate local coordinates
    rad = np.deg2rad(angle_deg)
    rx = dx * np.cos(rad) + dy * np.sin(rad)
    ry = -dx * np.sin(rad) + dy * np.cos(rad)

    # Slight top stem dimple
    notch = 0.14 * np.exp(-((rx / 0.25) ** 2) - (((ry + 0.88) / 0.22) ** 2))
    r2 = rx * rx + (ry * 1.04) ** 2 + notch
    inside = r2 <= 1.0

    # Spherical shading + subtle warm yellow-green cheek
    z = np.sqrt(np.maximum(0.0, 1.0 - r2))
    light = np.clip(0.50 + 0.50 * (-0.35 * rx - 0.40 * ry + 0.84 * z), 0.35, 1.08)
    cheek = np.exp(-(((rx - 0.35) / 0.42) ** 2) - (((ry + 0.15) / 0.42) ** 2))

    # Specular highlight
    glare = np.exp(-(((rx + 0.32) / 0.16) ** 2) - (((ry + 0.36) / 0.14) ** 2))

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    b_ch = (32.0 + 18.0 * cheek) * light + 215.0 * glare
    g_ch = (42.0 + 88.0 * cheek) * light + 210.0 * glare
    r_ch = (195.0 + 20.0 * cheek) * light + 160.0 * glare

    obj = np.stack([b_ch, g_ch, r_ch], axis=-1)
    roi[inside] = np.clip(obj[inside], 0, 255)
    canvas[y1:y2, x1:x2] = roi.astype(np.uint8)
    return (x1 + 2, y1 + 2, (x2 - x1) - 4, (y2 - y1) - 4)


def draw_orange(
    canvas: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    seed: int = 2,
) -> Tuple[int, int, int, int]:
    """Render a shaded orange with dimpled citrus-peel micro-texture, specular glare, and shadow."""
    draw_cast_shadow(canvas, center, (int(radius * 1.02), int(radius * 0.72)))

    rng = np.random.default_rng(seed)
    h, w = canvas.shape[:2]
    cx, cy = center
    x1, y1 = max(0, cx - radius - 4), max(0, cy - radius - 4)
    x2, y2 = min(w, cx + radius + 5), min(h, cy + radius + 5)

    yy, xx = np.mgrid[y1:y2, x1:x2].astype(np.float32)
    dx = (xx - cx) / max(1.0, float(radius))
    dy = (yy - cy) / max(1.0, float(radius))
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0

    z = np.sqrt(np.maximum(0.0, 1.0 - r2))
    light = np.clip(0.55 + 0.45 * (-0.30 * dx - 0.35 * dy + 0.88 * z), 0.40, 1.05)

    # Citrus dimple pores (distinct high-frequency texture vs smooth apple skin)
    pores = rng.uniform(-16.0, 8.0, (y2 - y1, x2 - x1)).astype(np.float32)
    pores = cv2.GaussianBlur(pores, (3, 3), 0.6)
    glare = np.exp(-(((dx + 0.30) / 0.14) ** 2) - (((dy + 0.32) / 0.14) ** 2))

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    b_ch = (22.0 + 0.3 * pores) * light + 210.0 * glare
    g_ch = (138.0 + 1.1 * pores) * light + 195.0 * glare
    r_ch = (238.0 + 1.2 * pores) * light + 140.0 * glare

    obj = np.stack([b_ch, g_ch, r_ch], axis=-1)
    roi[inside] = np.clip(obj[inside], 0, 255)
    canvas[y1:y2, x1:x2] = roi.astype(np.uint8)
    return (x1 + 2, y1 + 2, (x2 - x1) - 4, (y2 - y1) - 4)


def draw_distractors(canvas: np.ndarray) -> None:
    """Add unrelated unknown objects: a metallic spoon and a bright blue square coaster."""
    # Metallic silver spoon (elongated handle + bowl)
    draw_cast_shadow(canvas, (760, 560), (65, 16), offset=(8, 10), darken=0.72)
    cv2.rectangle(canvas, (690, 552), (795, 564), (165, 168, 172), cv2.FILLED)
    cv2.ellipse(canvas, (812, 558), (24, 15), 0, 0, 360, (182, 185, 188), cv2.FILLED)
    cv2.ellipse(canvas, (812, 558), (15, 9), 0, 0, 360, (145, 148, 152), cv2.FILLED)

    # Bright blue rectangular block/coaster
    draw_cast_shadow(canvas, (200, 575), (46, 46), offset=(10, 12), darken=0.68)
    cv2.rectangle(canvas, (155, 535), (245, 615), (210, 95, 35), cv2.FILLED)
    cv2.rectangle(canvas, (165, 545), (235, 605), (230, 120, 55), 2)


def draw_bottle_or_carton(
    canvas: np.ndarray,
    kind: str,
    center: Tuple[int, int],
    angle_deg: float = 0.0,
    scale: float = 1.0,
) -> Tuple[int, int, int, int]:
    """Render a printed bottle or rectangular carton with rich interior label texture."""
    w_box = int(round((140 if kind == "bottle" else 130) * scale))
    h_box = int(round((72 if kind == "bottle" else 84) * scale))
    patch = np.zeros((h_box + 40, w_box + 40, 3), dtype=np.uint8)
    mask = np.zeros((h_box + 40, w_box + 40), dtype=np.uint8)
    ox, oy = 20, 20

    if kind == "bottle":
        # Dark teal-green bottle body + tapered neck + white cap + printed label
        pts = np.array([
            [ox + 5, oy + 12],
            [ox + int(w_box * 0.65), oy + 10],
            [ox + int(w_box * 0.80), oy + int(h_box * 0.30)],
            [ox + w_box - 12, oy + int(h_box * 0.30)],
            [ox + w_box - 12, oy + int(h_box * 0.70)],
            [ox + int(w_box * 0.80), oy + int(h_box * 0.70)],
            [ox + int(w_box * 0.65), oy + h_box - 10],
            [ox + 5, oy + h_box - 12],
        ], dtype=np.int32)
        cv2.fillPoly(patch, [pts], (70, 128, 52))
        cv2.fillPoly(mask, [pts], 255)
        # White screw cap
        cv2.rectangle(
            patch,
            (ox + w_box - 14, oy + int(h_box * 0.28)),
            (ox + w_box, oy + int(h_box * 0.72)),
            (240, 240, 242),
            cv2.FILLED,
        )
        cv2.rectangle(
            mask,
            (ox + w_box - 14, oy + int(h_box * 0.28)),
            (ox + w_box, oy + int(h_box * 0.72)),
            255,
            cv2.FILLED,
        )
        # Printed label with bold stripes & emblem (rich AKAZE keypoints)
        lx1, ly1 = ox + int(w_box * 0.16), oy + int(h_box * 0.18)
        lx2, ly2 = ox + int(w_box * 0.56), oy + int(h_box * 0.82)
        cv2.rectangle(patch, (lx1, ly1), (lx2, ly2), (242, 245, 248), cv2.FILLED)
        cv2.rectangle(patch, (lx1 + 4, ly1 + 4), (lx2 - 4, ly1 + 12), (40, 80, 210), cv2.FILLED)
        cv2.circle(patch, ((lx1 + lx2) // 2, (ly1 + ly2) // 2 + 2), 9, (45, 165, 45), cv2.FILLED)
        cv2.line(patch, (lx1 + 6, ly2 - 7), (lx2 - 6, ly2 - 7), (30, 30, 35), 2)
    else:
        # Rectangular amber/cream juice carton with high-contrast printed emblem
        cv2.rectangle(patch, (ox, oy), (ox + w_box, oy + h_box), (110, 190, 235), cv2.FILLED)
        cv2.rectangle(mask, (ox, oy), (ox + w_box, oy + h_box), 255, cv2.FILLED)
        cv2.rectangle(patch, (ox, oy), (ox + int(w_box * 0.24), oy + h_box), (45, 110, 205), cv2.FILLED)
        # Printed pattern & geometric star/bars inside
        cx_p, cy_p = ox + int(w_box * 0.60), oy + h_box // 2
        cv2.rectangle(patch, (cx_p - 26, cy_p - 20), (cx_p + 26, cy_p + 20), (245, 245, 245), cv2.FILLED)
        cv2.circle(patch, (cx_p - 8, cy_p), 9, (35, 130, 225), cv2.FILLED)
        cv2.rectangle(patch, (cx_p + 5, cy_p - 12), (cx_p + 20, cy_p - 4), (30, 40, 50), cv2.FILLED)
        cv2.rectangle(patch, (cx_p + 5, cy_p + 4), (cx_p + 20, cy_p + 12), (30, 40, 50), cv2.FILLED)

    ph, pw = patch.shape[:2]
    diag = int(np.ceil(np.hypot(pw, ph))) + 4
    mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle_deg, 1.0)
    mat[0, 2] += (diag - pw) / 2.0
    mat[1, 2] += (diag - ph) / 2.0
    rot_patch = cv2.warpAffine(patch, mat, (diag, diag), flags=cv2.INTER_LINEAR)
    rot_mask = cv2.warpAffine(mask, mat, (diag, diag), flags=cv2.INTER_NEAREST)

    draw_cast_shadow(canvas, center, (max(12, w_box // 2), max(12, h_box // 2)), offset=(10, 10), darken=0.68)

    ys, xs = np.nonzero(rot_mask)
    rx1, rx2 = int(xs.min()), int(xs.max()) + 1
    ry1, ry2 = int(ys.min()), int(ys.max()) + 1
    crop_p = rot_patch[ry1:ry2, rx1:rx2]
    crop_m = rot_mask[ry1:ry2, rx1:rx2] > 0

    ch, cw = crop_p.shape[:2]
    tx1 = max(0, center[0] - cw // 2)
    ty1 = max(0, center[1] - ch // 2)
    tx2 = min(canvas.shape[1], tx1 + cw)
    ty2 = min(canvas.shape[0], ty1 + ch)

    sub_p = crop_p[: ty2 - ty1, : tx2 - tx1]
    sub_m = crop_m[: ty2 - ty1, : tx2 - tx1]
    roi = canvas[ty1:ty2, tx1:tx2]
    roi[sub_m] = sub_p[sub_m]
    return (tx1, ty1, tx2 - tx1, ty2 - ty1)


class TestSyntheticPipeline(unittest.TestCase):
    """End-to-end verification of zero-shot classical detection & Zero-DL compliance."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(ROOT / "config.yaml")

    def test_apples_oranges_touching_shadows_glare_distractors(self) -> None:
        """Detect 4 apples + 4 oranges (same-class & cross-class touching), reject distractors."""
        # Reference image with 1 apple and 1 orange
        ref_img = make_textured_table(960, 720, seed=10)
        apple_ref_box = draw_apple(ref_img, (240, 320), radius=54, seed=1)
        orange_ref_box = draw_orange(ref_img, (620, 340), radius=56, seed=2)

        gallery = {"version": 1, "classes": {}}
        gallery["classes"]["apple"] = enroll_from_image(ref_img, "apple", self.config, bbox=apple_ref_box)
        gallery["classes"]["orange"] = enroll_from_image(ref_img, "orange", self.config, bbox=orange_ref_box)

        # Test scene: 4 apples + 4 oranges including same-class & cross-class touching + distractors
        scene = make_textured_table(960, 720, seed=99)
        # Touching pair 1: two apples touching horizontally
        draw_apple(scene, (180, 175), radius=52, seed=11, angle_deg=15)
        draw_apple(scene, (278, 180), radius=50, seed=12, angle_deg=-35)
        # Touching pair 2: two oranges touching diagonally
        draw_orange(scene, (620, 180), radius=54, seed=21)
        draw_orange(scene, (702, 245), radius=51, seed=22)
        # Cross-class touching pair 3: smaller apple touching larger orange
        draw_apple(scene, (420, 390), radius=48, seed=13, angle_deg=80)
        draw_orange(scene, (520, 395), radius=58, seed=23)
        # Isolated instances
        draw_apple(scene, (175, 385), radius=53, seed=14, angle_deg=120)
        draw_orange(scene, (780, 410), radius=54, seed=24)
        # Unknown distractors (spoon + bright blue square)
        draw_distractors(scene)

        result = detect_image(scene, gallery, self.config)

        self.assertEqual(result["counts"]["apple"], 4, f"Expected 4 apples, got {result}")
        self.assertEqual(result["counts"]["orange"], 4, f"Expected 4 oranges, got {result}")
        self.assertEqual(result["total_detected"], 8)
        self.assertGreaterEqual(len(result["rejected"]), 1, "Distractors should be proposed & rejected")
        self.assertLess(result["inference_ms"], 100.0, f"Exceeded 100 ms edge budget: {result['inference_ms']} ms")

        # Save visual artifacts to temp folder to verify annotation & preview rendering
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            save_gallery(gallery, tmp_dir / "gallery.yaml")
            loaded = load_gallery(tmp_dir / "gallery.yaml")
            self.assertIn("apple", loaded["classes"])
            render_gallery_preview(loaded, tmp_dir / "preview.png")
            vis = annotate_image(scene, result, loaded, show_masks=True, show_rejected=True)
            self.assertEqual(vis.shape, scene.shape)
            self.assertTrue((tmp_dir / "preview.png").exists())

    def test_bottles_and_cartons_local_features_and_no_oversplit(self) -> None:
        """Verify rigid printed packaging activates SIFT/HOG and touching cartons stay intact."""
        ref_img = make_textured_table(960, 720, seed=55)
        b_box = draw_bottle_or_carton(ref_img, "bottle", (260, 260), angle_deg=0.0, scale=1.0)
        c_box = draw_bottle_or_carton(ref_img, "carton", (620, 260), angle_deg=0.0, scale=1.0)

        gallery = {"version": 1, "classes": {}}
        gallery["classes"]["bottle"] = enroll_from_image(ref_img, "bottle", self.config, bbox=b_box)
        gallery["classes"]["carton"] = enroll_from_image(ref_img, "carton", self.config, bbox=c_box)

        self.assertTrue(gallery["classes"]["bottle"]["has_local_features"], "Bottle should activate local features")
        self.assertTrue(gallery["classes"]["carton"]["has_local_features"], "Carton should activate local features")

        scene = make_textured_table(960, 720, seed=77)
        # 4 bottles at varied rotations
        draw_bottle_or_carton(scene, "bottle", (180, 175), angle_deg=15.0)
        draw_bottle_or_carton(scene, "bottle", (440, 165), angle_deg=-40.0)
        draw_bottle_or_carton(scene, "bottle", (730, 185), angle_deg=90.0)
        draw_bottle_or_carton(scene, "bottle", (220, 440), angle_deg=155.0)
        # 4 cartons including two touching side-by-side (non-overlapping with spoon at (760, 560))
        draw_bottle_or_carton(scene, "carton", (490, 390), angle_deg=0.0)
        draw_bottle_or_carton(scene, "carton", (490, 476), angle_deg=0.0)  # Touching edge-to-edge!
        draw_bottle_or_carton(scene, "carton", (740, 405), angle_deg=32.0)
        draw_bottle_or_carton(scene, "carton", (365, 585), angle_deg=-25.0)
        # Distractor
        draw_distractors(scene)

        result = detect_image(scene, gallery, self.config)
        self.assertEqual(result["counts"]["bottle"], 4, f"Expected 4 bottles, got {result}")
        self.assertEqual(result["counts"]["carton"], 4, f"Expected 4 cartons, got {result}")
        self.assertLess(result["inference_ms"], 100.0)

    def test_grabcut_collapse_otsu_fallback(self) -> None:
        """Verify Lab chroma + Otsu fallback triggers cleanly if GrabCut collapses."""
        # Create a crop where foreground fills ~97% (forces GrabCut fraction > 0.95 or collapse)
        crop = np.full((120, 120, 3), (35, 45, 205), dtype=np.uint8)
        crop[0:2, :, :] = (200, 200, 200)
        crop[-2:, :, :] = (200, 200, 200)
        crop[:, 0:2, :] = (200, 200, 200)
        crop[:, -2:, :] = (200, 200, 200)
        lab_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
        cfg_strict = dict(self.config)
        cfg_strict["enroll"] = {
            "grabcut_iters": 2,
            "grabcut_margin_frac": 0.06,
            "grabcut_min_area_frac": 0.25,
            "grabcut_max_area_frac": 0.85,  # Force fallback cleanly
        }
        mask, method = _segment_roi_with_fallback(crop, lab_crop, cfg_strict)
        frac = float(np.count_nonzero(mask)) / float(mask.size)
        self.assertIn(method, {"lab_otsu_fallback", "ellipse_fallback"})
        self.assertGreater(frac, 0.50)

    def test_zero_dl_compliance_audit(self) -> None:
        """Verify zero deep-learning modules imported at runtime and zero cv2.dnn usage in source."""
        forbidden_modules = {
            "torch",
            "torchvision",
            "torchaudio",
            "onnxruntime",
            "tensorflow",
            "keras",
            "ultralytics",
            "transformers",
            "timm",
            "mediapipe",
            "clip",
            "open_clip",
            "mxnet",
            "caffe",
        }
        # Run an enroll + detect cycle first so all runtime imports are loaded
        ref_img = make_textured_table(640, 480, seed=5)
        box = draw_apple(ref_img, (200, 200), radius=48)
        box2 = draw_orange(ref_img, (440, 220), radius=50)
        gallery = {
            "version": 1,
            "classes": {
                "apple": enroll_from_image(ref_img, "apple", self.config, bbox=box),
                "orange": enroll_from_image(ref_img, "orange", self.config, bbox=box2),
            },
        }
        _ = detect_image(ref_img, gallery, self.config)

        loaded_forbidden = forbidden_modules.intersection(set(sys.modules.keys()))
        self.assertEqual(
            loaded_forbidden,
            set(),
            f"Deep learning modules illegally loaded into sys.modules: {loaded_forbidden}",
        )

        # Static source scan over all runtime Python files
        runtime_files: List[Path] = [
            ROOT / "enroll.py",
            ROOT / "detect.py",
            *sorted((ROOT / "src").glob("*.py")),
        ]
        for py_path in runtime_files:
            src = py_path.read_text(encoding="utf-8")
            self.assertNotIn("cv2.dnn", src, f"Forbidden cv2.dnn reference found in {py_path.name}")
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_modules, f"Forbidden import {top} in {py_path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_modules, f"Forbidden import {top} in {py_path.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
