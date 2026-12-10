"""One-shot classical product enrollment CLI and helper API.

Supports:
  1. Interactive ROI selection on a reference photo (`--interactive`)
  2. Non-interactive bounding-box selection (`--bbox x,y,w,h`)
  3. Pre-cropped exemplar image paths (default when neither `--bbox` nor `--interactive` is given)

Automatically segments the object with border-seeded GrabCut, falls back to Lab chroma + Otsu
if GrabCut collapses, extracts classical descriptors, saves `gallery.yaml`, and renders
`assets/enrolled_preview.png`.
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.descriptors import extract_region_descriptor
from src.preprocess import PreprocessedFrame, preprocess_image


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_gallery(path: str | Path) -> Dict[str, Any]:
    """Load gallery YAML and decode base64 local SIFT descriptors if present."""
    p = Path(path)
    if not p.exists():
        return {"version": 1, "classes": {}}
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {"version": 1, "classes": {}}
    for cls_data in data.get("classes", {}).values():
        b64 = cls_data.get("local_desc_b64")
        shape = cls_data.get("local_desc_shape")
        if b64 and shape:
            raw = base64.b64decode(b64.encode("ascii"))
            cls_data["local_desc"] = np.frombuffer(raw, dtype=np.uint8).reshape(tuple(shape)).copy()
        else:
            cls_data["local_desc"] = None
    return data


def save_gallery(gallery: Dict[str, Any], path: str | Path) -> None:
    """Serialize gallery cleanly to YAML (encoding local descriptor arrays in compact base64)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    serializable = {"version": int(gallery.get("version", 1)), "classes": {}}
    for cls_name, cls_data in gallery.get("classes", {}).items():
        entry = dict(cls_data)
        local_arr = entry.pop("local_desc", None)
        if local_arr is not None and isinstance(local_arr, np.ndarray) and local_arr.size > 0:
            entry["local_desc_b64"] = base64.b64encode(local_arr.astype(np.uint8).tobytes()).decode("ascii")
            entry["local_desc_shape"] = [int(local_arr.shape[0]), int(local_arr.shape[1])]
        else:
            entry.pop("local_desc_b64", None)
            entry.pop("local_desc_shape", None)
        serializable["classes"][cls_name] = entry

    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(serializable, f, sort_keys=False)


def _segment_roi_with_fallback(
    bgr_roi: np.ndarray,
    lab_roi: np.ndarray,
    config: Dict[str, Any],
    outer_bg_pad: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Tuple[np.ndarray, str]:
    """Segment object foreground mask from ROI using GrabCut with Lab+Otsu fallback."""
    en_cfg = config.get("enroll", {})
    gc_iters = int(en_cfg.get("grabcut_iters", 5))
    margin_frac = float(en_cfg.get("grabcut_margin_frac", 0.06))
    has_outer_pad = any(p > 0 for p in outer_bg_pad)
    # Explicit bbox implies object fills a substantial part of its tight box (up to ~99% for rectangles)
    min_frac = max(0.42, float(en_cfg.get("grabcut_min_area_frac", 0.15))) if has_outer_pad else float(en_cfg.get("grabcut_min_area_frac", 0.15))
    max_frac = 0.995 if has_outer_pad else float(en_cfg.get("grabcut_max_area_frac", 0.95))

    h, w = bgr_roi.shape[:2]
    pad_l, pad_t, pad_r, pad_b = outer_bg_pad
    inner_x1, inner_y1 = pad_l, pad_t
    inner_x2, inner_y2 = max(inner_x1 + 2, w - pad_r), max(inner_y1 + 2, h - pad_b)
    iw, ih = inner_x2 - inner_x1, inner_y2 - inner_y1

    # GrabCut initialization
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    if has_outer_pad:
        # User explicitly bounded the object: initialize entire interior as probable foreground
        # so edge stripes on rectangular cartons aren't biased into background.
        gc_mask[inner_y1:inner_y2, inner_x1:inner_x2] = cv2.GC_PR_FGD
        if pad_t > 0:
            gc_mask[:pad_t, :] = cv2.GC_BGD
        if pad_b > 0:
            gc_mask[h - pad_b :, :] = cv2.GC_BGD
        if pad_l > 0:
            gc_mask[:, :pad_l] = cv2.GC_BGD
        if pad_r > 0:
            gc_mask[:, w - pad_r :] = cv2.GC_BGD
    else:
        mx = max(1, int(round(iw * margin_frac)))
        my = max(1, int(round(ih * margin_frac)))
        cx1, cy1 = min(inner_x2 - 1, inner_x1 + mx), min(inner_y2 - 1, inner_y1 + my)
        cx2, cy2 = max(cx1 + 1, inner_x2 - mx), max(cy1 + 1, inner_y2 - my)
        gc_mask[cy1:cy2, cx1:cx2] = cv2.GC_PR_FGD
        b_px = max(1, int(round(0.03 * min(h, w))))
        gc_mask[:b_px, :] = cv2.GC_BGD
        gc_mask[-b_px:, :] = cv2.GC_BGD
        gc_mask[:, :b_px] = cv2.GC_BGD
        gc_mask[:, -b_px:] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    seg_method = "grabcut"
    mask = np.zeros((h, w), dtype=np.uint8)

    try:
        cv2.grabCut(
            bgr_roi, gc_mask, None, bgd_model, fgd_model, gc_iters, cv2.GC_INIT_WITH_MASK
        )
        fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        mask = fg_bin
    except cv2.error:
        mask = np.zeros((h, w), dtype=np.uint8)

    inner_area = float(max(1, iw * ih))
    inner_fg = mask[inner_y1:inner_y2, inner_x1:inner_x2]
    frac = float(np.count_nonzero(inner_fg)) / inner_area

    # Detect if GrabCut sliced off a printed label or cap by checking interior edge energy recall
    edge_recall_low = False
    if has_outer_pad and frac >= min_frac and frac <= max_frac:
        gx_i = cv2.Sobel(lab_roi[inner_y1:inner_y2, inner_x1:inner_x2, 0], cv2.CV_32F, 1, 0, ksize=3)
        gy_i = cv2.Sobel(lab_roi[inner_y1:inner_y2, inner_x1:inner_x2, 0], cv2.CV_32F, 0, 1, ksize=3)
        emag = cv2.magnitude(gx_i, gy_i)
        # Ignore outer 2 px border of bbox
        if emag.shape[0] > 6 and emag.shape[1] > 6:
            emag_in = emag[2:-2, 2:-2]
            fg_in = cv2.dilate(inner_fg, np.ones((5, 5), dtype=np.uint8))[2:-2, 2:-2] > 0
            tot_e = float(np.sum(emag_in > 25.0))
            if tot_e >= 20.0:
                kept_e = float(np.sum((emag_in > 25.0) & fg_in))
                if (kept_e / tot_e) < 0.72:
                    edge_recall_low = True

    if frac < min_frac or frac > max_frac or edge_recall_low:
        # Automatic Lab chroma + Otsu fallback (saturating distance at 50 prevents bright stripes skewing Otsu)
        seg_method = "lab_otsu_fallback"
        if has_outer_pad:
            bg_mask_pad = np.zeros((h, w), dtype=bool)
            if pad_t > 0:
                bg_mask_pad[:pad_t, :] = True
            if pad_b > 0:
                bg_mask_pad[h - pad_b :, :] = True
            if pad_l > 0:
                bg_mask_pad[:, :pad_l] = True
            if pad_r > 0:
                bg_mask_pad[:, w - pad_r :] = True
            border_strip = lab_roi[bg_mask_pad].astype(np.float32)
        else:
            border_strip = np.concatenate(
                [
                    lab_roi[0, :, :],
                    lab_roi[-1, :, :],
                    lab_roi[:, 0, :],
                    lab_roi[:, -1, :],
                ],
                axis=0,
            ).astype(np.float32)

        bg_med = np.median(border_strip, axis=0)
        lab_f = lab_roi.astype(np.float32)
        dist = np.sqrt(
            0.45 * (lab_f[:, :, 0] - bg_med[0]) ** 2
            + (lab_f[:, :, 1] - bg_med[1]) ** 2
            + (lab_f[:, :, 2] - bg_med[2]) ** 2
        )

        # Include local edges so multi-colored labels on white/neutral cartons stay unified;
        # cap Lab distance at 35 so both moderate-contrast cream and high-contrast stripes join foreground.
        gx = cv2.Sobel(lab_roi[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab_roi[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
        edge_boost = cv2.GaussianBlur(cv2.magnitude(gx, gy), (5, 5), 0)
        sal = np.minimum(dist, 35.0) + 0.35 * np.minimum(edge_boost, 35.0)
        sal_max = max(1.0, float(sal.max()))
        sal_u8 = np.clip((sal / sal_max) * 255.0, 0, 255).astype(np.uint8)

        _, otsu_mask = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))

        if has_outer_pad:
            # Constrain fallback to inside user's explicit bbox & keep multi-part components >= 6%
            in_box_mask = np.zeros_like(otsu_mask)
            in_box_mask[inner_y1:inner_y2, inner_x1:inner_x2] = otsu_mask[inner_y1:inner_y2, inner_x1:inner_x2]
            n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(in_box_mask, connectivity=8)
            kept = np.zeros_like(otsu_mask)
            for cid in range(1, n_cc):
                if float(stats[cid, cv2.CC_STAT_AREA]) >= 0.06 * inner_area:
                    kept[cc_lbl == cid] = 255
            # Bridge multi-part pieces (e.g., bottle cap + label + body) and fill internal holes
            kept = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
            mask = kept
        else:
            n_cc, cc_lbl, stats, centroids = cv2.connectedComponentsWithStats(otsu_mask, connectivity=8)
            cy_roi, cx_roi = h / 2.0, w / 2.0
            best_cid = -1
            best_score = -1e9
            for cid in range(1, n_cc):
                a = float(stats[cid, cv2.CC_STAT_AREA])
                if a < 0.08 * inner_area:
                    continue
                d_cent = float(np.hypot(centroids[cid][0] - cx_roi, centroids[cid][1] - cy_roi))
                sc = a - 12.0 * d_cent
                if sc > best_score:
                    best_score = sc
                    best_cid = cid
            mask = (cc_lbl == best_cid).astype(np.uint8) * 255 if best_cid >= 1 else otsu_mask

        frac_otsu = float(np.count_nonzero(mask[inner_y1:inner_y2, inner_x1:inner_x2])) / inner_area
        if frac_otsu < 0.10 or (not has_outer_pad and frac_otsu > 0.97):
            seg_method = "ellipse_fallback"
            mask = np.zeros((h, w), dtype=np.uint8)
            center = ((inner_x1 + inner_x2) // 2, (inner_y1 + inner_y2) // 2)
            axes = (max(2, int(round(iw * 0.43))), max(2, int(round(ih * 0.43))))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, thickness=cv2.FILLED)

    # Clean mask, fill internal holes, and keep largest coherent foreground contour
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(mask)
    if cnts:
        # Keep contours whose area is >= 10% of largest (preserves cap+body if not yet bridged)
        max_a = max(cv2.contourArea(c) for c in cnts)
        for c in cnts:
            if cv2.contourArea(c) >= 0.12 * max_a:
                cv2.drawContours(clean_mask, [c], -1, 255, thickness=cv2.FILLED)
    return clean_mask, seg_method


def _encode_preview_tile(
    bgr_roi: np.ndarray,
    mask_roi: np.ndarray,
    class_name: str,
    akaze_count: int,
    has_local: bool,
    seg_method: str,
) -> str:
    """Create compact PNG base64 visual tile for gallery inspection."""
    tile_h = 160
    h, w = bgr_roi.shape[:2]
    scale = tile_h / float(max(1, h))
    tw = max(40, int(round(w * scale)))

    vis_left = cv2.resize(bgr_roi, (tw, tile_h), interpolation=cv2.INTER_AREA)
    m_res = cv2.resize(mask_roi, (tw, tile_h), interpolation=cv2.INTER_NEAREST)

    cnts, _ = cv2.findContours(m_res, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis_left, cnts, -1, (0, 255, 0), 2)

    vis_right = np.full_like(vis_left, 32)
    fg = m_res > 0
    vis_right[fg] = vis_left[fg]

    pair = np.hstack([vis_left, vis_right])
    banner = np.full((42, pair.shape[1], 3), 24, dtype=np.uint8)
    local_tag = "ON" if has_local else "OFF"
    cv2.putText(
        banner,
        f"{class_name} | kp={akaze_count} local={local_tag}",
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        f"seg={seg_method}",
        (6, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (160, 220, 160),
        1,
        cv2.LINE_AA,
    )
    combined = np.vstack([banner, pair])
    ok, buf = cv2.imencode(".png", combined)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_gallery_preview(gallery: Dict[str, Any], out_path: str | Path) -> None:
    """Render all enrolled classes with masks and local_features flags to an image grid."""
    tiles: List[np.ndarray] = []
    for cls_data in gallery.get("classes", {}).values():
        b64 = cls_data.get("preview_png_b64")
        if not b64:
            continue
        raw = np.frombuffer(base64.b64decode(b64.encode("ascii")), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is not None:
            tiles.append(img)

    if not tiles:
        return

    max_h = max(t.shape[0] for t in tiles)
    padded_tiles = []
    for t in tiles:
        if t.shape[0] < max_h:
            pad_b = max_h - t.shape[0]
            t = cv2.copyMakeBorder(t, 0, pad_b, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        padded_tiles.append(t)
        padded_tiles.append(np.full((max_h, 10, 3), 18, dtype=np.uint8))

    canvas = np.hstack(padded_tiles[:-1])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def enroll_from_image(
    image_bgr: np.ndarray,
    class_name: str,
    config: Dict[str, Any],
    bbox: Optional[Tuple[int, int, int, int]] = None,
    same_scale: bool = False,
) -> Dict[str, Any]:
    """Extract a 1-shot classical class signature from a reference photo or exemplar crop."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError(f"Empty image passed for class '{class_name}'.")

    orig_h, orig_w = image_bgr.shape[:2]
    desc_cfg = config.get("descriptors", {})
    local_min_kp = int(desc_cfg.get("local_min_keypoints", 12))

    if bbox is not None:
        bx, by, bw, bh = [int(v) for v in bbox]
        if bw <= 4 or bh <= 4:
            raise ValueError(f"Invalid bbox dimensions for '{class_name}': {bbox}")

        frame: PreprocessedFrame = preprocess_image(image_bgr, config, is_tight_crop=False)
        s = frame.scale
        fh, fw = frame.bgr.shape[:2]

        sx1 = max(0, int(np.floor(bx * s)))
        sy1 = max(0, int(np.floor(by * s)))
        sx2 = min(fw, int(np.ceil((bx + bw) * s)))
        sy2 = min(fh, int(np.ceil((by + bh) * s)))

        pad = max(4, int(round(0.08 * min(sx2 - sx1, sy2 - sy1))))
        rx1 = max(0, sx1 - pad)
        ry1 = max(0, sy1 - pad)
        rx2 = min(fw, sx2 + pad)
        ry2 = min(fh, sy2 + pad)

        outer_pad = (sx1 - rx1, sy1 - ry1, rx2 - sx2, ry2 - sy2)
        roi_bgr = frame.bgr[ry1:ry2, rx1:rx2]
        roi_lab = frame.lab[ry1:ry2, rx1:rx2]
        roi_mask, seg_method = _segment_roi_with_fallback(roi_bgr, roi_lab, config, outer_pad)

        ys, xs = np.nonzero(roi_mask)
        if ys.size < 25:
            raise RuntimeError(f"Enrollment segmentation failed for '{class_name}'.")
        lx1, lx2 = int(xs.min()), int(xs.max()) + 1
        ly1, ly2 = int(ys.min()), int(ys.max()) + 1
        tight_bbox = (rx1 + lx1, ry1 + ly1, rx1 + lx2, ry1 + ly2)
        tight_mask = roi_mask[ly1:ly2, lx1:lx2]
        scale_calibrated = bool((bw * bh) / float(orig_w * orig_h) < 0.45) or same_scale
    else:
        # Standalone exemplar crop path
        crop = image_bgr
        if not same_scale and max(orig_h, orig_w) > 220:
            ratio = 180.0 / float(max(orig_h, orig_w))
            crop = cv2.resize(
                crop,
                (max(16, int(round(orig_w * ratio))), max(16, int(round(orig_h * ratio)))),
                interpolation=cv2.INTER_AREA,
            )
        frame = preprocess_image(crop, config, is_tight_crop=True)
        fh, fw = frame.bgr.shape[:2]
        roi_mask, seg_method = _segment_roi_with_fallback(frame.bgr, frame.lab, config)
        ys, xs = np.nonzero(roi_mask)
        if ys.size < 25:
            raise RuntimeError(f"Enrollment segmentation failed on crop for '{class_name}'.")
        lx1, lx2 = int(xs.min()), int(xs.max()) + 1
        ly1, ly2 = int(ys.min()), int(ys.max()) + 1
        tight_bbox = (lx1, ly1, lx2, ly2)
        tight_mask = roi_mask[ly1:ly2, lx1:lx2]
        scale_calibrated = bool(same_scale)

    reg_desc = extract_region_descriptor(
        frame,
        tight_bbox,
        tight_mask,
        config,
        include_local=True,
        compute_flipped_hog=True,
    )
    has_local = bool(reg_desc.local_count >= local_min_kp)
    if not has_local:
        local_desc_store = None
        hog_0_store = None
        hog_180_store = None
    else:
        local_desc_store = reg_desc.local_desc
        hog_0_store = reg_desc.hog_0.tolist() if reg_desc.hog_0 is not None else None
        hog_180_store = reg_desc.hog_180.tolist() if reg_desc.hog_180 is not None else None

    x1, y1, x2, y2 = tight_bbox
    preview_b64 = _encode_preview_tile(
        frame.bgr[y1:y2, x1:x2],
        tight_mask,
        class_name,
        reg_desc.local_count,
        has_local,
        seg_method,
    )

    return {
        "class_name": class_name,
        "ab_hist": reg_desc.ab_hist.tolist(),
        "l_norm_hist": reg_desc.l_norm_hist.tolist(),
        "texture_hist": reg_desc.texture_hist.tolist(),
        "shape_vec": reg_desc.shape_vec.tolist(),
        "ref_area_working": float(reg_desc.area),
        "scale_calibrated": scale_calibrated,
        "has_local_features": has_local,
        "local_count": int(reg_desc.local_count),
        "local_desc": local_desc_store,
        "hog_0": hog_0_store,
        "hog_180": hog_180_store,
        "glare_fraction": round(float(reg_desc.glare_fraction), 4),
        "seg_method": seg_method,
        "preview_png_b64": preview_b64,
    }


def _parse_bbox(raw: str) -> Tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected x,y,w,h for --bbox, got '{raw}'")
    return parts[0], parts[1], parts[2], parts[3]


def _parse_item_spec(spec: str) -> Tuple[str, str, Optional[Tuple[int, int, int, int]]]:
    """Parse --item 'class_name=path/to/img.jpg[:x,y,w,h]'."""
    if "=" not in spec:
        raise ValueError(f"Invalid --item '{spec}'. Expected class=image[:x,y,w,h]")
    cls_name, rest = spec.split("=", 1)
    # Handle Windows drive letters (e.g., C:\img.jpg:10,20,30,40) safely by checking last ':'
    bbox: Optional[Tuple[int, int, int, int]] = None
    img_path = rest
    if ":" in rest:
        head, tail = rest.rsplit(":", 1)
        if tail.count(",") == 3 and all(p.strip().lstrip("-").isdigit() for p in tail.split(",")):
            img_path = head
            bbox = _parse_bbox(tail)
    return cls_name.strip(), img_path.strip(), bbox


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1-shot classical CV product enrollment (saves gallery.yaml + mask preview)."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--gallery", default="gallery.yaml", help="Path to output gallery YAML")
    parser.add_argument("--preview", default="assets/enrolled_preview.png", help="Debug mask preview PNG")
    parser.add_argument("--class", dest="class_name", help="Product class name (e.g. apple)")
    parser.add_argument("--image", help="Path to reference photo or cropped exemplar image")
    parser.add_argument("--bbox", help="Optional ROI box x,y,w,h in original image coordinates")
    parser.add_argument("--interactive", action="store_true", help="Interactively draw ROI with mouse")
    parser.add_argument("--same-scale", action="store_true", help="Treat standalone crop as same camera scale")
    parser.add_argument("--reset", action="store_true", help="Reset gallery before enrolling")
    parser.add_argument(
        "--item",
        action="append",
        default=[],
        help="Batch enrollment spec: class=path[:x,y,w,h] (repeatable)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    gallery = {"version": 1, "classes": {}} if args.reset else load_gallery(args.gallery)

    tasks: List[Tuple[str, str, Optional[Tuple[int, int, int, int]], bool]] = []
    for spec in args.item:
        c_name, i_path, box = _parse_item_spec(spec)
        tasks.append((c_name, i_path, box, False))

    if args.class_name and args.image:
        box = _parse_bbox(args.bbox) if args.bbox else None
        tasks.append((args.class_name.strip(), args.image.strip(), box, args.interactive))

    if not tasks:
        parser.error("Provide either --class/--image or one or more --item specs.")

    for cls_name, img_path, box, is_interactive in tasks:
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not read enrollment image: {img_path}")

        if is_interactive and box is None:
            win_title = f"Select 1 exemplar for '{cls_name}' (ENTER/SPACE confirm, C cancel)"
            roi = cv2.selectROI(win_title, img, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow(win_title)
            if roi[2] <= 0 or roi[3] <= 0:
                raise RuntimeError(f"ROI selection cancelled for '{cls_name}'.")
            box = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))

        entry = enroll_from_image(img, cls_name, config, bbox=box, same_scale=args.same_scale)
        gallery["classes"][cls_name] = entry

        sv = entry["shape_vec"]
        print(
            f"[ENROLLED] {cls_name:<12s} | seg={entry['seg_method']:<18s} "
            f"| area={entry['ref_area_working']:7.0f}px | circ={sv[0]:.2f} AR={sv[2]:.2f} "
            f"| kp={entry['local_count']:3d} local_features={'ON' if entry['has_local_features'] else 'OFF'}"
        )

    save_gallery(gallery, args.gallery)
    render_gallery_preview(gallery, args.preview)
    print(f"Saved gallery -> {args.gallery}")
    print(f"Saved mask preview -> {args.preview}")


if __name__ == "__main__":
    main()
