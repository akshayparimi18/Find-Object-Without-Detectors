"""Pure classical CV zero-shot object detector CLI and inference API."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from enroll import load_config, load_gallery
from src.descriptors import RegionDescriptor, extract_region_descriptor
from src.matcher import DetectionResult, RejectedCandidate, match_proposals
from src.preprocess import preprocess_image
from src.proposals import generate_proposals

# Distinct high-contrast BGR palette (assigned deterministically by enrolled class order)
_CLASS_PALETTE: List[Tuple[int, int, int]] = [
    (46, 204, 113),   # Emerald green
    (0, 140, 255),    # Vivid orange
    (255, 191, 0),    # Deep sky / cyan-blue
    (180, 105, 255),  # Pink-violet
    (60, 220, 220),   # Gold-yellow
    (255, 110, 110),  # Cornflower blue
]


def _scale_box_to_orig(
    bbox: Tuple[int, int, int, int],
    scale: float,
    orig_shape: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Map working-resolution bbox back to original image coordinates."""
    oh, ow = orig_shape
    x1, y1, x2, y2 = bbox
    inv = 1.0 / max(1e-6, scale)
    ox1 = max(0, min(ow - 1, int(round(x1 * inv))))
    oy1 = max(0, min(oh - 1, int(round(y1 * inv))))
    ox2 = max(ox1 + 1, min(ow, int(round(x2 * inv))))
    oy2 = max(oy1 + 1, min(oh, int(round(y2 * inv))))
    return (ox1, oy1, ox2, oy2)


def detect_image(
    image_bgr: np.ndarray,
    gallery: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Run full classical CV inference and return detections, counts, and latency metrics."""
    if not gallery.get("classes"):
        raise ValueError("Gallery has no enrolled classes. Run enroll.py first.")

    t_start = time.perf_counter()

    t0 = time.perf_counter()
    frame = preprocess_image(image_bgr, config, is_tight_crop=False)
    t1 = time.perf_counter()

    proposals, _ = generate_proposals(frame, gallery, config)
    t2 = time.perf_counter()

    descriptors: List[RegionDescriptor] = [
        extract_region_descriptor(
            frame, prop.bbox, prop.mask_crop, config, include_local=False
        )
        for prop in proposals
    ]
    t3 = time.perf_counter()

    detections, rejected = match_proposals(frame, proposals, descriptors, gallery, config)
    t4 = time.perf_counter()

    total_ms = (t4 - t_start) * 1000.0
    stages_ms = {
        "preprocess_ms": round((t1 - t0) * 1000.0, 2),
        "proposals_ms": round((t2 - t1) * 1000.0, 2),
        "descriptors_ms": round((t3 - t2) * 1000.0, 2),
        "matching_ms": round((t4 - t3) * 1000.0, 2),
    }

    counts: Dict[str, int] = {cls_name: 0 for cls_name in gallery["classes"].keys()}
    for det in detections:
        counts[det.class_name] = counts.get(det.class_name, 0) + 1

    scaled_dets: List[Dict[str, Any]] = []
    for idx, det in enumerate(detections, start=1):
        orig_box = _scale_box_to_orig(det.bbox, frame.scale, frame.orig_shape)
        scaled_dets.append(
            {
                "id": idx,
                "class_name": det.class_name,
                "confidence": round(float(det.confidence), 4),
                "bbox_xyxy": list(orig_box),
                "working_bbox_xyxy": list(det.bbox),
                "area_working_px": int(det.area),
                "cues": det.cues,
                "proposal_source": det.proposal_source,
                "mask_crop": det.mask_crop,
            }
        )

    scaled_rej: List[Dict[str, Any]] = []
    for rej in rejected:
        orig_box = _scale_box_to_orig(rej.bbox, frame.scale, frame.orig_shape)
        scaled_rej.append(
            {
                "bbox_xyxy": list(orig_box),
                "best_class": rej.best_class,
                "best_score": rej.best_score,
                "reason": rej.reason,
                "cues": rej.cues,
            }
        )

    return {
        "orig_shape": list(frame.orig_shape),
        "working_shape": list(frame.bgr.shape[:2]),
        "scale": round(float(frame.scale), 6),
        "inference_ms": round(float(total_ms), 2),
        "stage_timings_ms": stages_ms,
        "counts": counts,
        "total_detected": len(scaled_dets),
        "detections": scaled_dets,
        "rejected": scaled_rej,
    }


def annotate_image(
    image_bgr: np.ndarray,
    result: Dict[str, Any],
    gallery: Dict[str, Any],
    show_masks: bool = False,
    show_rejected: bool = False,
) -> np.ndarray:
    """Draw labeled bounding boxes, optional masks, class count HUD, and inference latency."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    class_order = list(gallery.get("classes", {}).keys())
    color_map = {
        cls_name: _CLASS_PALETTE[idx % len(_CLASS_PALETTE)]
        for idx, cls_name in enumerate(class_order)
    }

    box_thick = max(2, int(round(min(h, w) / 360.0)))
    font_scale = max(0.50, min(1.05, min(h, w) / 950.0))
    font_thick = max(1, int(round(font_scale * 2.0)))

    if show_masks:
        overlay = vis.copy()
        for det in result["detections"]:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            m_crop = det["mask_crop"]
            if m_crop is None or x2 <= x1 or y2 <= y1:
                continue
            m_resized = cv2.resize(m_crop, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            fg = m_resized > 0
            col = color_map.get(det["class_name"], (0, 255, 0))
            roi = overlay[y1:y2, x1:x2]
            roi[fg] = (0.65 * roi[fg] + 0.35 * np.array(col, dtype=np.float32)).astype(np.uint8)
            cnts, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis[y1:y2, x1:x2], cnts, -1, col, max(1, box_thick - 1))
        vis = cv2.addWeighted(overlay, 0.70, vis, 0.30, 0)

    if show_rejected:
        for rej in result["rejected"]:
            x1, y1, x2, y2 = rej["bbox_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (140, 140, 140), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"REJ:{rej['reason']}",
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.38, font_scale * 0.7),
                (160, 160, 160),
                1,
                cv2.LINE_AA,
            )

    for det in result["detections"]:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        col = color_map.get(det["class_name"], (46, 204, 113))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, box_thick, cv2.LINE_AA)

        label = f"{det['class_name']} {det['confidence'] * 100.0:.0f}%"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick
        )
        pad_x, pad_y = 6, 4
        pill_h = th + baseline + 2 * pad_y
        py2 = y1 if y1 - pill_h >= 0 else min(h, y1 + pill_h)
        py1 = max(0, py2 - pill_h)
        px1 = max(0, min(w - tw - 2 * pad_x, x1))
        px2 = min(w, px1 + tw + 2 * pad_x)

        cv2.rectangle(vis, (px1, py1), (px2, py2), col, cv2.FILLED)
        cv2.putText(
            vis,
            label,
            (px1 + pad_x, py2 - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (18, 18, 18),
            font_thick,
            cv2.LINE_AA,
        )

    # Top HUD bar with per-class counts and pure CPU inference latency
    count_parts = [f"{k}: {v}" for k, v in result["counts"].items()]
    hud_line = "  |  ".join(count_parts) + f"   ||   Total: {result['total_detected']}  |  {result['inference_ms']:.1f} ms (CPU Classical CV)"
    hud_scale = max(0.48, min(0.80, w / 1250.0))
    (hw, hh), hb = cv2.getTextSize(hud_line, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, 2)
    bar_h = hh + hb + 18
    bar_w = min(w, hw + 28)

    hud_bg = vis[:bar_h, :bar_w].copy()
    cv2.rectangle(vis, (0, 0), (bar_w, bar_h), (20, 22, 26), cv2.FILLED)
    vis[:bar_h, :bar_w] = cv2.addWeighted(vis[:bar_h, :bar_w], 0.80, hud_bg, 0.20, 0)
    cv2.putText(
        vis,
        hud_line,
        (12, hh + 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        hud_scale,
        (240, 245, 250),
        2,
        cv2.LINE_AA,
    )

    return vis


def _serialize_json_safe(result: Dict[str, Any], image_path: str) -> Dict[str, Any]:
    """Strip large mask arrays before writing clean JSON summary."""
    clean_dets = []
    for d in result["detections"]:
        item = {k: v for k, v in d.items() if k != "mask_crop"}
        clean_dets.append(item)
    return {
        "image_path": image_path,
        "orig_shape": result["orig_shape"],
        "working_shape": result["working_shape"],
        "inference_ms": result["inference_ms"],
        "stage_timings_ms": result["stage_timings_ms"],
        "counts": result["counts"],
        "total_detected": result["total_detected"],
        "detections": clean_dets,
        "rejected": result["rejected"],
    }


def _print_report(image_path: str, result: Dict[str, Any]) -> None:
    st = result["stage_timings_ms"]
    print("=" * 78)
    print(f"Image: {image_path}  (orig={result['orig_shape'][1]}x{result['orig_shape'][0]}, "
          f"work={result['working_shape'][1]}x{result['working_shape'][0]})")
    print(
        f"CPU Inference Latency: {result['inference_ms']:.2f} ms  "
        f"[prep={st['preprocess_ms']:.1f}, prop={st['proposals_ms']:.1f}, "
        f"desc={st['descriptors_ms']:.1f}, match={st['matching_ms']:.1f}]"
    )
    counts_str = ", ".join(f"{k}: {v}" for k, v in result["counts"].items())
    print(f"Per-Class Counts: {counts_str}  (Total={result['total_detected']}, Rejected={len(result['rejected'])})")
    print("-" * 78)
    if not result["detections"]:
        print("  No enrolled products matched.")
    else:
        for d in result["detections"]:
            cues = d["cues"]
            local_str = f" local={cues['local']:.2f}" if cues.get("local") is not None else ""
            x1, y1, x2, y2 = d["bbox_xyxy"]
            print(
                f"  #{d['id']:2d} {d['class_name']:<12s} {d['confidence'] * 100:5.1f}%  "
                f"box=[{x1:4d},{y1:4d},{x2:4d},{y2:4d}]  "
                f"color={cues['color']:.2f} tex={cues['texture']:.2f} shape={cues['shape']:.2f}{local_str}"
            )
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-shot classical CV object detector (no YOLO / no deep learning)."
    )
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--gallery", default="gallery.yaml", help="Enrolled gallery YAML")
    parser.add_argument("--config", default="config.yaml", help="Pipeline config YAML")
    parser.add_argument("--output", default="assets/output_labeled.png", help="Annotated output image")
    parser.add_argument("--json", dest="json_out", default="assets/detections.json", help="JSON summary output")
    parser.add_argument("--show-masks", action="store_true", help="Overlay instance masks & contours")
    parser.add_argument("--show-rejected", action="store_true", help="Draw rejected distractor boxes")
    args = parser.parse_args()

    config = load_config(args.config)
    gallery = load_gallery(args.gallery)
    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read input image: {args.image}")

    result = detect_image(image_bgr, gallery, config)
    _print_report(args.image, result)

    annotated = annotate_image(
        image_bgr, result, gallery, show_masks=args.show_masks, show_rejected=args.show_rejected
    )
    out_img = Path(args.output)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), annotated)

    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_serialize_json_safe(result, args.image), f, indent=2)

    print(f"Saved annotated image -> {out_img}")
    print(f"Saved JSON summary    -> {out_json}")


if __name__ == "__main__":
    main()
