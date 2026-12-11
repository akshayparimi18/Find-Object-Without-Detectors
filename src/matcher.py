"""Zero-shot classical matcher with adaptive weights, hard cue floors, margin check, and Mask-IoU NMS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.descriptors import RegionDescriptor, extract_local_features
from src.preprocess import PreprocessedFrame
from src.proposals import CandidateProposal


@dataclass
class DetectionResult:
    """Accepted object detection in working-image coordinates."""

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    mask_crop: np.ndarray
    area: int
    cues: Dict[str, Optional[float]]
    proposal_source: str


@dataclass
class RejectedCandidate:
    """Rejected region proposal with diagnostic reason for rejection."""

    bbox: Tuple[int, int, int, int]
    best_class: str
    best_score: float
    reason: str
    cues: Dict[str, Optional[float]]


_BF_MATCHER = cv2.BFMatcher(cv2.NORM_L2)


def bhattacharyya_similarity(p: np.ndarray, q: np.ndarray) -> float:
    """Compute bounded Bhattacharyya coefficient in [0, 1] between two PDFs."""
    prod = np.maximum(p, 0.0) * np.maximum(q, 0.0)
    return float(np.clip(np.sum(np.sqrt(prod)), 0.0, 1.0))


def compute_shape_similarity(cand_shape: np.ndarray, ref_shape: np.ndarray) -> float:
    """Compute rotation- and scale-invariant geometry similarity in [0, 1]."""
    c_circ, c_sol, c_ar, c_ext, c_h1, c_h2, _ = cand_shape
    r_circ, r_sol, r_ar, r_ext, r_h1, r_h2, _ = ref_shape

    s_circ = float(np.exp(-(((c_circ - r_circ) / 0.24) ** 2)))
    s_sol = float(np.exp(-(((c_sol - r_sol) / 0.18) ** 2)))
    s_ar = float(np.exp(-(((c_ar - r_ar) / 0.26) ** 2)))
    s_ext = float(np.exp(-(((c_ext - r_ext) / 0.22) ** 2)))

    # Use even-order Hu moments (h1, h2); h3 flips sign around zero on symmetric rectangles
    hu_dist = float(np.mean(np.abs([c_h1 - r_h1, c_h2 - r_h2])))
    s_hu = float(np.exp(-((hu_dist / 1.8) ** 2)))

    return float(0.28 * s_circ + 0.18 * s_sol + 0.26 * s_ar + 0.16 * s_ext + 0.12 * s_hu)


def _compute_adaptive_weights(
    gallery: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Adjust base (color, texture, shape) weights using inter-class separability at enrollment."""
    m_cfg = config.get("matcher", {})
    base = m_cfg.get("base_weights", {})
    w_c = float(base.get("color", 0.48))
    w_t = float(base.get("texture", 0.24))
    w_s = float(base.get("shape", 0.28))
    base_vec = np.array([w_c, w_t, w_s], dtype=np.float32)
    base_vec /= float(base_vec.sum())

    classes = list(gallery.get("classes", {}).values())
    boost = float(m_cfg.get("adaptive_interclass_boost", 0.28))
    if len(classes) < 2 or boost <= 0.0:
        return float(base_vec[0]), float(base_vec[1]), float(base_vec[2])

    ab_w = float(m_cfg.get("color_ab_weight", 0.82))
    seps = []
    for i in range(len(classes)):
        ci = classes[i]
        ab_i = np.asarray(ci["ab_hist"], dtype=np.float32)
        l_i = np.asarray(ci["l_norm_hist"], dtype=np.float32)
        t_i = np.asarray(ci["texture_hist"], dtype=np.float32)
        s_i = np.asarray(ci["shape_vec"], dtype=np.float32)
        for j in range(i + 1, len(classes)):
            cj = classes[j]
            ab_j = np.asarray(cj["ab_hist"], dtype=np.float32)
            l_j = np.asarray(cj["l_norm_hist"], dtype=np.float32)
            t_j = np.asarray(cj["texture_hist"], dtype=np.float32)
            s_j = np.asarray(cj["shape_vec"], dtype=np.float32)

            c_sim = ab_w * bhattacharyya_similarity(ab_i, ab_j) + (1.0 - ab_w) * bhattacharyya_similarity(l_i, l_j)
            t_sim = bhattacharyya_similarity(t_i, t_j)
            s_sim = compute_shape_similarity(s_i, s_j)
            seps.append([1.0 - c_sim, 1.0 - t_sim, 1.0 - s_sim])

    mean_sep = np.mean(np.array(seps, dtype=np.float32), axis=0)
    sep_sum = float(mean_sep.sum())
    if sep_sum > 1e-4:
        sep_norm = mean_sep / sep_sum
        adapted = (1.0 - boost) * base_vec + boost * sep_norm
        adapted = np.maximum(adapted, 0.14)
        adapted /= float(adapted.sum())
        return float(adapted[0]), float(adapted[1]), float(adapted[2])

    return float(base_vec[0]), float(base_vec[1]), float(base_vec[2])


def _compute_local_similarity(
    cand_local: Optional[np.ndarray],
    cand_hog: Optional[np.ndarray],
    cand_ar: float,
    cls_data: Dict[str, Any],
) -> Optional[float]:
    """Compare PCA-aligned HOG and SIFT descriptors when local features are active."""
    hog_sim = None
    if cand_hog is not None and cls_data.get("hog_0") is not None:
        ref_0 = np.asarray(cls_data["hog_0"], dtype=np.float32)
        sim_0 = float(np.dot(cand_hog, ref_0))
        sim_180 = sim_0
        if cls_data.get("hog_180") is not None:
            ref_180 = np.asarray(cls_data["hog_180"], dtype=np.float32)
            sim_180 = float(np.dot(cand_hog, ref_180))
        hog_sim = float(np.clip(max(sim_0, sim_180), 0.0, 1.0))

    kp_sim = None
    raw_ref_local = cls_data.get("local_desc_f32", cls_data.get("local_desc"))
    if (
        raw_ref_local is not None
        and len(raw_ref_local) >= 6
        and cand_local is not None
        and len(cand_local) >= 4
    ):
        ref_des = raw_ref_local if raw_ref_local.dtype == np.float32 else np.asarray(raw_ref_local, dtype=np.float32)
        cand_des = cand_local if cand_local.dtype == np.float32 else cand_local.astype(np.float32)
        knn = _BF_MATCHER.knnMatch(cand_des, ref_des, k=2)
        good = 0
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good += 1
        denom = max(6.0, 0.28 * float(len(ref_des)))
        kp_sim = float(np.clip(good / denom, 0.0, 1.0))

    if hog_sim is None and kp_sim is None:
        return None
    if kp_sim is None:
        return hog_sim
    if hog_sim is None:
        return kp_sim

    if cand_ar < 0.85:
        return float(0.55 * hog_sim + 0.45 * kp_sim)
    return float(0.25 * hog_sim + 0.75 * kp_sim)


def _mask_iou_nms(
    detections: List[DetectionResult],
    iou_thresh: float,
    overlap_thresh: float,
) -> List[DetectionResult]:
    """Suppress duplicate detections using pixel-level Mask IoU (preserves touching items)."""
    if len(detections) <= 1:
        return detections

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[DetectionResult] = []

    for cand in ordered:
        cx1, cy1, cx2, cy2 = cand.bbox
        suppress = False
        for prev in kept:
            px1, py1, px2, py2 = prev.bbox
            ix1 = max(cx1, px1)
            iy1 = max(cy1, py1)
            ix2 = min(cx2, px2)
            iy2 = min(cy2, py2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            m_c = cand.mask_crop[iy1 - cy1 : iy2 - cy1, ix1 - cx1 : ix2 - cx1] > 0
            m_p = prev.mask_crop[iy1 - py1 : iy2 - py1, ix1 - px1 : ix2 - px1] > 0
            inter = int(np.count_nonzero(m_c & m_p))
            if inter == 0:
                continue

            union = cand.area + prev.area - inter
            iou = inter / max(1.0, float(union))
            overlap_min = inter / max(1.0, float(min(cand.area, prev.area)))
            if iou > iou_thresh or overlap_min > overlap_thresh:
                suppress = True
                break
        if not suppress:
            kept.append(cand)

    return kept


def match_proposals(
    frame: PreprocessedFrame,
    proposals: List[CandidateProposal],
    descriptors: List[RegionDescriptor],
    gallery: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[List[DetectionResult], List[RejectedCandidate]]:
    """Score proposals against enrolled gallery, apply gated rejection and Mask-IoU NMS."""
    classes: Dict[str, Any] = gallery.get("classes", {})
    if not classes or not proposals:
        return [], []

    m_cfg = config.get("matcher", {})
    ab_w = float(m_cfg.get("color_ab_weight", 0.82))
    local_blend = float(m_cfg.get("local_feature_blend", 0.26))
    min_color = float(m_cfg.get("min_color_sim", 0.38))
    min_shape = float(m_cfg.get("min_shape_sim", 0.45))
    min_texture = float(m_cfg.get("min_texture_sim", 0.28))
    min_total = float(m_cfg.get("min_total_score", 0.56))
    min_margin = float(m_cfg.get("min_class_margin", 0.04))
    scale_min = float(m_cfg.get("scale_ratio_min", 0.35))
    scale_max = float(m_cfg.get("scale_ratio_max", 2.85))
    soft_scale_w = float(m_cfg.get("soft_scale_weight", 0.07))
    nms_iou = float(m_cfg.get("nms_mask_iou_thresh", 0.35))
    nms_overlap = float(m_cfg.get("nms_mask_overlap_thresh", 0.50))

    w_c, w_t, w_s = _compute_adaptive_weights(gallery, config)
    prepared_classes = []
    any_local_active = False
    for cls_name, cls_data in classes.items():
        has_loc = bool(cls_data.get("has_local_features", False))
        any_local_active = any_local_active or has_loc
        entry = {
            "name": cls_name,
            "data": cls_data,
            "ab_hist": np.asarray(cls_data["ab_hist"], dtype=np.float32),
            "l_norm_hist": np.asarray(cls_data["l_norm_hist"], dtype=np.float32),
            "texture_hist": np.asarray(cls_data["texture_hist"], dtype=np.float32),
            "shape_vec": np.asarray(cls_data["shape_vec"], dtype=np.float32),
            "has_local": has_loc,
            "scale_cal": bool(cls_data.get("scale_calibrated", False)),
            "ref_area": float(cls_data.get("ref_area_working", 0.0)),
        }
        if has_loc and cls_data.get("local_desc") is not None:
            entry["data"] = dict(cls_data)
            entry["data"]["local_desc_f32"] = np.asarray(cls_data["local_desc"], dtype=np.float32)
        prepared_classes.append(entry)

    accepted: List[DetectionResult] = []
    rejected: List[RejectedCandidate] = []

    for prop, desc in zip(proposals, descriptors):
        # Extract local features lazily only if at least one class uses them and candidate passes basic shape/color
        cand_local_cache: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None

        scored_classes: List[Tuple[str, float, Dict[str, Optional[float]], Optional[str]]] = []

        for pc in prepared_classes:
            cls_name = pc["name"]
            cls_data = pc["data"]
            ref_ab = pc["ab_hist"]
            ref_l = pc["l_norm_hist"]
            ref_tex = pc["texture_hist"]
            ref_shape = pc["shape_vec"]

            c_sim = (
                ab_w * bhattacharyya_similarity(desc.ab_hist, ref_ab)
                + (1.0 - ab_w) * bhattacharyya_similarity(desc.l_norm_hist, ref_l)
            )
            t_sim = bhattacharyya_similarity(desc.texture_hist, ref_tex)
            s_sim = compute_shape_similarity(desc.shape_vec, ref_shape)

            global_score = w_c * c_sim + w_t * t_sim + w_s * s_sim
            local_sim: Optional[float] = None
            final_score = global_score

            # Conditional local feature verification only if global cues clear hard floor gates
            if (
                cls_data.get("has_local_features", False)
                and c_sim >= min_color
                and s_sim >= min_shape
                and t_sim >= min_texture
            ):
                if cand_local_cache is None and any_local_active:
                    c_local, _, c_hog, _ = extract_local_features(
                        frame, prop.bbox, prop.mask_crop, config, compute_flipped_hog=False
                    )
                    cand_local_cache = (c_local, c_hog)
                if cand_local_cache is not None:
                    local_sim = _compute_local_similarity(
                        cand_local_cache[0], cand_local_cache[1], float(desc.shape_vec[2]), cls_data
                    )
                    if local_sim is not None:
                        final_score = (1.0 - local_blend) * global_score + local_blend * local_sim

            # Soft scale penalty and bounds when enrollment reference scale is calibrated
            scale_fail_reason: Optional[str] = None
            if cls_data.get("scale_calibrated", False) and float(cls_data.get("ref_area_working", 0.0)) > 0:
                ratio = prop.area / float(cls_data["ref_area_working"])
                if ratio < scale_min or ratio > scale_max:
                    scale_fail_reason = f"scale_bounds(ratio={ratio:.2f})"
                else:
                    log_dev = abs(float(np.log2(max(ratio, 1e-4))))
                    if log_dev > 0.65:
                        final_score = max(0.0, final_score - soft_scale_w * (log_dev - 0.65))

            cues = {
                "color": round(float(c_sim), 4),
                "texture": round(float(t_sim), 4),
                "shape": round(float(s_sim), 4),
                "local": round(float(local_sim), 4) if local_sim is not None else None,
            }
            scored_classes.append((cls_name, float(final_score), cues, scale_fail_reason))

        scored_classes.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score, best_cues, scale_reason = scored_classes[0]
        second_score = scored_classes[1][1] if len(scored_classes) >= 2 else 0.0

        # Apply deterministic hard floor gates & top-1 vs top-2 margin check
        reject_reason: Optional[str] = None
        if float(best_cues["color"]) < min_color:
            reject_reason = f"color_floor({best_cues['color']:.2f}<{min_color:.2f})"
        elif float(best_cues["shape"]) < min_shape:
            reject_reason = f"shape_floor({best_cues['shape']:.2f}<{min_shape:.2f})"
        elif float(best_cues["texture"]) < min_texture:
            reject_reason = f"texture_floor({best_cues['texture']:.2f}<{min_texture:.2f})"
        elif scale_reason is not None:
            reject_reason = scale_reason
        elif best_score < min_total:
            reject_reason = f"total_score({best_score:.2f}<{min_total:.2f})"
        elif len(scored_classes) >= 2 and (best_score - second_score) < min_margin:
            reject_reason = f"class_margin({best_score - second_score:.3f}<{min_margin:.3f})"

        if reject_reason is not None:
            rejected.append(
                RejectedCandidate(
                    bbox=prop.bbox,
                    best_class=best_name,
                    best_score=round(best_score, 4),
                    reason=reject_reason,
                    cues=best_cues,
                )
            )
        else:
            accepted.append(
                DetectionResult(
                    class_name=best_name,
                    confidence=round(best_score, 4),
                    bbox=prop.bbox,
                    mask_crop=prop.mask_crop,
                    area=prop.area,
                    cues=best_cues,
                    proposal_source=prop.source,
                )
            )

    nms_kept = _mask_iou_nms(accepted, iou_thresh=nms_iou, overlap_thresh=nms_overlap)
    return nms_kept, rejected
