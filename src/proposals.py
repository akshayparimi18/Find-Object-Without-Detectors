"""Hybrid candidate proposal generation, seam-aware watershed, and concavity splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from src.preprocess import PreprocessedFrame


@dataclass
class CandidateProposal:
    """Single segmented region proposal at working-image resolution."""

    proposal_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) inclusive-exclusive
    mask_crop: np.ndarray            # uint8 (h, w) values 0 or 255 aligned to bbox
    area: int
    source: str = "watershed"


def _fit_bg_clusters(
    frame: PreprocessedFrame,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit multi-modal background color clusters (mu, sigma) in (L_norm, a*, b*)."""
    prop_cfg = cfg.get("proposals", {})
    k_target = int(prop_cfg.get("bg_clusters", 2))
    min_sigma = np.array(
        prop_cfg.get("bg_min_sigma", [12.0, 6.5, 6.5]), dtype=np.float32
    )

    hs, ws = frame.small_shape
    l_small = cv2.resize(frame.L_norm, (ws, hs), interpolation=cv2.INTER_AREA)
    a_small = cv2.resize(frame.a, (ws, hs), interpolation=cv2.INTER_AREA)
    b_small = cv2.resize(frame.b, (ws, hs), interpolation=cv2.INTER_AREA)

    bg_mask = frame.bg_mask_small
    if np.count_nonzero(bg_mask) < 24:
        bg_mask = np.ones((hs, ws), dtype=bool)

    samples = np.column_stack(
        [l_small[bg_mask], a_small[bg_mask], b_small[bg_mask]]
    ).astype(np.float32)

    if samples.shape[0] > 2000:
        step = max(1, samples.shape[0] // 2000)
        samples = samples[::step]

    k = min(max(1, k_target), max(1, samples.shape[0] // 24))
    if k >= 2:
        # Deterministic quantile initialization avoids OpenCV RNG variance across runs
        l_vals = samples[:, 0]
        med_l = float(np.median(l_vals))
        init_lbl = (l_vals >= med_l).astype(np.int32).reshape(-1, 1)
        if np.all(init_lbl == init_lbl[0]):
            init_lbl[: len(init_lbl) // 2] = 1 - init_lbl[0]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, centers = cv2.kmeans(
            samples, k, init_lbl, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
        )
        labels = labels.ravel()
        mus: List[np.ndarray] = []
        sigmas: List[np.ndarray] = []
        for idx in range(k):
            pts = samples[labels == idx]
            if pts.shape[0] < 8:
                continue
            med = np.median(pts, axis=0)
            mad = np.median(np.abs(pts - med), axis=0) * 1.4826
            sig = np.maximum(mad, min_sigma)
            mus.append(centers[idx].astype(np.float32))
            sigmas.append(sig.astype(np.float32))
        if mus:
            return np.stack(mus, axis=0), np.stack(sigmas, axis=0)

    med = np.median(samples, axis=0).astype(np.float32)
    mad = np.median(np.abs(samples - med), axis=0).astype(np.float32) * 1.4826
    sig = np.maximum(mad, min_sigma).astype(np.float32)
    return med[None, :], sig[None, :]


def _compute_class_backprojections(
    frame: PreprocessedFrame,
    gallery: Optional[Dict[str, Any]],
    bg_dist: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[List[str], np.ndarray, List[float]]:
    """Compute top-down class pixel likelihood maps P_c(x, y) in [0, 1] and class ref areas."""
    h, w = frame.L.shape
    if not gallery or not gallery.get("classes"):
        return [], np.zeros((0, h, w), dtype=np.float32), []

    prop_cfg = cfg.get("proposals", {})
    desc_cfg = cfg.get("descriptors", {})
    ab_bins = int(desc_cfg.get("ab_bins", 16))
    l_bins = int(desc_cfg.get("l_norm_bins", 8))
    l_weight = float(prop_cfg.get("backproj_l_weight", 0.45))

    # Compute LUT lookup at 1/2 resolution then upsample linearly for 4x speed
    half_w, half_h = max(32, w // 2), max(32, h // 2)
    lab_half = cv2.resize(frame.lab, (half_w, half_h), interpolation=cv2.INTER_AREA)
    ln_half = cv2.resize(frame.L_norm_u8, (half_w, half_h), interpolation=cv2.INTER_AREA)
    bg_half = cv2.resize(bg_dist, (half_w, half_h), interpolation=cv2.INTER_AREA)

    if ab_bins == 16:
        ia = (lab_half[:, :, 1] >> 4).astype(np.intp)
        ib = (lab_half[:, :, 2] >> 4).astype(np.intp)
    else:
        ia = np.clip((lab_half[:, :, 1].astype(np.float32) * (ab_bins / 256.0)).astype(np.intp), 0, ab_bins - 1)
        ib = np.clip((lab_half[:, :, 2].astype(np.float32) * (ab_bins / 256.0)).astype(np.intp), 0, ab_bins - 1)

    if l_bins == 8:
        il = (ln_half >> 5).astype(np.intp)
    else:
        il = np.clip((ln_half.astype(np.float32) * (l_bins / 256.0)).astype(np.intp), 0, l_bins - 1)

    bg_gate = np.clip((bg_half - 1.4) / 1.2, 0.0, 1.0).astype(np.float32)

    names: List[str] = []
    maps: List[np.ndarray] = []
    ref_areas: List[float] = []
    for cls_name, cls_data in gallery["classes"].items():
        ab_hist = np.asarray(cls_data["ab_hist"], dtype=np.float32).reshape(ab_bins, ab_bins)
        l_hist = np.asarray(cls_data["l_norm_hist"], dtype=np.float32).reshape(l_bins)

        ab_max = max(float(ab_hist.max()), 1e-6)
        l_max = max(float(l_hist.max()), 1e-6)
        ab_lut = np.sqrt(np.clip(ab_hist / ab_max, 0.0, 1.0)).astype(np.float32)
        l_lut = np.sqrt(np.clip(l_hist / l_max, 0.0, 1.0)).astype(np.float32)

        prob_half = ab_lut[ia, ib] * ((1.0 - l_weight) + l_weight * l_lut[il]) * bg_gate
        prob_half = cv2.GaussianBlur(prob_half, (3, 3), 0)
        prob_full = cv2.resize(prob_half, (w, h), interpolation=cv2.INTER_LINEAR)
        maps.append(prob_full)
        names.append(cls_name)
        ref_areas.append(float(cls_data.get("ref_area_working", 0.0)))

    return names, np.stack(maps, axis=0), ref_areas


def _fill_internal_holes(mask: np.ndarray, max_hole_area: int) -> np.ndarray:
    """Fill small internal holes (e.g., glare gaps) without closing large inter-object rings."""
    filled = mask.copy()
    contours, hierarchy = cv2.findContours(
        filled, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return filled
    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        # Parent >= 0 indicates an interior hole contour
        if hier[idx][3] >= 0:
            area = cv2.contourArea(cnt)
            if 0 < area <= max_hole_area:
                cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    return filled


def _split_cc_watershed(
    cc_mask: np.ndarray,
    frame_roi_lab: np.ndarray,
    edge_roi: np.ndarray,
    class_probs_roi: np.ndarray,
    class_ref_areas: List[float],
    min_obj_area: int,
    min_ref_area: Optional[float],
    cfg: Dict[str, Any],
) -> List[np.ndarray]:
    """Separate touching instances within a connected component using seam-aware watershed."""
    prop_cfg = cfg.get("proposals", {})
    dt_sigma = float(prop_cfg.get("watershed_dt_sigma", 1.8))
    cfg_min_dist = int(prop_cfg.get("watershed_min_peak_dist", 20))
    peak_rel = float(prop_cfg.get("watershed_peak_rel_thresh", 0.36))
    valley_ratio = float(prop_cfg.get("watershed_valley_ratio", 0.82))
    alpha = float(prop_cfg.get("watershed_seam_alpha", 1.1))
    beta = float(prop_cfg.get("watershed_class_seam_beta", 1.8))

    dt = cv2.distanceTransform(cc_mask, cv2.DIST_L2, 5)
    dt_smooth = cv2.GaussianBlur(dt, (0, 0), sigmaX=dt_sigma, sigmaY=dt_sigma)

    # Restrict seam barriers to object interior so outer contour doesn't suppress peaks
    erode_k = np.ones((3, 3), dtype=np.uint8)
    interior = cv2.erode(cc_mask, erode_k, iterations=2) > 0
    if np.count_nonzero(interior) < 9:
        interior = cc_mask > 0

    class_seam = np.zeros_like(edge_roi, dtype=np.float32)
    class_contrast = np.zeros_like(edge_roi, dtype=np.float32)
    if class_probs_roi.shape[0] >= 2:
        grads = []
        for c in range(class_probs_roi.shape[0]):
            gx = cv2.Sobel(class_probs_roi[c], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(class_probs_roi[c], cv2.CV_32F, 0, 1, ksize=3)
            grads.append(cv2.magnitude(gx, gy))
        raw_c_seam = np.max(np.stack(grads, axis=0), axis=0)
        c_max = max(0.25, float(raw_c_seam[interior].max()) * 0.85) if np.any(interior) else 1.0
        class_seam = np.clip(raw_c_seam / c_max, 0.0, 1.0)

        sorted_p = np.sort(class_probs_roi, axis=0)
        class_contrast = np.clip(sorted_p[-1] - sorted_p[-2], 0.0, 1.0)

    seam = np.where(
        interior,
        np.clip(alpha * edge_roi + beta * class_seam, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    # Gentle edge suppression avoids fracturing printed labels/glare into false peaks,
    # while strong class_seam separates cross-class touching objects cleanly.
    seed_score = dt_smooth * np.clip(1.0 - 0.68 * class_seam - 0.18 * np.where(interior, edge_roi, 0.0), 0.25, 1.0)
    max_score = float(seed_score.max())
    if max_score <= 1.0:
        return [cc_mask]

    if min_ref_area is not None and min_ref_area > 0:
        min_ref_radius = float(np.sqrt(min_ref_area / np.pi))
        min_peak_dist = max(12, min(cfg_min_dist, int(round(0.90 * min_ref_radius))))
    else:
        min_peak_dist = cfg_min_dist

    win_size = max(5, (min_peak_dist // 2) * 2 + 1)
    local_max = maximum_filter(seed_score, size=win_size)
    peak_mask = (
        (seed_score == local_max)
        & (cc_mask > 0)
        & (seed_score >= max(3.0, peak_rel * max_score))
        & (dt >= 4.5)
    )

    py, px = np.nonzero(peak_mask)
    if py.size <= 1:
        return [cc_mask]

    cc_area = int(np.count_nonzero(cc_mask))
    order = np.argsort(seed_score[py, px])[::-1]
    peaks: List[Tuple[int, int]] = []
    any_cross_class = False

    for idx in order:
        y, x = int(py[idx]), int(px[idx])
        keep = True
        for qy, qx in peaks:
            dist = float(np.hypot(y - qy, x - qx))
            if dist < min_peak_dist:
                keep = False
                break
            # Verify whether (y,x) and (qy,qx) represent distinct objects or one elongated/printed item
            n_pts = max(8, int(np.ceil(dist)))
            ly = np.rint(np.linspace(y, qy, n_pts)).astype(np.int32)
            lx = np.rint(np.linspace(x, qx, n_pts)).astype(np.int32)
            mask_on_line = cc_mask[ly, lx]
            if np.all(mask_on_line > 0):
                dt_line = dt_smooth[ly, lx]
                endpoint_min = max(1e-3, min(float(dt_smooth[y, x]), float(dt_smooth[qy, qx])))
                dt_ratio = float(dt_line.min()) / endpoint_min
                has_waist = dt_ratio < valley_ratio

                cross_class = False
                pair_ref_area = min_ref_area or 0.0
                if class_probs_roi.shape[0] >= 2:
                    p_vec = np.sort(class_probs_roi[:, y, x])
                    q_vec = np.sort(class_probs_roi[:, qy, qx])
                    c_p = int(np.argmax(class_probs_roi[:, y, x]))
                    c_q = int(np.argmax(class_probs_roi[:, qy, qx]))
                    if (
                        c_p != c_q
                        and (p_vec[-1] - p_vec[-2]) > 0.18
                        and (q_vec[-1] - q_vec[-2]) > 0.18
                        and float(class_seam[ly, lx].max()) > 0.22
                    ):
                        # Combined blob of two different classes must be large enough for both objects
                        sum_ref = (
                            (class_ref_areas[c_p] if c_p < len(class_ref_areas) else 0.0)
                            + (class_ref_areas[c_q] if c_q < len(class_ref_areas) else 0.0)
                        )
                        if sum_ref <= 0.0 or cc_area >= 0.68 * sum_ref:
                            cross_class = True
                    elif c_p == c_q and c_p < len(class_ref_areas) and class_ref_areas[c_p] > 0:
                        # Use the specific class's reference area so large cartons aren't treated as oversized bottles
                        pair_ref_area = class_ref_areas[c_p]
                elif class_probs_roi.shape[0] == 1 and class_ref_areas:
                    pair_ref_area = class_ref_areas[0]

                oversized = bool(pair_ref_area > 0 and cc_area > 1.58 * pair_ref_area)
                has_edge_seam = oversized and float(edge_roi[ly, lx].max()) > 0.40
                inside_inscribed = dist < 0.92 * max(float(dt[y, x]), float(dt[qy, qx]))
                asym_bump = min(float(dt[y, x]), float(dt[qy, qx])) < 0.62 * max(float(dt[y, x]), float(dt[qy, qx]))
                if (inside_inscribed and not cross_class and (not has_edge_seam or asym_bump)) or not (
                    has_waist or cross_class or has_edge_seam
                ):
                    keep = False
                    break
                if cross_class:
                    any_cross_class = True
        if keep:
            peaks.append((y, x))

    if len(peaks) <= 1:
        return [cc_mask]

    # Build scale-normalized distances so small-touching-large stays balanced
    h, w = cc_mask.shape
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    norm_dists = []
    for ky, kx in peaks:
        rad_sq = float(dt[ky, kx] ** 2) + 1.0
        norm_dists.append(((yy - ky) ** 2 + (xx - kx) ** 2) / rad_sq)
    norm_stack = np.stack(norm_dists, axis=0)
    nearest_idx = np.argmin(norm_stack, axis=0)
    fg_bool = cc_mask > 0

    if not any_cross_class:
        # Same-class touching: exact scale-normalized Voronoi/Apollonius partition inside cc_mask.
        # Immune to internal printed stripes and avoids background leaking inward on DT surfaces.
        out_masks: List[np.ndarray] = []
        for i in range(len(peaks)):
            sub = ((nearest_idx == i) & fg_bool).astype(np.uint8) * 255
            if np.count_nonzero(sub) < min_obj_area:
                continue
            n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) >= min_obj_area:
                    out_masks.append((cc_lbl == cid).astype(np.uint8) * 255)
        return out_masks if out_masks else [cc_mask]

    min_norm_dist = np.min(norm_stack, axis=0)
    markers = np.zeros((h, w), dtype=np.int32)
    for i in range(len(peaks)):
        basin = fg_bool & (nearest_idx == i) & (min_norm_dist <= 0.28)
        if not np.any(basin):
            ky, kx = peaks[i]
            markers[ky, kx] = i + 1
        else:
            markers[basin] = i + 1

    bg_label = len(peaks) + 1
    bg_certain = cv2.dilate(cc_mask, erode_k, iterations=1) == 0
    markers[bg_certain] = bg_label

    # Cross-class touching: flood along color & class-likelihood gradients
    lab_smooth = cv2.GaussianBlur(frame_roi_lab, (3, 3), 0).astype(np.float32)
    ch0 = np.clip(lab_smooth[:, :, 0] + 90.0 * seam, 0, 255)
    ch1 = np.clip(lab_smooth[:, :, 1] + 55.0 * class_contrast, 0, 255)
    ch2 = np.clip(lab_smooth[:, :, 2] - 55.0 * class_contrast, 0, 255)
    topo = np.stack([ch0, ch1, ch2], axis=-1).astype(np.uint8)

    ws_markers = cv2.watershed(topo, markers)

    out_masks = []
    for label_id in range(1, len(peaks) + 1):
        sub = ((ws_markers == label_id) & fg_bool).astype(np.uint8) * 255
        if np.count_nonzero(sub) < min_obj_area:
            continue
        # Keep coherent connected components
        n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        for cid in range(1, n_cc):
            c_area = int(stats[cid, cv2.CC_STAT_AREA])
            if c_area >= min_obj_area:
                out_masks.append((cc_lbl == cid).astype(np.uint8) * 255)

    return out_masks if out_masks else [cc_mask]


def _concavity_split_mask(
    mask: np.ndarray,
    min_obj_area: int,
    effective_min_ref_area: float,
    cfg: Dict[str, Any],
    depth: int = 0,
) -> List[np.ndarray]:
    """Gated concavity-defect split for touching blobs missed by watershed."""
    if depth >= 2:
        return [mask]

    prop_cfg = cfg.get("proposals", {})
    area_gate = float(prop_cfg.get("concavity_area_ratio_gate", 1.35))
    max_solidity = float(prop_cfg.get("concavity_max_solidity", 0.86))
    min_defect_depth = float(prop_cfg.get("concavity_min_defect_depth", 9.0))
    min_opposing_deg = float(prop_cfg.get("concavity_min_opposing_deg", 105.0))

    area = int(np.count_nonzero(mask))
    if area < 2 * min_obj_area:
        return [mask]
    if effective_min_ref_area > 0 and area <= area_gate * effective_min_ref_area:
        return [mask]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [mask]
    cnt = max(contours, key=cv2.contourArea)
    cnt_area = float(cv2.contourArea(cnt))
    hull_pts = cv2.convexHull(cnt, returnPoints=True)
    hull_area = float(cv2.contourArea(hull_pts))
    if hull_area <= 1.0:
        return [mask]

    solidity = cnt_area / hull_area
    if solidity >= max_solidity:
        return [mask]

    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3 or len(cnt) < 6:
        return [mask]

    try:
        defects = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        return [mask]
    if defects is None or len(defects) < 2:
        return [mask]

    # Collect deep defects with inward unit vectors (chord midpoint -> valley point)
    valleys: List[Tuple[np.ndarray, float, np.ndarray]] = []
    for d in defects[:, 0, :]:
        s_idx, e_idx, f_idx, d_raw = int(d[0]), int(d[1]), int(d[2]), float(d[3])
        d_px = d_raw / 256.0
        if d_px < min_defect_depth:
            continue
        p_start = cnt[s_idx, 0].astype(np.float32)
        p_end = cnt[e_idx, 0].astype(np.float32)
        p_far = cnt[f_idx, 0].astype(np.float32)
        mid = 0.5 * (p_start + p_end)
        vec = p_far - mid
        norm = float(np.linalg.norm(vec))
        if norm < 1e-3:
            continue
        valleys.append((p_far, d_px, vec / norm))

    if len(valleys) < 2:
        return [mask]

    cos_thresh = float(np.cos(np.deg2rad(min_opposing_deg)))
    ys, xs = np.nonzero(mask)
    max_dim = float(max(ys.max() - ys.min(), xs.max() - xs.min())) + 1.0

    best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
    best_score = -1.0
    for i in range(len(valleys)):
        pi, di, vi = valleys[i]
        for j in range(i + 1, len(valleys)):
            pj, dj, vj = valleys[j]
            if float(np.dot(vi, vj)) > cos_thresh:
                continue
            chord_len = float(np.linalg.norm(pi - pj))
            if chord_len < 6.0 or chord_len > 0.72 * max_dim:
                continue
            # Ensure midpoint of cut passes through foreground interior
            mid_pt = np.rint(0.5 * (pi + pj)).astype(np.int32)
            mx, my = int(mid_pt[0]), int(mid_pt[1])
            if not (0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1]):
                continue
            if mask[my, mx] == 0:
                continue
            score = (di + dj) / (chord_len + 10.0)
            if score > best_score:
                best_score = score
                best_pair = (pi, pj)

    if best_pair is None:
        return [mask]

    cut_mask = mask.copy()
    p1 = (int(round(best_pair[0][0])), int(round(best_pair[0][1])))
    p2 = (int(round(best_pair[1][0])), int(round(best_pair[1][1])))
    cv2.line(cut_mask, p1, p2, 0, thickness=2)

    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(cut_mask, connectivity=8)
    halves: List[np.ndarray] = []
    solidities: List[float] = []
    for cid in range(1, n_cc):
        c_area = int(stats[cid, cv2.CC_STAT_AREA])
        if c_area < min_obj_area:
            continue
        sub = (cc_lbl == cid).astype(np.uint8) * 255
        sub_cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not sub_cnts:
            continue
        sc = max(sub_cnts, key=cv2.contourArea)
        sh = cv2.contourArea(cv2.convexHull(sc))
        solidities.append(float(cv2.contourArea(sc)) / max(1.0, float(sh)))
        halves.append(sub)

    if len(halves) < 2 or float(np.mean(solidities)) <= solidity + 0.03:
        return [mask]

    final_masks: List[np.ndarray] = []
    for h_mask in halves:
        final_masks.extend(
            _concavity_split_mask(
                h_mask, min_obj_area, effective_min_ref_area, cfg, depth=depth + 1
            )
        )
    return final_masks


def _estimate_effective_min_ref_area(
    fg_mask: np.ndarray,
    gallery: Optional[Dict[str, Any]],
    min_obj_area: int,
) -> float:
    """Resolve minimum single-object reference area for concavity-split gating."""
    if not gallery or not gallery.get("classes"):
        return 0.0

    calibrated_areas = []
    all_areas = []
    for cls_data in gallery["classes"].values():
        ref_a = float(cls_data.get("ref_area_working", 0.0))
        if ref_a > 0:
            all_areas.append(ref_a)
            if cls_data.get("scale_calibrated", False):
                calibrated_areas.append(ref_a)

    if calibrated_areas:
        return min(calibrated_areas)
    if not all_areas:
        return 0.0

    # Uncalibrated tight-crop enrollment: check if scene compact blobs match ref scale
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    compact_areas = []
    for cid in range(1, n_cc):
        a = int(stats[cid, cv2.CC_STAT_AREA])
        if a < min_obj_area:
            continue
        x, y, w, h, _ = stats[cid]
        sub = (cc_lbl[y : y + h, x : x + w] == cid).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        ha = float(cv2.contourArea(cv2.convexHull(c)))
        if ha > 1.0 and float(cv2.contourArea(c)) / ha >= 0.88:
            compact_areas.append(float(a))

    min_ref = min(all_areas)
    if compact_areas:
        q25 = float(np.percentile(compact_areas, 25.0))
        if 0.40 <= (q25 / min_ref) <= 2.50:
            return min_ref
        return q25
    return 0.0


def generate_proposals(
    frame: PreprocessedFrame,
    gallery: Optional[Dict[str, Any]],
    config: Dict[str, Any],
) -> Tuple[List[CandidateProposal], Dict[str, np.ndarray]]:
    """Generate separated instance proposals using hybrid foreground + seam-aware watershed."""
    rt_cfg = config.get("runtime", {})
    pp_cfg = config.get("preprocess", {})
    prop_cfg = config.get("proposals", {})

    h, w = frame.L.shape
    img_area = h * w
    min_obj_area = max(
        int(rt_cfg.get("min_object_area_px", 350)),
        int(round(float(rt_cfg.get("min_object_area_ratio", 0.0022)) * img_area)),
    )
    max_obj_area = int(round(float(rt_cfg.get("max_object_area_ratio", 0.42)) * img_area))

    mus, sigmas = _fit_bg_clusters(frame, config)

    # Minimum normalized Mahalanobis distance and squared chroma distance to background clusters
    bg_dist_sq = np.full((h, w), np.inf, dtype=np.float32)
    chroma_sq = np.full((h, w), np.inf, dtype=np.float32)
    for k in range(mus.shape[0]):
        dl = (frame.L_norm - mus[k, 0]) * (1.0 / sigmas[k, 0])
        ca = frame.a - mus[k, 1]
        cb = frame.b - mus[k, 2]
        da = ca * (1.0 / sigmas[k, 1])
        db = cb * (1.0 / sigmas[k, 2])
        d2 = dl * dl + da * da + db * db
        c2 = ca * ca + cb * cb
        bg_dist_sq = np.minimum(bg_dist_sq, d2)
        chroma_sq = np.minimum(chroma_sq, c2)

    bg_dist = np.sqrt(bg_dist_sq)

    # Bottom-up foreground cue (color/reflectance deviation + local edge density)
    edge_density = cv2.boxFilter(frame.edge_mag, -1, (7, 7))
    mahal_thresh = float(prop_cfg.get("bg_mahalanobis_thresh", 3.15))
    edge_w = float(prop_cfg.get("edge_energy_weight", 0.32))
    fg_score = (bg_dist * (1.0 / max(0.5, mahal_thresh))) + edge_w * edge_density
    fg_bottomup = fg_score >= 1.0

    # Top-down exemplar backprojection cue
    _, class_probs, class_ref_areas = _compute_class_backprojections(frame, gallery, bg_dist, config)
    if class_probs.shape[0] > 0:
        top_prob = np.max(class_probs, axis=0)
        fg_topdown = top_prob >= float(prop_cfg.get("backproj_thresh", 0.16))
    else:
        top_prob = np.zeros((h, w), dtype=np.float32)
        fg_topdown = np.zeros((h, w), dtype=bool)

    # Cast shadow suppression (preserves pitch-black objects and high-chroma objects)
    l_drop = frame.L_illum - frame.L
    l_ratio = frame.L / np.maximum(frame.L_illum, 1.0)
    s_l_drop = float(pp_cfg.get("shadow_l_drop", 16.0))
    s_min_l_ratio = float(pp_cfg.get("shadow_min_l_ratio", 0.45))
    s_max_chroma = float(pp_cfg.get("shadow_max_chroma_shift", 11.5))
    s_max_chroma_sq = s_max_chroma * s_max_chroma
    s_max_chroma_rim_sq = (1.25 * s_max_chroma) ** 2
    s_max_edge = float(pp_cfg.get("shadow_max_edge_norm", 0.35))
    s_max_cls = float(pp_cfg.get("shadow_max_class_prob", 0.68))

    shadow_core = (
        (l_drop > s_l_drop)
        & (l_ratio > s_min_l_ratio)
        & (chroma_sq < s_max_chroma_sq)
        & (frame.edge_mag < s_max_edge)
        & (top_prob < s_max_cls)
    )
    shadow_rim_candidate = (
        (l_drop > 0.65 * s_l_drop)
        & (l_ratio > s_min_l_ratio)
        & (chroma_sq < s_max_chroma_rim_sq)
        & (frame.edge_mag < 0.55)
        & (top_prob < s_max_cls)
    )
    shadow_dilated = (
        cv2.dilate(shadow_core.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    )
    shadow_mask = shadow_core | (shadow_dilated & shadow_rim_candidate)

    fg_raw = ((fg_bottomup | fg_topdown) & (~shadow_mask)).astype(np.uint8) * 255

    open_k = int(prop_cfg.get("morph_open_ksize", 3))
    close_k = int(prop_cfg.get("morph_close_ksize", 5))
    if open_k >= 3:
        fg_clean = cv2.morphologyEx(
            fg_raw, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8)
        )
    else:
        fg_clean = fg_raw
    if close_k >= 3:
        fg_clean = cv2.morphologyEx(
            fg_clean, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8)
        )
    fg_clean = _fill_internal_holes(fg_clean, max_hole_area=max(64, img_area // 12))

    eff_min_ref_area = _estimate_effective_min_ref_area(fg_clean, gallery, min_obj_area)

    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
    proposals: List[CandidateProposal] = []
    prop_id = 0
    pad = 4

    for cid in range(1, n_cc):
        c_area = int(stats[cid, cv2.CC_STAT_AREA])
        if c_area < min_obj_area or c_area > max_obj_area:
            continue

        x, y, bw, bh, _ = stats[cid]
        x1 = max(0, int(x) - pad)
        y1 = max(0, int(y) - pad)
        x2 = min(w, int(x + bw) + pad)
        y2 = min(h, int(y + bh) + pad)

        cc_roi = ((cc_lbl[y1:y2, x1:x2] == cid).astype(np.uint8)) * 255
        lab_roi = frame.lab[y1:y2, x1:x2]
        edge_roi = frame.edge_mag[y1:y2, x1:x2]
        probs_roi = class_probs[:, y1:y2, x1:x2] if class_probs.shape[0] > 0 else class_probs

        ws_masks = _split_cc_watershed(
            cc_roi, lab_roi, edge_roi, probs_roi, class_ref_areas, min_obj_area, eff_min_ref_area or None, config
        )

        source_tag = "watershed" if len(ws_masks) > 1 else "component"
        for sub_mask in ws_masks:
            conc_masks = _concavity_split_mask(
                sub_mask, min_obj_area, eff_min_ref_area, config
            )
            sub_source = "concavity" if len(conc_masks) > 1 else source_tag
            for inst_mask in conc_masks:
                ys, xs = np.nonzero(inst_mask)
                if ys.size < min_obj_area:
                    continue
                lx1, lx2 = int(xs.min()), int(xs.max()) + 1
                ly1, ly2 = int(ys.min()), int(ys.max()) + 1
                tight_mask = inst_mask[ly1:ly2, lx1:lx2].copy()
                gx1, gy1 = x1 + lx1, y1 + ly1
                gx2, gy2 = x1 + lx2, y1 + ly2
                proposals.append(
                    CandidateProposal(
                        proposal_id=prop_id,
                        bbox=(gx1, gy1, gx2, gy2),
                        mask_crop=tight_mask,
                        area=int(np.count_nonzero(tight_mask)),
                        source=sub_source,
                    )
                )
                prop_id += 1

    debug_maps = {
        "fg_mask": fg_clean,
        "shadow_mask": (shadow_mask.astype(np.uint8) * 255),
        "top_prob": top_prob,
    }
    return proposals, debug_maps
