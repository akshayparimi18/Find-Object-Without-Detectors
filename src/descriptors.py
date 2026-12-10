"""Classical zero-shot region descriptors: color, RIU2-LBP texture, geometry, and conditional local features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.preprocess import PreprocessedFrame, compute_object_glare_mask


def _build_riu2_lut() -> np.ndarray:
    """Build 256-entry Rotation-Invariant Uniform LBP lookup table (bins 0..9)."""
    lut = np.empty(256, dtype=np.uint8)
    for val in range(256):
        transitions = 0
        ones = 0
        for bit in range(8):
            b_cur = (val >> bit) & 1
            b_nxt = (val >> ((bit + 1) & 7)) & 1
            ones += b_cur
            if b_cur != b_nxt:
                transitions += 1
        lut[val] = ones if transitions <= 2 else 9
    return lut


_RIU2_LUT = _build_riu2_lut()
_SIFT_CACHE: Dict[Tuple[float, float], cv2.SIFT] = {}
_HOG_CACHE: Dict[Tuple[int, int], cv2.HOGDescriptor] = {}


@dataclass
class RegionDescriptor:
    """Compact classical feature representation of a candidate or enrolled object."""

    ab_hist: np.ndarray              # Flattened smoothed 16x16 a*b* PDF (256,)
    l_norm_hist: np.ndarray          # Smoothed 8-bin L_norm PDF (8,)
    texture_hist: np.ndarray         # Combined 10-bin RIU2-LBP + 5-bin grad PDF (15,)
    shape_vec: np.ndarray            # [circularity, solidity, aspect_ratio, extent, hu1, hu2, hu3]
    area: float
    glare_fraction: float
    mean_ab: Tuple[float, float]
    local_desc: Optional[np.ndarray] = None  # (N, 128) uint8 SIFT descriptors
    local_count: int = 0
    hog_0: Optional[np.ndarray] = None       # L2-normalized PCA-aligned HOG (0 deg)
    hog_180: Optional[np.ndarray] = None     # L2-normalized PCA-aligned HOG (180 deg)


def _get_sift(contrast_thresh: float, edge_thresh: float) -> cv2.SIFT:
    key = (round(float(contrast_thresh), 5), round(float(edge_thresh), 3))
    if key not in _SIFT_CACHE:
        _SIFT_CACHE[key] = cv2.SIFT_create(
            contrastThreshold=key[0], edgeThreshold=key[1]
        )
    return _SIFT_CACHE[key]


def _get_hog(size: int, bins: int) -> cv2.HOGDescriptor:
    key = (int(size), int(bins))
    if key not in _HOG_CACHE:
        cell = max(8, size // 4)
        block = min(size, cell * 2)
        stride = cell
        _HOG_CACHE[key] = cv2.HOGDescriptor(
            (size, size), (block, block), (stride, stride), (cell, cell), int(bins)
        )
    return _HOG_CACHE[key]


def _compute_riu2_lbp_hist(gray_roi: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Compute vectorized 8-neighbor Rotation-Invariant Uniform LBP histogram (10 bins)."""
    h, w = gray_roi.shape
    if h < 3 or w < 3 or not np.any(mask_bool):
        return np.full(10, 0.1, dtype=np.float32)

    padded = cv2.copyMakeBorder(gray_roi, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    center = padded[1 : 1 + h, 1 : 1 + w]

    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit_idx, (dy, dx) in enumerate(offsets):
        nbr = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        code |= ((nbr >= center).astype(np.uint8) << bit_idx)

    riu2 = _RIU2_LUT[code]
    counts = np.bincount(riu2[mask_bool], minlength=10).astype(np.float32)
    total = float(counts.sum())
    if total <= 0:
        return np.full(10, 0.1, dtype=np.float32)
    return (counts + 1e-4) / (total + 1e-3)


def _compute_grad_hist(l_roi_u8: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Compute 5-bin interior gradient magnitude histogram for surface roughness."""
    if not np.any(mask_bool):
        return np.full(5, 0.2, dtype=np.float32)
    gx = cv2.Sobel(l_roi_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_roi_u8, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)[mask_bool]
    edges = np.array([0.0, 10.0, 24.0, 48.0, 90.0, 1e6], dtype=np.float32)
    hist, _ = np.histogram(mag, bins=edges)
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    if total <= 0:
        return np.full(5, 0.2, dtype=np.float32)
    return (hist + 1e-4) / (total + 5e-4)


def _compute_shape_features(shape_mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """Extract scale- and rotation-invariant contour geometry features."""
    contours, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(7, dtype=np.float32), float(np.count_nonzero(shape_mask))

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area <= 1.0:
        area = float(np.count_nonzero(shape_mask))
    perim = float(cv2.arcLength(cnt, True))
    circularity = float(np.clip((4.0 * np.pi * area) / (perim * perim + 1e-6), 0.0, 1.0))

    hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
    solidity = float(np.clip(area / (hull_area + 1e-6), 0.0, 1.0))

    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    rect_area = float(rw * rh)
    if max(rw, rh) <= 1e-3:
        aspect_ratio = 1.0
        extent = 1.0
    else:
        aspect_ratio = float(min(rw, rh) / max(rw, rh))
        extent = float(np.clip(area / (rect_area + 1e-6), 0.0, 1.0))

    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).ravel()[:3]
    hu_log = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    shape_vec = np.array(
        [circularity, solidity, aspect_ratio, extent, hu_log[0], hu_log[1], hu_log[2]],
        dtype=np.float32,
    )
    return shape_vec, float(np.count_nonzero(shape_mask))


def _compute_pca_hog_pair(
    gray_roi: np.ndarray,
    shape_mask: np.ndarray,
    hog_size: int,
    hog_bins: int,
    compute_flipped: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute PCA principal-axis aligned HOG descriptors (0 deg and optional 180 deg)."""
    moments = cv2.moments(shape_mask, binaryImage=True)
    if moments["m00"] < 16.0:
        return None, None

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    mu20 = moments["mu20"] / moments["m00"]
    mu02 = moments["mu02"] / moments["m00"]
    mu11 = moments["mu11"] / moments["m00"]

    angle_rad = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)
    angle_deg = float(np.rad2deg(angle_rad))

    h, w = gray_roi.shape
    diag = int(np.ceil(np.hypot(w, h))) + 8
    tx = diag / 2.0 - cx
    ty = diag / 2.0 - cy

    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rot_mat[0, 2] += tx
    rot_mat[1, 2] += ty

    masked_gray = np.where(shape_mask > 0, gray_roi, int(np.median(gray_roi[shape_mask > 0]))).astype(np.uint8)
    rot_gray = cv2.warpAffine(masked_gray, rot_mat, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rot_mask = cv2.warpAffine(shape_mask, rot_mat, (diag, diag), flags=cv2.INTER_NEAREST)

    ys, xs = np.nonzero(rot_mask)
    if ys.size < 16:
        return None, None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    patch = cv2.resize(rot_gray[y1:y2, x1:x2], (hog_size, hog_size), interpolation=cv2.INTER_AREA)

    hog = _get_hog(hog_size, hog_bins)
    vec0 = hog.compute(patch).ravel().astype(np.float32)
    norm0 = float(np.linalg.norm(vec0))
    if norm0 > 1e-6:
        vec0 /= norm0

    vec180 = None
    if compute_flipped:
        patch_180 = cv2.rotate(patch, cv2.ROTATE_180)
        vec180 = hog.compute(patch_180).ravel().astype(np.float32)
        norm180 = float(np.linalg.norm(vec180))
        if norm180 > 1e-6:
            vec180 /= norm180

    return vec0, vec180


def extract_local_features(
    frame: PreprocessedFrame,
    bbox: Tuple[int, int, int, int],
    mask_crop: np.ndarray,
    config: Dict[str, Any],
    compute_flipped_hog: bool = False,
) -> Tuple[Optional[np.ndarray], int, Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract interior SIFT descriptors and PCA-aligned HOG vectors for a candidate ROI."""
    desc_cfg = config.get("descriptors", {})
    x1, y1, x2, y2 = bbox
    bgr_roi = frame.bgr[y1:y2, x1:x2]
    gray_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)

    # Erode 3 px so SIFT focuses strictly on interior labels/graphics rather than contour edge
    erode_k = np.ones((3, 3), dtype=np.uint8)
    interior = cv2.erode(mask_crop, erode_k, iterations=3)
    if np.count_nonzero(interior) < 25:
        interior = cv2.erode(mask_crop, erode_k, iterations=1)
    if np.count_nonzero(interior) < 16:
        interior = mask_crop

    c_thresh = float(desc_cfg.get("sift_contrast_thresh", 0.04))
    e_thresh = float(desc_cfg.get("sift_edge_thresh", 10.0))
    max_kp = int(desc_cfg.get("local_max_keypoints", 80))
    sift = _get_sift(c_thresh, e_thresh)
    kps, des = sift.detectAndCompute(gray_roi, interior)
    kp_count = len(kps) if kps is not None else 0

    if des is not None and len(kps) > max_kp:
        order = np.argsort([kp.response for kp in kps])[::-1][:max_kp]
        des = des[order]
    if des is not None and des.size > 0:
        des = np.clip(np.rint(des), 0, 255).astype(np.uint8)

    hog_size = int(desc_cfg.get("pca_hog_size", 64))
    hog_bins = int(desc_cfg.get("pca_hog_bins", 9))
    hog_0, hog_180 = _compute_pca_hog_pair(
        gray_roi, mask_crop, hog_size, hog_bins, compute_flipped=compute_flipped_hog
    )
    return des, kp_count, hog_0, hog_180


def extract_region_descriptor(
    frame: PreprocessedFrame,
    bbox: Tuple[int, int, int, int],
    mask_crop: np.ndarray,
    config: Dict[str, Any],
    include_local: bool = False,
    compute_flipped_hog: bool = False,
) -> RegionDescriptor:
    """Extract illumination-robust color, RIU2-LBP texture, shape, and optional local features."""
    desc_cfg = config.get("descriptors", {})
    ab_bins = int(desc_cfg.get("ab_bins", 16))
    ab_sigma = float(desc_cfg.get("ab_smooth_sigma", 0.85))
    l_bins = int(desc_cfg.get("l_norm_bins", 8))
    l_sigma = float(desc_cfg.get("l_norm_smooth_sigma", 0.65))
    erode_px = int(desc_cfg.get("erode_px", 2))

    x1, y1, x2, y2 = bbox
    l_roi = frame.L[y1:y2, x1:x2]
    l_norm_roi = frame.L_norm_u8[y1:y2, x1:x2]
    a_roi = frame.a[y1:y2, x1:x2]
    b_roi = frame.b[y1:y2, x1:x2]
    l_u8_roi = frame.lab[y1:y2, x1:x2, 0]

    # Shape mask: fill small interior gaps so specular spots do not distort geometry
    shape_mask = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    cnts, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        filled_shape = np.zeros_like(shape_mask)
        largest = max(cnts, key=cv2.contourArea)
        cv2.drawContours(filled_shape, [largest], -1, 255, thickness=cv2.FILLED)
        shape_mask = filled_shape

    shape_vec, area = _compute_shape_features(shape_mask)

    # Appearance mask: erode away mixed border pixels + strip specular highlights
    if erode_px > 0:
        eroded = cv2.erode(shape_mask, np.ones((3, 3), dtype=np.uint8), iterations=erode_px)
        if np.count_nonzero(eroded) >= max(24, int(0.25 * np.count_nonzero(shape_mask))):
            app_base = eroded
        else:
            app_base = shape_mask
    else:
        app_base = shape_mask

    glare_mask = compute_object_glare_mask(l_roi, a_roi, b_roi, app_base, config)
    app_bool = (app_base > 0) & (~glare_mask)
    if np.count_nonzero(app_bool) < 16:
        app_bool = app_base > 0

    glare_frac = float(np.count_nonzero(glare_mask)) / max(1.0, float(np.count_nonzero(app_base)))

    app_u8 = (app_bool.astype(np.uint8)) * 255
    lab_roi_u8 = frame.lab[y1:y2, x1:x2]

    # 2D smoothed a*b* histogram directly over masked ROI
    ab_hist_2d = cv2.calcHist(
        [lab_roi_u8],
        [1, 2],
        app_u8,
        [ab_bins, ab_bins],
        [0, 256, 0, 256],
    ).astype(np.float32)
    if ab_sigma > 0.1:
        ab_hist_2d = cv2.GaussianBlur(ab_hist_2d, (3, 3), sigmaX=ab_sigma, sigmaY=ab_sigma)
    ab_hist = ab_hist_2d.ravel() + 1e-6
    ab_hist /= float(ab_hist.sum())

    # 1D smoothed L_norm histogram
    l_hist = cv2.calcHist([l_norm_roi], [0], app_u8, [l_bins], [0, 256]).ravel().astype(np.float32)
    if l_sigma > 0.1:
        l_hist = cv2.GaussianBlur(l_hist.reshape(1, -1), (1, 3), sigmaX=l_sigma).ravel()
    l_hist = l_hist + 1e-6
    l_hist /= float(l_hist.sum())

    # Combined rotation-invariant texture distribution
    gray_roi = cv2.cvtColor(frame.bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    riu2_hist = _compute_riu2_lbp_hist(gray_roi, app_bool)
    grad_hist = _compute_grad_hist(l_u8_roi, app_bool)
    texture_hist = np.concatenate([0.65 * riu2_hist, 0.35 * grad_hist]).astype(np.float32)
    texture_hist /= float(texture_hist.sum())

    mean_a = float(np.mean(a_roi[app_bool]))
    mean_b = float(np.mean(b_roi[app_bool]))

    local_desc = None
    kp_count = 0
    hog_0 = None
    hog_180 = None
    if include_local:
        local_desc, kp_count, hog_0, hog_180 = extract_local_features(
            frame, bbox, shape_mask, config, compute_flipped_hog=compute_flipped_hog
        )

    return RegionDescriptor(
        ab_hist=ab_hist,
        l_norm_hist=l_hist,
        texture_hist=texture_hist,
        shape_vec=shape_vec,
        area=area,
        glare_fraction=glare_frac,
        mean_ab=(mean_a, mean_b),
        local_desc=local_desc,
        local_count=kp_count,
        hog_0=hog_0,
        hog_180=hog_180,
    )
