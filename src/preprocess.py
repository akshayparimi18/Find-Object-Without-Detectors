"""Classical photometric preprocessing, illumination surface fitting, and glare/shadow masks."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessedFrame:
    """Container for working-resolution image representations and illumination maps."""

    bgr: np.ndarray
    orig_shape: Tuple[int, int]
    scale: float
    lab: np.ndarray
    L: np.ndarray
    a: np.ndarray
    b: np.ndarray
    L_illum: np.ndarray
    L_norm: np.ndarray
    L_norm_u8: np.ndarray
    edge_mag: np.ndarray
    bg_mask_small: np.ndarray
    small_shape: Tuple[int, int]


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image in BGR order, supporting HEIC/HEIF on Windows via WIC fallback."""
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    img = cv2.imread(str(img_path))
    if img is not None:
        return img

    if img_path.suffix.lower() in {".heic", ".heif"} and sys.platform == "win32":
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".png")
        os_closed = False
        try:
            import os

            os.close(tmp_fd)
            os_closed = True
            src_esc = str(img_path.resolve()).replace("'", "''")
            dst_esc = tmp_name.replace("'", "''")
            ps_script = (
                "Add-Type -AssemblyName PresentationCore; "
                f"$s = [System.IO.File]::OpenRead('{src_esc}'); "
                "try { "
                "$d = [System.Windows.Media.Imaging.BitmapDecoder]::Create("
                "$s, [System.Windows.Media.Imaging.BitmapCreateOptions]::PreservePixelFormat, "
                "[System.Windows.Media.Imaging.BitmapCacheOption]::OnLoad); "
                "$e = New-Object System.Windows.Media.Imaging.PngBitmapEncoder; "
                "$e.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($d.Frames[0])); "
                f"$o = [System.IO.File]::Create('{dst_esc}'); "
                "try { $e.Save($o) } finally { $o.Close() } "
                "} finally { $s.Close() }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                decoded = cv2.imread(tmp_name)
                if decoded is not None:
                    return decoded
        finally:
            if not os_closed:
                import os

                os.close(tmp_fd)
            Path(tmp_name).unlink(missing_ok=True)

    raise FileNotFoundError(f"Could not read image: {img_path}")


def resize_to_max_side(image: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    """Resize image preserving aspect ratio so max(H, W) <= max_side."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image.copy(), 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _fit_quadratic_surface(
    xs: np.ndarray,
    ys: np.ndarray,
    vals: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Fit a smooth 2D degree-2 polynomial L(x, y) over background samples."""
    if xs.size < 24:
        fill_val = float(np.median(vals)) if vals.size > 0 else 160.0
        return np.full((height, width), fill_val, dtype=np.float32)

    xn = (xs.astype(np.float32) / max(1.0, width - 1.0)) * 2.0 - 1.0
    yn = (ys.astype(np.float32) / max(1.0, height - 1.0)) * 2.0 - 1.0
    design = np.column_stack(
        [np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn]
    )
    coeffs, _, _, _ = np.linalg.lstsq(design, vals.astype(np.float32), rcond=None)

    gx = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    gy = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(gx, gy)
    poly = (
        coeffs[0]
        + coeffs[1] * grid_x
        + coeffs[2] * grid_y
        + coeffs[3] * grid_x * grid_x
        + coeffs[4] * grid_x * grid_y
        + coeffs[5] * grid_y * grid_y
    )
    return poly.astype(np.float32)


def _estimate_background_illumination(
    L_small: np.ndarray,
    a_small: np.ndarray,
    b_small: np.ndarray,
    edge_small: np.ndarray,
    cfg: Dict[str, Any],
    is_tight_crop: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate smooth background illumination surface without foreground halo artifacts.

    Uses border + low-gradient pixels to build a background sample mask, then computes
    normalized Gaussian convolution over background pixels blended with a 2D quadratic
    polynomial fallback inside large foreground objects.
    """
    hs, ws = L_small.shape
    if is_tight_crop:
        # Tight crops lack sufficient background surface; keep uniform reference illumination.
        border = np.concatenate(
            [L_small[0, :], L_small[-1, :], L_small[:, 0], L_small[:, -1]]
        )
        const_val = float(np.median(border)) if border.size > 0 else float(np.median(L_small))
        const_val = float(np.clip(const_val, 40.0, 250.0))
        illum = np.full((hs, ws), const_val, dtype=np.float32)
        bg_mask = np.zeros((hs, ws), dtype=bool)
        return illum, bg_mask

    border_frac = float(cfg.get("bg_border_frac", 0.07))
    bh = max(2, int(round(hs * border_frac)))
    bw = max(2, int(round(ws * border_frac)))

    border_mask = np.zeros((hs, ws), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    edge_pct = float(cfg.get("bg_edge_percentile", 40.0))
    edge_thresh = float(np.percentile(edge_small, edge_pct))
    flat_mask = edge_small <= max(edge_thresh, 0.04)

    seed_mask = border_mask | (flat_mask & border_mask)
    if np.count_nonzero(seed_mask) < 20:
        seed_mask = flat_mask

    # Cluster seed (a*, b*) to allow two-tone tiled or textured surfaces
    seed_ab = np.column_stack([a_small[seed_mask], b_small[seed_mask]]).astype(np.float32)
    if seed_ab.shape[0] > 1200:
        step = max(1, seed_ab.shape[0] // 1200)
        seed_ab = seed_ab[::step]

    k_clusters = min(2, max(1, seed_ab.shape[0] // 16))
    if k_clusters >= 2:
        med_a = float(np.median(seed_ab[:, 0]))
        init_lbl = (seed_ab[:, 0] >= med_a).astype(np.int32).reshape(-1, 1)
        if np.all(init_lbl == init_lbl[0]):
            init_lbl[: len(init_lbl) // 2] = 1 - init_lbl[0]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5)
        _, _, centers = cv2.kmeans(
            seed_ab, k_clusters, init_lbl, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
        )
    else:
        centers = np.median(seed_ab, axis=0, keepdims=True).astype(np.float32)

    # Compute minimum chroma distance to background centers across small image
    ab_dists = []
    for c_idx in range(centers.shape[0]):
        da = a_small - centers[c_idx, 0]
        db = b_small - centers[c_idx, 1]
        ab_dists.append(np.sqrt(da * da + db * db))
    min_ab_dist = np.min(np.stack(ab_dists, axis=0), axis=0)

    seed_chroma_vals = np.sqrt(
        (seed_ab[:, 0] - np.median(seed_ab[:, 0])) ** 2
        + (seed_ab[:, 1] - np.median(seed_ab[:, 1])) ** 2
    )
    mad_chroma = float(np.median(seed_chroma_vals)) if seed_chroma_vals.size > 0 else 5.0
    chroma_tol = max(16.0, 2.8 * mad_chroma)

    edge_upper = float(np.percentile(edge_small, 70.0))
    bg_mask = (min_ab_dist <= chroma_tol) & (edge_small <= max(edge_upper, 0.12))

    # Also protect against dark cast shadows pulling L_illum downward during surface fit
    if np.count_nonzero(bg_mask) >= 32:
        bg_l_vals = L_small[bg_mask]
        l_q60 = float(np.percentile(bg_l_vals, 60.0))
        l_mad = float(np.median(np.abs(bg_l_vals - np.median(bg_l_vals))))
        bg_mask = bg_mask & (L_small >= (l_q60 - max(22.0, 2.6 * l_mad)))

    # Erode background mask by 1-2 small-res pixels so object edges never leak into surface fit
    erode_k = np.ones((3, 3), dtype=np.uint8)
    bg_eroded = cv2.erode(bg_mask.astype(np.uint8), erode_k, iterations=1) > 0
    if np.count_nonzero(bg_eroded) >= int(0.06 * hs * ws):
        bg_mask = bg_eroded
    elif np.count_nonzero(bg_mask) < int(0.05 * hs * ws):
        bg_mask = border_mask | flat_mask

    ys, xs = np.nonzero(bg_mask)
    vals = L_small[ys, xs]
    sigma = float(cfg.get("illum_sigma_px", max(9, int(round(min(hs, ws) * 0.14)))))

    # When two genuinely distinct background surfaces exist (e.g., white tile + colored mat),
    # estimate illumination per surface so bright tiles do not halo/bleed into darker mats.
    if (
        centers.shape[0] >= 2
        and float(np.linalg.norm(centers[0] - centers[1])) >= 15.0
    ):
        d0 = (a_small - centers[0, 0]) ** 2 + (b_small - centers[0, 1]) ** 2
        d1 = (a_small - centers[1, 0]) ** 2 + (b_small - centers[1, 1]) ** 2
        m0 = bg_mask & (d0 <= d1)
        m1 = bg_mask & (d1 < d0)
        if np.count_nonzero(m0) >= 24 and np.count_nonzero(m1) >= 24:
            surfs = []
            ab_meds = []
            for m_sub in (m0, m1):
                sy, sx = np.nonzero(m_sub)
                p_sub = _fit_quadratic_surface(sx, sy, L_small[sy, sx], hs, ws)
                w_sub = m_sub.astype(np.float32)
                num_sub = cv2.GaussianBlur(w_sub * L_small, (0, 0), sigmaX=sigma, sigmaY=sigma)
                den_sub = cv2.GaussianBlur(w_sub, (0, 0), sigmaX=sigma, sigmaY=sigma)
                loc_sub = num_sub / np.maximum(den_sub, 1e-4)
                bld_sub = np.clip(den_sub / 0.20, 0.0, 1.0)
                surfs.append(bld_sub * loc_sub + (1.0 - bld_sub) * p_sub)
                ab_meds.append((float(np.median(a_small[m_sub])), float(np.median(b_small[m_sub]))))
            # Assign background pixels strictly from validated bg_mask so shaded objects never match bright tiles,
            # and smoothly interpolate surface membership inside foreground objects.
            da0 = a_small - ab_meds[0][0]
            db0 = b_small - ab_meds[0][1]
            da1 = a_small - ab_meds[1][0]
            db1 = b_small - ab_meds[1][1]
            d0_sq = da0 * da0 + db0 * db0
            d1_sq = da1 * da1 + db1 * db1
            ind0 = (bg_mask & (d0_sq <= d1_sq)).astype(np.float32)
            ind1 = (bg_mask & (d1_sq < d0_sq)).astype(np.float32)
            near0 = cv2.GaussianBlur(ind0, (0, 0), sigmaX=6.0, sigmaY=6.0)
            near1 = cv2.GaussianBlur(ind1, (0, 0), sigmaX=6.0, sigmaY=6.0)
            use_0 = np.where(bg_mask, d0_sq <= d1_sq, near0 >= near1)
            L_illum_small = np.where(use_0, surfs[0], surfs[1])
            if vals.size > 0:
                l_lo = max(25.0, float(np.percentile(vals, 2.0)) * 0.65)
                l_hi = min(255.0, float(np.percentile(vals, 98.0)) * 1.25)
            else:
                l_lo, l_hi = 30.0, 250.0
            L_illum_small = np.clip(L_illum_small, l_lo, max(l_lo + 5.0, l_hi)).astype(np.float32)
            return L_illum_small, bg_mask

    L_poly = _fit_quadratic_surface(xs, ys, vals, hs, ws)

    weights = bg_mask.astype(np.float32)
    num = cv2.GaussianBlur(weights * L_small, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(weights, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Where den is low (interior of large objects), smoothly fall back to L_poly
    local_surface = num / np.maximum(den, 1e-4)
    blend = np.clip(den / 0.20, 0.0, 1.0)
    L_illum_small = blend * local_surface + (1.0 - blend) * L_poly

    if vals.size > 0:
        l_lo = max(25.0, float(np.percentile(vals, 2.0)) * 0.65)
        l_hi = min(255.0, float(np.percentile(vals, 98.0)) * 1.25)
    else:
        l_lo, l_hi = 30.0, 250.0
    L_illum_small = np.clip(L_illum_small, l_lo, max(l_lo + 5.0, l_hi)).astype(np.float32)

    return L_illum_small, bg_mask


def preprocess_image(
    image_bgr: np.ndarray,
    config: Dict[str, Any],
    is_tight_crop: bool = False,
) -> PreprocessedFrame:
    """Resize image, compute CIE Lab channels, edge energy, and halo-free illumination map."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or unreadable.")

    rt_cfg = config.get("runtime", {})
    pp_cfg = config.get("preprocess", {})

    orig_h, orig_w = image_bgr.shape[:2]
    max_side = int(rt_cfg.get("max_side", 800))
    working_bgr, scale = resize_to_max_side(image_bgr, max_side)

    blur_k = int(pp_cfg.get("blur_ksize", 3))
    if blur_k >= 3 and blur_k % 2 == 1:
        smoothed = cv2.GaussianBlur(working_bgr, (blur_k, blur_k), 0)
    else:
        smoothed = working_bgr

    lab = cv2.cvtColor(smoothed, cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0].astype(np.float32)
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)

    # Vectorized multi-channel Sobel edge magnitude (catches equiluminant color seams)
    gx_lab = cv2.Sobel(lab, cv2.CV_16S, 1, 0, ksize=3)
    gy_lab = cv2.Sobel(lab, cv2.CV_16S, 0, 1, ksize=3)
    np.abs(gx_lab, out=gx_lab)
    np.abs(gy_lab, out=gy_lab)
    gx_lab += gy_lab
    ch_ab = np.maximum(gx_lab[:, :, 1], gx_lab[:, :, 2]).astype(np.float32)
    ch_ab *= 1.45
    raw_edge = np.maximum(gx_lab[:, :, 0].astype(np.float32), ch_ab)
    edge_scale = max(55.0, float(np.percentile(raw_edge[::4, ::4], 99.0)))
    raw_edge /= edge_scale
    np.clip(raw_edge, 0.0, 1.0, out=raw_edge)
    edge_mag = raw_edge

    h, w = working_bgr.shape[:2]
    ds = max(2, int(pp_cfg.get("illum_downsample", 4)))
    hs = max(16, h // ds)
    ws = max(16, w // ds)

    L_small = cv2.resize(L, (ws, hs), interpolation=cv2.INTER_AREA)
    a_small = cv2.resize(a, (ws, hs), interpolation=cv2.INTER_AREA)
    b_small = cv2.resize(b, (ws, hs), interpolation=cv2.INTER_AREA)
    edge_small = cv2.resize(edge_mag, (ws, hs), interpolation=cv2.INTER_AREA)

    L_illum_small, bg_mask_small = _estimate_background_illumination(
        L_small, a_small, b_small, edge_small, pp_cfg, is_tight_crop=is_tight_crop
    )
    L_illum = cv2.resize(L_illum_small, (w, h), interpolation=cv2.INTER_LINEAR)
    L_illum = np.maximum(L_illum, 20.0).astype(np.float32)

    # Relative reflectance anchored so background level sits near ~170
    L_norm = np.clip(170.0 * (L / L_illum), 0.0, 255.0).astype(np.float32)
    L_norm_u8 = np.rint(L_norm).astype(np.uint8)

    return PreprocessedFrame(
        bgr=working_bgr,
        orig_shape=(orig_h, orig_w),
        scale=scale,
        lab=lab,
        L=L,
        a=a,
        b=b,
        L_illum=L_illum,
        L_norm=L_norm,
        L_norm_u8=L_norm_u8,
        edge_mag=edge_mag,
        bg_mask_small=bg_mask_small,
        small_shape=(hs, ws),
    )


def compute_object_glare_mask(
    L_roi: np.ndarray,
    a_roi: np.ndarray,
    b_roi: np.ndarray,
    mask_roi: np.ndarray,
    cfg: Dict[str, Any],
) -> np.ndarray:
    """Identify specular highlight pixels inside an object mask without erasing white surfaces.

    Glare requires BOTH a local L* contrast spike above the object's median brightness AND
    low chromaticity, preventing uniform white cartons/labels from being dropped.
    """
    pp_cfg = cfg.get("preprocess", {})
    desc_cfg = cfg.get("descriptors", {})

    obj_bool = mask_roi > 0
    total_px = int(np.count_nonzero(obj_bool))
    if total_px < 16:
        return np.zeros_like(mask_roi, dtype=bool)

    l_vals = L_roi[obj_bool]
    l_med = float(np.median(l_vals))
    l_delta = float(pp_cfg.get("glare_l_delta", 35.0))
    min_l = float(pp_cfg.get("glare_min_l", 215.0))
    max_chroma = float(pp_cfg.get("glare_max_chroma", 24.0))

    l_thresh = max(min_l, l_med + l_delta)
    chroma = np.sqrt((a_roi - 128.0) ** 2 + (b_roi - 128.0) ** 2)
    glare = obj_bool & (L_roi >= l_thresh) & (chroma <= max_chroma)

    max_frac = float(desc_cfg.get("glare_max_exclude_frac", 0.65))
    if np.count_nonzero(glare) > max_frac * total_px:
        # Object itself is likely bright white; keep appearance pixels intact
        return np.zeros_like(mask_roi, dtype=bool)
    return glare
