"""Classical computer vision preprocessing primitives for document OCR enhancement.

All routines rely strictly on spatial-domain filtering, order-statistic restoration,
intensity transformations, 2D Fourier orientation analysis, and affine rotation
implemented via OpenCV, NumPy, and SciPy.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import rotate as nd_rotate


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert a BGR color image to 8-bit grayscale luminance (pass-through if 2D)."""
    if img.ndim == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# Orientation Estimation & Verified Deskewing
# ---------------------------------------------------------------------------

def extract_text_stroke_map(gray: np.ndarray, max_dim: int = 600) -> np.ndarray:
    """Isolate dark ink strokes via local Gaussian background subtraction.

    Suppresses low-frequency cast shadows, page folds, and outer desk margins
    so frequency-domain orientation analysis locks onto text-line periodicity.
    """
    h, w = gray.shape
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            gray,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray.copy()

    g = small.astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), sigmaX=12.0, borderType=cv2.BORDER_REFLECT)
    hp = np.clip(bg - g, 0.0, 255.0)
    thr = max(14.0, float(np.percentile(hp, 85.0)))
    tmap = np.clip((hp - thr) / max(1.0, 255.0 - thr), 0.0, 1.0)

    bh = max(4, int(0.06 * tmap.shape[0]))
    bw = max(4, int(0.06 * tmap.shape[1]))
    tmap[:bh, :] = 0.0
    tmap[-bh:, :] = 0.0
    tmap[:, :bw] = 0.0
    tmap[:, -bw:] = 0.0
    return tmap


def compute_fft_orientation(
    tmap: np.ndarray,
    max_angle: float = 45.0,
) -> tuple[list[tuple[float, float]], np.ndarray, np.ndarray]:
    """Compute isotropic spatial-frequency 2D FFT radial orientation peaks.

    Uses true normalized spatial frequencies (cycles/pixel) so non-square
    aspect ratios introduce zero angular bias. Returned angles correspond
    directly to the counter-clockwise de-rotation angle for ``scipy.ndimage.rotate``.
    """
    h, w = tmap.shape
    win = (np.hanning(h)[:, None] * np.hanning(w)[None, :]).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft2(tmap * win))
    mag = np.log1p(np.abs(spec))

    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.hypot(fx, fy)
    ring = (r >= 0.015) & (r <= 0.25)

    corr_ang = -np.degrees(np.arctan2(fx, fy))
    corr_ang = ((corr_ang + 90.0) % 180.0) - 90.0

    step = 0.5
    bins = np.arange(-max_angle, max_angle + step, step)
    vals = mag[ring]
    angs = corr_ang[ring]
    idx = np.floor((angs + max_angle) / step).astype(np.int32)
    valid = (idx >= 0) & (idx < len(bins) - 1)

    sums = np.zeros(len(bins) - 1, dtype=np.float64)
    cnts = np.zeros(len(bins) - 1, dtype=np.float64)
    np.add.at(sums, idx[valid], vals[valid])
    np.add.at(cnts, idx[valid], 1.0)
    profile = sums / np.maximum(cnts, 1.0)
    profile = np.convolve(profile, np.array([0.2, 0.6, 0.2]), mode="same")
    centers = 0.5 * (bins[:-1] + bins[1:])

    med = float(np.median(profile))
    std = float(np.std(profile)) + 1e-9
    peaks: list[tuple[float, float]] = []
    for i in np.argsort(profile)[::-1]:
        ang = float(centers[i])
        if all(abs(ang - p[0]) >= 8.0 for p in peaks):
            peaks.append((ang, float((profile[i] - med) / std)))
        if len(peaks) >= 3:
            break
    return peaks, centers, profile


def horizontal_projection_sharpness(tmap: np.ndarray, angle_deg: float) -> float:
    """Measure horizontal text-line oscillation sharpness at a candidate angle."""
    if abs(angle_deg) < 1e-3:
        rot = tmap
    else:
        rot = nd_rotate(tmap, angle=angle_deg, reshape=True, order=1, mode="constant", cval=0.0)

    rp = rot.sum(axis=1)
    cp = rot.sum(axis=0)
    nz_r = rp > 0.01 * rp.max()
    nz_c = cp > 0.01 * cp.max()
    if nz_r.sum() < 20 or nz_c.sum() < 20:
        return 0.0

    rp = rp[nz_r] / (rp[nz_r].mean() + 1e-6)
    cp = cp[nz_c] / (cp[nz_c].mean() + 1e-6)
    h_sharp = float(np.mean(np.diff(rp) ** 2))
    v_sharp = float(np.mean(np.diff(cp) ** 2))
    return h_sharp * (1.0 + 0.5 * (h_sharp / (h_sharp + v_sharp + 1e-6)))


def apply_rotation(img: np.ndarray, angle_deg: float, cval: int = 255) -> np.ndarray:
    """Rotate an image counter-clockwise using bilinear interpolation and white-corner padding."""
    if abs(angle_deg) < 0.25:
        return img.copy()
    rot = nd_rotate(img, angle=angle_deg, reshape=True, order=1, mode="constant", cval=cval)
    return np.clip(rot, 0, 255).astype(np.uint8)


def verified_fft_deskew(
    gray: np.ndarray,
    max_angle: float = 45.0,
    min_prom: float = 2.5,
    min_gain: float = 1.35,
    min_angle: float = 6.5,
) -> tuple[np.ndarray, dict]:
    """Dual-verified isotropic 2D FFT + horizontal projection deskewing.

    Rotation is applied only when both spectral peak prominence and horizontal
    projection sharpness improvement exceed the verified safety guardrails.
    """
    tmap = extract_text_stroke_map(gray, max_dim=600)
    peaks, _, _ = compute_fft_orientation(tmap, max_angle=max_angle)
    s0 = horizontal_projection_sharpness(tmap, 0.0)

    best_a, best_s, best_prom = 0.0, s0, 0.0
    for ang, prom in peaks:
        if prom < min_prom or abs(ang) < max(1.5, min_angle - 2.0):
            continue
        for delta in (-2.0, -1.0, 0.0, 1.0, 2.0):
            cand = float(ang + delta)
            if abs(cand) > max_angle:
                continue
            sc = horizontal_projection_sharpness(tmap, cand)
            if sc > best_s:
                best_s, best_a, best_prom = sc, cand, prom

    if abs(best_a) >= min_angle:
        for cand in np.arange(best_a - 1.5, best_a + 1.51, 0.5):
            if abs(cand) > max_angle:
                continue
            sc = horizontal_projection_sharpness(tmap, float(cand))
            if sc > best_s:
                best_s, best_a = sc, float(cand)

    gain = best_s / max(s0, 1e-9)
    applied = (abs(best_a) >= min_angle) and (best_prom >= min_prom) and (gain >= min_gain)
    out = apply_rotation(gray, best_a, cval=255) if applied else gray.copy()

    info = {
        "fft_top": round(peaks[0][0], 2) if peaks else 0.0,
        "fft_prom": round(peaks[0][1], 2) if peaks else 0.0,
        "best_angle": round(best_a, 2),
        "proj_gain": round(gain, 2),
        "applied": bool(applied),
    }
    return out, info


# ---------------------------------------------------------------------------
# Controlled Illumination & Shadow Normalization
# ---------------------------------------------------------------------------

def bounded_gain_illumination_norm(
    gray: np.ndarray,
    max_gain: float = 2.0,
    blend: float = 0.85,
    sigma_ratio: float = 0.04,
    unsharp_k: float = 0.0,
) -> np.ndarray:
    """Controlled spatial Gaussian background normalization with gain ceiling.

    Smoothly attenuates normalization gain inside dark outer borders (B < 80)
    so textured wooden desks or patterned tablecloths are not amplified into clutter.
    """
    h, w = gray.shape
    g = gray.astype(np.float32)
    sig = max(25.0, min(75.0, sigma_ratio * min(h, w)))
    bg = cv2.GaussianBlur(g, (0, 0), sigmaX=sig, borderType=cv2.BORDER_REFLECT)
    ref_white = float(np.clip(np.percentile(bg, 90.0), 190.0, 245.0))

    raw_gain = np.clip(ref_white / np.maximum(bg, 20.0), 0.92, max_gain)
    bg_weight = np.clip((bg - 35.0) / 45.0, 0.0, 1.0)
    eff_gain = 1.0 + bg_weight * (raw_gain - 1.0)

    out = blend * np.clip(g * eff_gain, 0.0, 255.0) + (1.0 - blend) * g
    p1, p99 = np.percentile(out, [1.0, 99.0])
    if (p99 - p1) > 40.0 and (p99 < 235.0 or p1 > 35.0):
        out = np.clip((out - p1) * (250.0 / (p99 - p1)), 0.0, 255.0)

    if unsharp_k > 0.0:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
        out = np.clip(out + unsharp_k * (out - blur), 0.0, 255.0)
    return out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Contrast & Photometric Enhancement
# ---------------------------------------------------------------------------

def adaptive_gamma_enhance(
    gray: np.ndarray,
    faded_gamma: float = 1.65,
    target_median: float = 0.72,
    unsharp_k: float = 0.0,
) -> np.ndarray:
    """Regime-specific adaptive gamma correction for dim captures and faded scans."""
    g = gray.astype(np.float32)
    mean_b = float(g.mean())
    p05, p2, p50, p98 = np.percentile(g, [0.5, 2.0, 50.0, 98.0])

    if mean_b > 210.0 and p05 > 90.0:
        lo = max(0.0, p05 - 4.0)
        hi = max(lo + 20.0, p98)
        norm = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
        out = (norm ** faded_gamma) * 255.0
    elif p50 < 165.0:
        lo = p2
        hi = max(lo + 30.0, p98)
        norm = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
        med_norm = float(np.clip(np.median(norm), 0.15, 0.85))
        gamma = float(np.clip(np.log(target_median) / np.log(med_norm), 0.48, 0.88))
        out = (norm ** gamma) * 255.0
    else:
        out = g

    if unsharp_k > 0.0:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        out = np.clip(out + unsharp_k * (out - blur), 0.0, 255.0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_manual_gamma(gray: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply explicit power-law gamma transform after [P1, P99] normalization."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, [1.0, 99.0])
    if hi - lo < 10.0:
        return gray.copy()
    norm = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
    return np.clip((norm ** max(0.2, gamma)) * 255.0, 0.0, 255.0).astype(np.uint8)


def minmax_percentile_stretch(
    gray: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> np.ndarray:
    """Linear contrast stretching using robust intensity percentiles."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, [low_pct, high_pct])
    if hi - lo < 10.0:
        return gray.copy()
    return np.clip((g - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)


def piecewise_linear_stretch(gray: np.ndarray) -> np.ndarray:
    """Piecewise linear contrast stretching tailored to faded scans and dim captures."""
    g = gray.astype(np.float32)
    mean_b = float(g.mean())
    p05, p2, p50, p92, p98 = np.percentile(g, [0.5, 2.0, 50.0, 92.0, 98.0])
    if mean_b > 210.0 and p05 > 90.0:
        lo = max(0.0, p05 - 5.0)
        hi = max(lo + 20.0, p92)
        mid_in = lo + 0.65 * (hi - lo)
        out = np.interp(g, [0.0, lo, mid_in, hi, 255.0], [0.0, 12.0, 145.0, 252.0, 255.0])
    else:
        lo = p2
        hi = max(lo + 25.0, p98)
        mid_in = float(np.clip(p50, lo + 5.0, hi - 5.0))
        mid_out = 185.0 if mean_b < 120.0 else 170.0
        out = np.interp(g, [0.0, lo, mid_in, hi, 255.0], [0.0, 10.0, mid_out, 248.0, 255.0])
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def unsharp_mask(gray: np.ndarray, amount: float = 0.35, sigma: float = 1.2) -> np.ndarray:
    """Classical Gaussian unsharp masking for gentle edge emphasis."""
    g = gray.astype(np.float32)
    blur = cv2.GaussianBlur(g, (0, 0), sigmaX=max(0.4, sigma), borderType=cv2.BORDER_REFLECT)
    return np.clip(g + amount * (g - blur), 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Order-Statistic & Spatial Noise Restoration
# ---------------------------------------------------------------------------

def filter_n4_dark_speckle(gray: np.ndarray, thresh: float = 55.0) -> np.ndarray:
    """Targeted N4-isolated dark speckle median filter.

    Replaces only isolated dark pepper pixels whose four cardinal neighbors are
    all brighter by more than ``thresh`` gray levels, preserving 1-pixel text
    strokes and interior character counters.
    """
    g = gray.astype(np.float32)
    out = g.copy()
    c = g[1:-1, 1:-1]
    up, dn = g[:-2, 1:-1], g[2:, 1:-1]
    lt, rt = g[1:-1, :-2], g[1:-1, 2:]
    n4_min = np.minimum(np.minimum(up, dn), np.minimum(lt, rt))
    mask = (n4_min - c) > thresh
    if np.any(mask):
        stack = np.stack([up[mask], dn[mask], lt[mask], rt[mask]], axis=0)
        stack.sort(axis=0)
        out[1:-1, 1:-1][mask] = 0.5 * (stack[1] + stack[2])
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def filter_alpha_trimmed(gray: np.ndarray, d: int = 2) -> np.ndarray:
    """Vectorized 3x3 Alpha-Trimmed Mean filter (trims d/2 lowest and d/2 highest neighbors)."""
    d_clamped = int(np.clip(d, 0, 6))
    trim = d_clamped // 2
    h, w = gray.shape
    pad = np.pad(gray.astype(np.float32), 1, mode="reflect")
    stack = np.empty((9, h, w), dtype=np.float32)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            stack[idx] = pad[dy : dy + h, dx : dx + w]
            idx += 1
    stack.sort(axis=0)
    return np.clip(stack[trim : 9 - trim].mean(axis=0), 0.0, 255.0).astype(np.uint8)


def filter_median3(gray: np.ndarray) -> np.ndarray:
    """Standard 3x3 spatial median filter."""
    return cv2.medianBlur(gray, 3)


def filter_weighted_avg(gray: np.ndarray) -> np.ndarray:
    """3x3 binomial weighted-average smoothing filter ([1,2,1; 2,4,2; 1,2,1]/16)."""
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    return cv2.filter2D(gray, cv2.CV_8U, kernel, borderType=cv2.BORDER_REFLECT)
