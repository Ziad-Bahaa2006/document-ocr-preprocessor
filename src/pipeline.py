"""Adaptive and custom document preprocessing pipelines with structured diagnostics."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from src.preprocessing import (
    adaptive_gamma_enhance,
    apply_manual_gamma,
    apply_rotation,
    bounded_gain_illumination_norm,
    filter_alpha_trimmed,
    filter_median3,
    filter_n4_dark_speckle,
    filter_weighted_avg,
    minmax_percentile_stretch,
    piecewise_linear_stretch,
    to_grayscale,
    unsharp_mask,
    verified_fft_deskew,
)

# Verified diagnostic triggers and guardrail thresholds
PIPELINE_THRESHOLDS: dict[str, float] = {
    "deskew_max_angle": 45.0,
    "deskew_min_prom": 2.5,
    "deskew_min_gain": 1.35,
    "deskew_min_angle": 6.5,
    "illum_bg_spread_min": 105.0,
    "illum_bg_std_min": 32.0,
    "illum_p50_max": 235.0,
    "illum_max_gain": 2.0,
    "illum_blend": 0.85,
    "dim_p98_max": 190.0,
    "dim_p50_max": 135.0,
    "faded_mean_min": 210.0,
    "faded_p05_min": 90.0,
    "faded_gamma": 1.65,
    "speckle_p50_min": 245.0,
    "speckle_hf_sigma_max": 0.10,
    "speckle_rate_min": 0.10,
    "speckle_thresh": 55.0,
    "grain_p50_max": 235.0,
    "grain_hf_sigma_min": 0.45,
    "grain_bg_spread_max": 50.0,
    "grain_high_hf_override": 1.50,
    "grain_speckle_rate_max": 0.005,
    "grain_alpha_d": 2,
}


def analyze_image(img: np.ndarray) -> dict[str, float | int]:
    """Compute classical spatial-domain photometric, illumination, and noise diagnostics."""
    gray = to_grayscale(img)
    h, w = gray.shape
    g = gray.astype(np.float32)

    p02, p05, p2, p50, p95, p98 = np.percentile(g, [0.2, 0.5, 2.0, 50.0, 95.0, 98.0])
    mean_b = float(g.mean())
    std_b = float(g.std())
    contrast_spread = float(p98 - p2)

    # Scale-normalized low-frequency background illumination field
    scale = min(1.0, 512.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            g,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = g
    bg = cv2.GaussianBlur(small, (0, 0), sigmaX=25.0, borderType=cv2.BORDER_REFLECT)
    bg_p5, bg_p95 = np.percentile(bg, [5.0, 95.0])
    bg_spread = float(bg_p95 - bg_p5)
    bg_std = float(bg.std())

    # High-frequency noise estimate via 3x3 Immerkaer Laplacian MAD
    lap_k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    lap = cv2.filter2D(g, cv2.CV_32F, lap_k, borderType=cv2.BORDER_REFLECT)
    hf_sigma = float(np.median(np.abs(lap)) * 1.4826 / 6.0)

    # Dark isolated N4 impulse speckle rate (pepper noise on white paper)
    c = g[1:-1, 1:-1]
    n4_min = np.minimum(
        np.minimum(g[:-2, 1:-1], g[2:, 1:-1]),
        np.minimum(g[1:-1, :-2], g[1:-1, 2:]),
    )
    dark_speckle_pct = float(((n4_min - c) > PIPELINE_THRESHOLDS["speckle_thresh"]).mean() * 100.0)

    return {
        "width": int(w),
        "height": int(h),
        "mean_b": round(mean_b, 2),
        "std_b": round(std_b, 2),
        "p02": round(float(p02), 2),
        "p05": round(float(p05), 2),
        "p2": round(float(p2), 2),
        "p50": round(float(p50), 2),
        "p95": round(float(p95), 2),
        "p98": round(float(p98), 2),
        "contrast_spread": round(contrast_spread, 2),
        "bg_spread": round(bg_spread, 2),
        "bg_std": round(bg_std, 2),
        "hf_sigma": round(hf_sigma, 3),
        "dark_speckle_pct": round(dark_speckle_pct, 4),
    }


def _build_diagnostics_rows(
    metrics: dict[str, float | int],
    skew_info: dict[str, Any] | None,
    stage_flags: dict[str, bool],
) -> list[dict[str, str]]:
    """Format diagnostic metrics, trigger thresholds, and statuses for reporting and UI."""
    t = PIPELINE_THRESHOLDS
    rows: list[dict[str, str]] = [
        {
            "metric": "Resolution",
            "value": f"{metrics['width']} x {metrics['height']} px",
            "threshold": "Reference",
            "status": "Info",
        },
    ]

    if skew_info is not None:
        rows.append(
            {
                "metric": "Orientation (FFT Peak / Proj Gain)",
                "value": f"{skew_info['best_angle']:+.1f} deg | {skew_info['fft_prom']:.1f}s | {skew_info['proj_gain']:.2f}x",
                "threshold": f"|ang|>={t['deskew_min_angle']:.0f} deg, prom>={t['deskew_min_prom']:.1f}, gain>={t['deskew_min_gain']:.2f}x",
                "status": "Triggered" if stage_flags.get("deskew") else "Pass",
            }
        )

    rows.extend(
        [
            {
                "metric": "Background Illumination Spread (P95-P5)",
                "value": f"{metrics['bg_spread']:.1f} (std {metrics['bg_std']:.1f})",
                "threshold": f">={t['illum_bg_spread_min']:.0f} & std>={t['illum_bg_std_min']:.0f} & P50<{t['illum_p50_max']:.0f}",
                "status": "Triggered" if stage_flags.get("illumination") else "Pass",
            },
            {
                "metric": "Dim Exposure (P50 / P98)",
                "value": f"P50={metrics['p50']:.1f}, P98={metrics['p98']:.1f}",
                "threshold": f"P50<{t['dim_p50_max']:.0f} & P98<{t['dim_p98_max']:.0f}",
                "status": "Triggered" if stage_flags.get("dim_gamma") else "Pass",
            },
            {
                "metric": "Faded Ink Floor (Mean / P0.5)",
                "value": f"Mean={metrics['mean_b']:.1f}, P0.5={metrics['p05']:.1f}",
                "threshold": f"Mean>{t['faded_mean_min']:.0f} & P0.5>{t['faded_p05_min']:.0f}",
                "status": "Triggered" if stage_flags.get("faded_gamma") else "Pass",
            },
            {
                "metric": "Isolated Dark N4 Speckle Rate",
                "value": f"{metrics['dark_speckle_pct']:.3f}% (HF {metrics['hf_sigma']:.2f})",
                "threshold": f">={t['speckle_rate_min']:.2f}% & P50>={t['speckle_p50_min']:.0f} & HF<{t['speckle_hf_sigma_max']:.2f}",
                "status": "Triggered" if stage_flags.get("n4_speckle") else "Pass",
            },
            {
                "metric": "Continuous Paper Grain (HF Laplacian)",
                "value": f"HF={metrics['hf_sigma']:.3f} (BG {metrics['bg_spread']:.1f})",
                "threshold": f"HF>={t['grain_hf_sigma_min']:.2f} & P50<{t['grain_p50_max']:.0f} & (BG<{t['grain_bg_spread_max']:.0f} | HF>={t['grain_high_hf_override']:.1f}) & spk<{t['grain_speckle_rate_max']:.3f}%",
                "status": "Triggered" if stage_flags.get("alpha_trim") else "Pass",
            },
            {
                "metric": "Contrast Spread (P98 - P2)",
                "value": f"{metrics['contrast_spread']:.1f}",
                "threshold": "Reference",
                "status": "Info",
            },
        ]
    )
    return rows


def run_adaptive_pipeline(img: np.ndarray) -> dict[str, Any]:
    """Run the verified 4-stage conditional classical CV pipeline with pass-through fallback."""
    t0 = time.perf_counter()
    t = PIPELINE_THRESHOLDS
    gray = to_grayscale(img)
    initial_metrics = analyze_image(gray)

    stages: list[str] = []
    skipped_reasons: dict[str, str] = {}
    stage_flags: dict[str, bool] = {
        "deskew": False,
        "illumination": False,
        "dim_gamma": False,
        "faded_gamma": False,
        "n4_speckle": False,
        "alpha_trim": False,
        "passthrough": False,
    }

    # Stage 1: Dual-Verified Deskewing
    proc, skew_info = verified_fft_deskew(
        gray,
        max_angle=t["deskew_max_angle"],
        min_prom=t["deskew_min_prom"],
        min_gain=t["deskew_min_gain"],
        min_angle=t["deskew_min_angle"],
    )
    if skew_info["applied"]:
        stages.append(f"Deskew {skew_info['best_angle']:+.1f} deg")
        stage_flags["deskew"] = True
        diag = analyze_image(proc)
    else:
        skipped_reasons["Deskew"] = (
            f"Guardrail held (angle={skew_info['best_angle']:+.1f} deg, "
            f"prom={skew_info['fft_prom']:.1f}, gain={skew_info['proj_gain']:.2f}x)"
        )
        diag = initial_metrics

    # Stage 2: Controlled Bounded-Gain Illumination Normalization
    if (
        diag["bg_spread"] >= t["illum_bg_spread_min"]
        and diag["bg_std"] >= t["illum_bg_std_min"]
        and diag["p50"] < t["illum_p50_max"]
    ):
        proc = bounded_gain_illumination_norm(
            proc,
            max_gain=t["illum_max_gain"],
            blend=t["illum_blend"],
            unsharp_k=0.0,
        )
        stages.append("Illumination Norm")
        stage_flags["illumination"] = True
        diag = analyze_image(proc)
    else:
        skipped_reasons["Illumination Norm"] = (
            f"Even lighting or white scan (BG={diag['bg_spread']:.1f}, "
            f"std={diag['bg_std']:.1f}, P50={diag['p50']:.1f})"
        )

    # Stage 3: Triggered Adaptive Gamma Contrast Enhancement
    if diag["p98"] < t["dim_p98_max"] and diag["p50"] < t["dim_p50_max"]:
        proc = adaptive_gamma_enhance(proc, faded_gamma=t["faded_gamma"], unsharp_k=0.0)
        stages.append("Adaptive Gamma (Dim)")
        stage_flags["dim_gamma"] = True
        diag = analyze_image(proc)
    elif diag["mean_b"] > t["faded_mean_min"] and diag["p05"] > t["faded_p05_min"]:
        proc = adaptive_gamma_enhance(proc, faded_gamma=t["faded_gamma"], unsharp_k=0.0)
        stages.append("Adaptive Gamma (Faded)")
        stage_flags["faded_gamma"] = True
        diag = analyze_image(proc)
    else:
        skipped_reasons["Contrast"] = (
            f"Healthy dynamic range (Mean={diag['mean_b']:.1f}, "
            f"P0.5={diag['p05']:.1f}, P50={diag['p50']:.1f}, P98={diag['p98']:.1f})"
        )

    # Stage 4: Dual-Branch Order-Statistic Restoration
    if (
        diag["p50"] >= t["speckle_p50_min"]
        and diag["hf_sigma"] < t["speckle_hf_sigma_max"]
        and diag["dark_speckle_pct"] >= t["speckle_rate_min"]
    ):
        proc = filter_n4_dark_speckle(proc, thresh=t["speckle_thresh"])
        stages.append("N4 Dark Speckle")
        stage_flags["n4_speckle"] = True
    elif (
        diag["p50"] < t["grain_p50_max"]
        and diag["hf_sigma"] >= t["grain_hf_sigma_min"]
        and (diag["bg_spread"] < t["grain_bg_spread_max"] or diag["hf_sigma"] >= t["grain_high_hf_override"])
        and diag["dark_speckle_pct"] < t["grain_speckle_rate_max"]
    ):
        proc = filter_alpha_trimmed(proc, d=int(t["grain_alpha_d"]))
        stages.append("Alpha-Trimmed (d=2)")
        stage_flags["alpha_trim"] = True
    else:
        skipped_reasons["Denoise"] = (
            f"Below noise triggers (speckle={diag['dark_speckle_pct']:.3f}%, "
            f"HF={diag['hf_sigma']:.3f}, BG={diag['bg_spread']:.1f})"
        )

    # Untouched Pass-Through Fallback: guarantees exact zero degradation on healthy inputs
    if not stages:
        final_img = img.copy()
        stages = ["Pass-Through (Clean)"]
        stage_flags["passthrough"] = True
        final_metrics = initial_metrics
    else:
        final_img = proc
        final_metrics = analyze_image(final_img)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "image": final_img,
        "passthrough": stage_flags["passthrough"],
        "stages": stages,
        "stage_flags": stage_flags,
        "deskew_angle": skew_info["best_angle"] if stage_flags["deskew"] else 0.0,
        "skew_info": skew_info,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "diagnostics": _build_diagnostics_rows(initial_metrics, skew_info, stage_flags),
        "skipped_reasons": skipped_reasons,
        "processing_ms": elapsed_ms,
    }


def run_custom_pipeline(img: np.ndarray, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run user-selected manual classical CV stages with explicit parameter controls."""
    t0 = time.perf_counter()
    cfg = config or {}
    gray = to_grayscale(img)
    initial_metrics = analyze_image(gray)
    proc = gray.copy()

    stages: list[str] = []
    skipped_reasons: dict[str, str] = {}
    stage_flags: dict[str, bool] = {
        "deskew": False,
        "illumination": False,
        "dim_gamma": False,
        "faded_gamma": False,
        "n4_speckle": False,
        "alpha_trim": False,
        "passthrough": False,
    }
    skew_info: dict[str, Any] | None = None
    applied_angle = 0.0

    # 1. Orientation
    if cfg.get("deskew_enabled", False):
        if cfg.get("deskew_auto", True):
            proc, skew_info = verified_fft_deskew(proc)
            if skew_info["applied"]:
                applied_angle = skew_info["best_angle"]
                stages.append(f"Deskew Auto {applied_angle:+.1f} deg")
                stage_flags["deskew"] = True
            else:
                skipped_reasons["Deskew"] = "Auto deskew guardrail held (0.0 deg)"
        else:
            angle = float(cfg.get("deskew_angle", 0.0))
            if abs(angle) >= 0.25:
                proc = apply_rotation(proc, angle, cval=255)
                applied_angle = round(angle, 2)
                stages.append(f"Rotate {applied_angle:+.1f} deg")
                stage_flags["deskew"] = True
            else:
                skipped_reasons["Deskew"] = "Manual angle is 0.0 deg"

    # 2. Illumination normalization
    if cfg.get("illumination_enabled", False):
        max_gain = float(np.clip(cfg.get("illumination_max_gain", 2.0), 1.1, 3.5))
        blend = float(np.clip(cfg.get("illumination_blend", 0.85), 0.1, 1.0))
        proc = bounded_gain_illumination_norm(proc, max_gain=max_gain, blend=blend, unsharp_k=0.0)
        stages.append(f"Illumination Norm (g={max_gain:.1f})")
        stage_flags["illumination"] = True

    # 3. Contrast / Photometric transform
    contrast_method = str(cfg.get("contrast_method", "none")).lower()
    if contrast_method == "adaptive_gamma":
        proc = adaptive_gamma_enhance(proc, unsharp_k=0.0)
        stages.append("Adaptive Gamma")
        stage_flags["dim_gamma"] = True
    elif contrast_method == "manual_gamma":
        gamma_val = float(np.clip(cfg.get("gamma_value", 1.0), 0.3, 3.0))
        proc = apply_manual_gamma(proc, gamma=gamma_val)
        stages.append(f"Gamma ({gamma_val:.2f})")
        stage_flags["dim_gamma"] = True
    elif contrast_method == "piecewise":
        proc = piecewise_linear_stretch(proc)
        stages.append("Piecewise Stretch")
        stage_flags["dim_gamma"] = True
    elif contrast_method == "minmax":
        proc = minmax_percentile_stretch(proc)
        stages.append("Min-Max Stretch")
        stage_flags["dim_gamma"] = True

    # 4. Noise restoration
    denoise_method = str(cfg.get("denoise_method", "none")).lower()
    if denoise_method == "n4_speckle":
        thresh = float(np.clip(cfg.get("speckle_thresh", 55.0), 15.0, 120.0))
        proc = filter_n4_dark_speckle(proc, thresh=thresh)
        stages.append(f"N4 Speckle (T={thresh:.0f})")
        stage_flags["n4_speckle"] = True
    elif denoise_method == "alpha_trim":
        d_val = int(cfg.get("alpha_d", 2))
        proc = filter_alpha_trimmed(proc, d=d_val)
        stages.append(f"Alpha-Trimmed (d={d_val})")
        stage_flags["alpha_trim"] = True
    elif denoise_method == "median3":
        proc = filter_median3(proc)
        stages.append("Median 3x3")
    elif denoise_method == "weighted_avg":
        proc = filter_weighted_avg(proc)
        stages.append("Weighted Avg 3x3")

    # 5. Optional mild unsharp masking
    if cfg.get("unsharp_enabled", False):
        amount = float(np.clip(cfg.get("unsharp_amount", 0.35), 0.1, 1.5))
        proc = unsharp_mask(proc, amount=amount, sigma=1.2)
        stages.append(f"Unsharp (k={amount:.2f})")

    if not stages:
        final_img = img.copy()
        stages = ["Pass-Through (No Manual Stages)"]
        stage_flags["passthrough"] = True
        final_metrics = initial_metrics
    else:
        final_img = proc
        final_metrics = analyze_image(final_img)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "image": final_img,
        "passthrough": stage_flags["passthrough"],
        "stages": stages,
        "stage_flags": stage_flags,
        "deskew_angle": applied_angle,
        "skew_info": skew_info,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "diagnostics": _build_diagnostics_rows(initial_metrics, skew_info, stage_flags),
        "skipped_reasons": skipped_reasons,
        "processing_ms": elapsed_ms,
    }
