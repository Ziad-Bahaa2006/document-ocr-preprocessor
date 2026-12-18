"""Classical computer vision document OCR preprocessing package."""

from src.ocr_engine import DEFAULT_OCR_CONFIG, configure_tesseract, run_ocr
from src.pipeline import (
    PIPELINE_THRESHOLDS,
    analyze_image,
    run_adaptive_pipeline,
    run_custom_pipeline,
)
from src.preprocessing import (
    adaptive_gamma_enhance,
    apply_manual_gamma,
    apply_rotation,
    bounded_gain_illumination_norm,
    compute_fft_orientation,
    extract_text_stroke_map,
    filter_alpha_trimmed,
    filter_median3,
    filter_n4_dark_speckle,
    filter_weighted_avg,
    horizontal_projection_sharpness,
    minmax_percentile_stretch,
    piecewise_linear_stretch,
    to_grayscale,
    unsharp_mask,
    verified_fft_deskew,
)

__all__ = [
    "DEFAULT_OCR_CONFIG",
    "PIPELINE_THRESHOLDS",
    "adaptive_gamma_enhance",
    "analyze_image",
    "apply_manual_gamma",
    "apply_rotation",
    "bounded_gain_illumination_norm",
    "compute_fft_orientation",
    "configure_tesseract",
    "extract_text_stroke_map",
    "filter_alpha_trimmed",
    "filter_median3",
    "filter_n4_dark_speckle",
    "filter_weighted_avg",
    "horizontal_projection_sharpness",
    "minmax_percentile_stretch",
    "piecewise_linear_stretch",
    "run_adaptive_pipeline",
    "run_custom_pipeline",
    "run_ocr",
    "to_grayscale",
    "unsharp_mask",
    "verified_fft_deskew",
]
