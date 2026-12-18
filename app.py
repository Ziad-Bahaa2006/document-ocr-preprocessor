"""FastAPI backend for the Document OCR Preprocessor web interface."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.ocr_engine import run_ocr
from src.pipeline import run_adaptive_pipeline, run_custom_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
STATIC_DIR = PROJECT_ROOT / "static"

CATEGORIES = [
    ("shadows", "Shadows"),
    ("low_contrast", "Low Contrast"),
    ("noisy", "Noisy"),
    ("skew_curvature", "Skew & Curvature"),
]
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

app = FastAPI(title="Document OCR Preprocessor", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _encode_png_base64(img: np.ndarray, max_dim: int | None = None) -> str:
    """Encode an OpenCV image (BGR or grayscale) to a base64 PNG data string."""
    out = img
    if max_dim is not None:
        h, w = out.shape[:2]
        m = max(h, w)
        if m > max_dim:
            scale = max_dim / float(m)
            out = cv2.resize(
                out,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
    ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _load_sample_image(sample_path: str) -> tuple[np.ndarray, str]:
    """Safely load a sample image restricted strictly to data/raw/."""
    candidate = (PROJECT_ROOT / sample_path).resolve()
    raw_root = RAW_DIR.resolve()
    try:
        candidate.relative_to(raw_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid sample path outside data/raw.") from exc

    if not candidate.is_file() or candidate.suffix.lower() not in ALLOWED_EXTS:
        raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_path}")

    img = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail=f"Could not decode sample image: {sample_path}")
    return img, candidate.name


def _decode_upload_image(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, str]:
    """Decode uploaded image bytes into a BGR NumPy array."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail=f"Unsupported or corrupted image file: {filename}")
    return img, filename or "uploaded_document.png"


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page engineering inspection UI."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(str(index_file))


@app.get("/health")
def health_check() -> JSONResponse:
    """Lightweight liveness probe for container platforms."""
    return JSONResponse({"status": "ok"})


@app.get("/api/samples")
def list_samples() -> JSONResponse:
    """List available raw dataset images grouped by degradation category."""
    groups = []
    total = 0
    raw_exists = RAW_DIR.is_dir()
    for cat_id, cat_label in CATEGORIES:
        cat_dir = RAW_DIR / cat_id
        items = []
        if raw_exists and cat_dir.is_dir():
            for p in sorted(cat_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
                    items.append(
                        {
                            "filename": p.name,
                            "rel_path": f"data/raw/{cat_id}/{p.name}",
                        }
                    )
        total += len(items)
        groups.append({"id": cat_id, "label": cat_label, "items": items})
    return JSONResponse({"total": total, "categories": groups})


@app.post("/api/process")
async def process_document(
    file: UploadFile | None = File(None),
    sample_path: str | None = Form(None),
    mode: str = Form("auto"),
    manual_config: str | None = Form(None),
    run_ocr_flag: bool = Form(False, alias="run_ocr"),
) -> JSONResponse:
    """Run auto or manual classical preprocessing and optional Tesseract OCR comparison."""
    if file is not None and file.filename:
        raw_bytes = await file.read()
        img_bgr, source_name = _decode_upload_image(raw_bytes, file.filename)
    elif sample_path:
        img_bgr, source_name = _load_sample_image(sample_path)
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or a dataset sample_path.")

    mode_clean = mode.strip().lower()
    if mode_clean == "manual":
        cfg: dict[str, Any] = {}
        if manual_config:
            try:
                cfg = json.loads(manual_config)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON in manual_config.") from exc
        result = run_custom_pipeline(img_bgr, cfg)
    elif mode_clean == "auto":
        result = run_adaptive_pipeline(img_bgr)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}. Expected 'auto' or 'manual'.")

    proc_img = result["image"]
    orig_h, orig_w = img_bgr.shape[:2]
    proc_h, proc_w = proc_img.shape[:2]
    geometry_changed = (orig_h != proc_h) or (orig_w != proc_w)

    # Encode original preview (capped at 1600px for snappy UI) and full-res processed PNG for crisp download
    original_b64 = _encode_png_base64(img_bgr, max_dim=1600)
    processed_b64 = _encode_png_base64(proc_img, max_dim=None)

    ocr_payload: dict[str, Any] | None = None
    if run_ocr_flag:
        raw_ocr = run_ocr(img_bgr)
        proc_ocr = raw_ocr if result["passthrough"] else run_ocr(proc_img)
        ocr_payload = {
            "raw": raw_ocr,
            "processed": proc_ocr,
            "deltas": {
                "word_count": int(proc_ocr["word_count"] - raw_ocr["word_count"]),
                "mean_conf": round(proc_ocr["mean_conf"] - raw_ocr["mean_conf"], 2),
                "effective_yield": round(proc_ocr["effective_yield"] - raw_ocr["effective_yield"], 2),
            },
        }

    return JSONResponse(
        {
            "filename": source_name,
            "mode": mode_clean,
            "passthrough": result["passthrough"],
            "stages": result["stages"],
            "deskew_angle": result["deskew_angle"],
            "processing_ms": result["processing_ms"],
            "dimensions": {
                "original": [int(orig_w), int(orig_h)],
                "processed": [int(proc_w), int(proc_h)],
                "geometry_changed": geometry_changed,
            },
            "diagnostics": result["diagnostics"],
            "skipped_reasons": result["skipped_reasons"],
            "initial_metrics": result["initial_metrics"],
            "final_metrics": result["final_metrics"],
            "original_b64": original_b64,
            "processed_b64": processed_b64,
            "ocr": ocr_payload,
        }
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app:app", host=host, port=port)
