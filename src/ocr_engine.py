"""Single-pass Tesseract OCR evaluation engine with layout-preserving text reconstruction."""

from __future__ import annotations

import os
import re
import shutil
import time
from typing import Any

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

DEFAULT_WINDOWS_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
DEFAULT_OCR_CONFIG = "--oem 3 --psm 3"
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def configure_tesseract(tesseract_cmd: str | None = None) -> str:
    """Resolve the Tesseract binary cross-platform (PATH first, Windows fallback only if present)."""
    if tesseract_cmd and os.path.isfile(tesseract_cmd):
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        return tesseract_cmd

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd

    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found

    if os.path.isfile(DEFAULT_WINDOWS_TESSERACT_PATH):
        pytesseract.pytesseract.tesseract_cmd = DEFAULT_WINDOWS_TESSERACT_PATH
        return DEFAULT_WINDOWS_TESSERACT_PATH

    return pytesseract.pytesseract.tesseract_cmd


configure_tesseract()


def _reconstruct_text(data: dict[str, list[Any]]) -> str:
    """Rebuild readable text lines and paragraph breaks from Tesseract image_to_data."""
    n = len(data.get("text", []))
    lines: dict[tuple[int, int, int], list[str]] = {}
    order: list[tuple[int, int, int]] = []

    for i in range(n):
        token = (data["text"][i] or "").strip()
        if not token:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:
            continue
        key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append(token)

    paragraphs: list[str] = []
    current_para_key: tuple[int, int] | None = None
    current_lines: list[str] = []

    for key in order:
        para_key = (key[0], key[1])
        line_str = " ".join(lines[key])
        if current_para_key is not None and para_key != current_para_key:
            paragraphs.append("\n".join(current_lines))
            current_lines = []
        current_para_key = para_key
        current_lines.append(line_str)

    if current_lines:
        paragraphs.append("\n".join(current_lines))

    return "\n\n".join(paragraphs)


def run_ocr(img: np.ndarray, config: str = DEFAULT_OCR_CONFIG) -> dict[str, Any]:
    """Run single-pass Tesseract ``image_to_data`` and return metrics plus extracted text."""
    configure_tesseract()
    t0 = time.perf_counter()

    ocr_input = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    data = pytesseract.image_to_data(ocr_input, config=config, output_type=Output.DICT)
    elapsed = time.perf_counter() - t0

    raw_confs: list[float] = []
    valid_confs: list[float] = []
    char_count = 0

    for text, conf_val in zip(data["text"], data["conf"]):
        txt = (text or "").strip()
        try:
            c = float(conf_val)
        except (TypeError, ValueError):
            c = -1.0
        if c < 0 or not txt:
            continue
        raw_confs.append(c)
        if _ALNUM_RE.search(txt):
            valid_confs.append(c)
            char_count += len(txt)

    word_count = len(valid_confs)
    mean_conf = float(np.mean(valid_confs)) if word_count > 0 else 0.0
    median_conf = float(np.median(valid_confs)) if word_count > 0 else 0.0
    conf_words_60 = int(sum(1 for c in valid_confs if c >= 60.0))
    effective_yield = word_count * (mean_conf / 100.0)

    return {
        "word_count": int(word_count),
        "raw_token_count": int(len(raw_confs)),
        "conf_words_60": conf_words_60,
        "char_count": int(char_count),
        "mean_conf": round(mean_conf, 2),
        "median_conf": round(median_conf, 2),
        "effective_yield": round(effective_yield, 2),
        "ocr_time_sec": round(elapsed, 3),
        "text": _reconstruct_text(data),
    }
