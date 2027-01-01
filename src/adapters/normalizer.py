"""Per-frame robust percentile normalization for multi-band EO imagery."""

from __future__ import annotations

import math

import numpy as np

from src.schemas import validate_numeric_array

_LOW_PERCENTILE = 2.0
_HIGH_PERCENTILE = 98.0


def _normalize_band(band_hw: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    band_f64 = band_hw.astype(np.float64, copy=False)
    b_min = float(np.min(band_f64))
    b_max = float(np.max(band_f64))
    if not math.isfinite(b_max - b_min):
        # Pre-scale by 0.5 so np.percentile subtraction and span never overflow float64.
        work = band_f64 * 0.5
        p_low_w, p_high_w = (
            float(val) for val in np.percentile(work, (_LOW_PERCENTILE, _HIGH_PERCENTILE))
        )
        p_low, p_high = p_low_w * 2.0, p_high_w * 2.0
    else:
        work = band_f64
        p_low_w, p_high_w = (
            float(val) for val in np.percentile(work, (_LOW_PERCENTILE, _HIGH_PERCENTILE))
        )
        p_low, p_high = p_low_w, p_high_w

    span_w = p_high_w - p_low_w
    if span_w <= 0.0 or math.isclose(p_high_w, p_low_w, rel_tol=0.0, abs_tol=1e-12):
        return np.zeros(band_hw.shape, dtype=np.float32), (p_low, p_high)

    clipped = np.clip(work, p_low_w, p_high_w)
    scaled = (clipped - p_low_w) / span_w
    return np.clip(scaled.astype(np.float32), 0.0, 1.0), (p_low, p_high)


def normalize_frame_chw_with_bounds(
    image_chw: np.ndarray,
) -> tuple[np.ndarray, tuple[tuple[float, float], ...]]:
    """Normalize each (C, H, W) channel to [0.0, 1.0] and return (p2, p98) bounds."""
    validate_numeric_array(image_chw, "image_chw", expected_ndim=3, require_finite=True)
    channels, height, width = image_chw.shape
    out = np.empty((channels, height, width), dtype=np.float32)
    bounds: list[tuple[float, float]] = []
    for idx in range(channels):
        out[idx], band_bounds = _normalize_band(image_chw[idx])
        bounds.append(band_bounds)
    return out, tuple(bounds)


def normalize_frame_chw(image_chw: np.ndarray) -> np.ndarray:
    """Normalize each (C, H, W) channel independently to float32 in [0.0, 1.0]."""
    return normalize_frame_chw_with_bounds(image_chw)[0]
