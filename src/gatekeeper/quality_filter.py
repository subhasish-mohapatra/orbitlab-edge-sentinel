"""Layer 2 CPU quality gatekeeper for blur and cloud screening."""

from __future__ import annotations

import numpy as np

from src.schemas import FramePacket, GatekeeperResult, PipelineConfig, require_instance

_LUMA_WEIGHTS: dict[str, float] = {"red": 0.299, "green": 0.587, "blue": 0.114}
_VISIBLE_BANDS = frozenset({"blue", "green", "red", "b02", "b03", "b04", "b2", "b3", "b4"})
_LUMA_SCALE = np.float32(255.0)
_BRIGHT_PIXEL_THRESHOLD = 0.80
# Calibrates 3x3 Gaussian LoG variance (~4x attenuation) to pipeline.yaml 25.0 scale.
_LOG_SCALE_CALIBRATION = 4.0


def _median_3x3(arr: np.ndarray) -> np.ndarray:
    padded = np.pad(arr, 1, mode="edge")
    height, width = arr.shape
    windows = np.stack(
        [padded[dy : dy + height, dx : dx + width] for dy in range(3) for dx in range(3)],
        axis=0,
    )
    return np.median(windows, axis=0)


def _gaussian_3x3(arr: np.ndarray) -> np.ndarray:
    padded = np.pad(arr, 1, mode="edge")
    height, width = arr.shape
    return (
        padded[0:height, 0:width]
        + np.float32(2.0) * padded[0:height, 1 : width + 1]
        + padded[0:height, 2 : width + 2]
        + np.float32(2.0) * padded[1 : height + 1, 0:width]
        + np.float32(4.0) * padded[1 : height + 1, 1 : width + 1]
        + np.float32(2.0) * padded[1 : height + 1, 2 : width + 2]
        + padded[2 : height + 2, 0:width]
        + np.float32(2.0) * padded[2 : height + 2, 1 : width + 1]
        + padded[2 : height + 2, 2 : width + 2]
    ) / np.float32(16.0)


def _compute_sharpness_laplacian(
    image_chw: np.ndarray, band_names: tuple[str, ...]
) -> float:
    if image_chw.shape[1] < 3 or image_chw.shape[2] < 3:
        return 0.0

    band_map = {name.lower(): idx for idx, name in enumerate(band_names)}
    if all(band in band_map for band in _LUMA_WEIGHTS):
        luma = (
            _LUMA_WEIGHTS["red"] * image_chw[band_map["red"]].astype(np.float32)
            + _LUMA_WEIGHTS["green"] * image_chw[band_map["green"]].astype(np.float32)
            + _LUMA_WEIGHTS["blue"] * image_chw[band_map["blue"]].astype(np.float32)
        )
    else:
        luma = np.mean(image_chw, axis=0, dtype=np.float32)

    smoothed = _gaussian_3x3(_median_3x3(luma))
    scaled = smoothed * _LUMA_SCALE
    laplacian = (
        scaled[:-2, 1:-1]
        + scaled[2:, 1:-1]
        + scaled[1:-1, :-2]
        + scaled[1:-1, 2:]
        - np.float32(4.0) * scaled[1:-1, 1:-1]
    )
    return _LOG_SCALE_CALIBRATION * float(np.var(laplacian, dtype=np.float64))


def _compute_bright_pixel_fraction(
    image_chw: np.ndarray, band_names: tuple[str, ...]
) -> float:
    visible_indices = [
        idx for idx, name in enumerate(band_names) if name.lower() in _VISIBLE_BANDS
    ]
    subset = image_chw[visible_indices] if visible_indices else image_chw
    fraction = float(np.mean(np.all(subset >= _BRIGHT_PIXEL_THRESHOLD, axis=0), dtype=np.float64))
    return min(1.0, max(0.0, fraction))


class FrameGatekeeper:
    """CPU-only frame bouncer that rejects cloudy, blurry, or flat frames."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = require_instance(config, PipelineConfig, "config")

    def evaluate(self, frame: FramePacket) -> GatekeeperResult:
        """Evaluate sharpness and cloud cover against configured thresholds."""
        require_instance(frame, FramePacket, "frame")
        if not np.all(np.isfinite(frame.image_chw)):
            raise ValueError(f"Frame '{frame.frame_id}' contains NaN or Inf pixels")

        sharpness = _compute_sharpness_laplacian(frame.image_chw, frame.band_names)
        bright_fraction = _compute_bright_pixel_fraction(frame.image_chw, frame.band_names)
        meta_cloud = (
            min(1.0, max(0.0, frame.cloud_meta_pct / 100.0))
            if frame.cloud_meta_pct is not None
            else None
        )
        cloud_fraction = max(bright_fraction, meta_cloud) if meta_cloud is not None else bright_fraction

        cfg = self._config.gatekeeper
        reject_reason: str | None = None
        if meta_cloud is not None and meta_cloud > cfg.max_cloud_fraction:
            reject_reason = "cloud_metadata_exceeded"
        elif bright_fraction > cfg.max_bright_pixel_fraction:
            reject_reason = "bright_cloud_fraction_exceeded"
        elif sharpness < cfg.min_sharpness_laplacian:
            reject_reason = "motion_blur_or_flat_frame"

        return GatekeeperResult(
            frame_id=frame.frame_id,
            passed=reject_reason is None,
            sharpness_score=sharpness,
            cloud_fraction=cloud_fraction,
            reject_reason=reject_reason,
        )
