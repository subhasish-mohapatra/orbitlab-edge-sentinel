"""Layer 5 GeoJSON flood alert packer and downlink telemetry summary writer."""

from __future__ import annotations

from collections import deque
import hashlib
import logging
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from src.output.checkpointer import atomic_write_json, canonical_json
from src.output.spectral_enrichment import compute_spectral_enrichment
from src.schemas import (
    EnrichmentConfig,
    FramePacket,
    InferenceResult,
    PipelineConfig,
    WatchdogVerdict,
    require_float,
    require_instance,
    require_str,
    validate_numeric_array,
)

logger = logging.getLogger(__name__)

_MAX_GRID_DIM = 64
_DEFAULT_MAX_REGIONS = 16


def _safe_stem(frame_id: str) -> str:
    require_str(frame_id, "frame_id")
    digest = hashlib.sha256(frame_id.encode("utf-8")).hexdigest()[:8]
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", frame_id).strip("_")[:48] or "frame"
    return f"{prefix}_{digest}"


def _downsample_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    height, width = mask.shape
    max_dim = max(height, width)
    if max_dim <= _MAX_GRID_DIM:
        return mask, mask.astype(np.int32), 1

    step = math.ceil(max_dim / _MAX_GRID_DIM)
    gh, gw = math.ceil(height / step), math.ceil(width / step)
    padded = np.pad(
        mask, ((0, gh * step - height), (0, gw * step - width)), mode="constant", constant_values=False
    )
    counts = padded.reshape(gh, step, gw, step).sum(axis=(1, 3), dtype=np.int32)
    return counts > 0, counts, step


def _bfs_component(
    grid_mask: np.ndarray,
    grid_counts: np.ndarray,
    visited: np.ndarray,
    start: tuple[int, int],
    step: int,
    hw: tuple[int, int],
) -> tuple[int, int, int, int, int]:
    gh, gw = grid_mask.shape
    height, width = hw
    queue: deque[tuple[int, int]] = deque([start])
    visited[start[0], start[1]] = True
    gr_min = gr_max = start[0]
    gc_min = gc_max = start[1]
    pixel_count = 0

    while queue:
        row, col = queue.popleft()
        pixel_count += int(grid_counts[row, col])
        gr_min, gr_max = min(gr_min, row), max(gr_max, row)
        gc_min, gc_max = min(gc_min, col), max(gc_max, col)
        for nr, nc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= nr < gh and 0 <= nc < gw and grid_mask[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                queue.append((nr, nc))

    return (
        gr_min * step,
        gc_min * step,
        min((gr_max + 1) * step, height),
        min((gc_max + 1) * step, width),
        pixel_count,
    )


def _extract_flood_boxes(
    prob_map_hw: np.ndarray, threshold: float, max_regions: int = _DEFAULT_MAX_REGIONS
) -> list[tuple[int, int, int, int, float]]:
    validate_numeric_array(prob_map_hw, "prob_map_hw", expected_ndim=2, require_finite=True)
    if max_regions < 1:
        raise ValueError(f"max_regions must be >= 1, got {max_regions}")

    mask = prob_map_hw >= threshold
    if not np.any(mask):
        return []

    height, width = mask.shape
    total_pixels = float(height * width)
    grid_mask, grid_counts, step = _downsample_mask(mask)
    gh, gw = grid_mask.shape
    visited = np.zeros((gh, gw), dtype=bool)
    raw_regions: list[tuple[int, int, int, int, int]] = []

    for r in range(gh):
        for c in range(gw):
            if grid_mask[r, c] and not visited[r, c]:
                raw_regions.append(
                    _bfs_component(grid_mask, grid_counts, visited, (r, c), step, (height, width))
                )

    raw_regions.sort(key=lambda item: (-item[4], item[0], item[1], item[2], item[3]))
    return [
        (r0, c0, r1, c1, count / total_pixels)
        for r0, c0, r1, c1, count in raw_regions[:max_regions]
    ]


def _build_feature(
    region_index: int,
    region: tuple[int, int, int, int, float],
    height: int,
    width: int,
    bbox: tuple[float, float, float, float] | None,
) -> dict[str, Any]:
    row_min, col_min, row_max, col_max, area_fraction = region
    geometry: dict[str, Any] | None = None
    if bbox is not None:
        min_lon, min_lat, max_lon, max_lat = bbox
        lon0 = min_lon + (col_min / width) * (max_lon - min_lon)
        lon1 = min_lon + (col_max / width) * (max_lon - min_lon)
        lat1 = max_lat - (row_min / height) * (max_lat - min_lat)
        lat0 = max_lat - (row_max / height) * (max_lat - min_lat)
        geometry = {
            "type": "Polygon",
            "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]],
        }
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {
            "region_id": region_index,
            "area_fraction": round(area_fraction, 6),
            "pixel_bbox": [row_min, col_min, row_max, col_max],
        },
    }


def _build_enrichment_payload(
    frame: FramePacket,
    inference: InferenceResult,
    threshold: float,
    enrichment_cfg: EnrichmentConfig,
) -> dict[str, Any]:
    if not enrichment_cfg.enabled:
        return {"enabled": False}
    if frame.image_chw.shape[1:] != inference.prob_map_hw.shape:
        logger.warning(
            "Skipping spectral enrichment for '%s': image shape %s != prob_map shape %s",
            frame.frame_id,
            frame.image_chw.shape[1:],
            inference.prob_map_hw.shape,
        )
        return {
            "enabled": True,
            "status": "skipped_shape_mismatch",
            "radiometric_reconstructed": frame.band_scale_bounds is not None,
            "indices": {},
        }
    return compute_spectral_enrichment(
        frame, inference.prob_map_hw, threshold, enrichment_cfg.enabled_indices
    )


def _build_geojson_payload(
    frame: FramePacket,
    inference: InferenceResult,
    verdict: WatchdogVerdict,
    threshold: float,
    enrichment_cfg: EnrichmentConfig,
) -> dict[str, Any]:
    height, width = inference.prob_map_hw.shape
    regions = _extract_flood_boxes(inference.prob_map_hw, threshold)
    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "properties": {
            "frame_id": frame.frame_id,
            "aoi_name": frame.aoi_name,
            "capture_time_utc": frame.capture_time_utc,
            "flood_fraction": float(inference.flood_fraction),
            "model_sha256": inference.model_sha256,
            "execution_provider": inference.execution_provider,
            "double_check_ran": bool(verdict.double_check_ran),
            "double_check_max_diff": verdict.double_check_max_diff,
            "raw_bytes": int(frame.raw_bytes),
            "spectral_enrichment": _build_enrichment_payload(
                frame, inference, threshold, enrichment_cfg
            ),
        },
        "features": [_build_feature(i, reg, height, width, frame.bbox) for i, reg in enumerate(regions)],
    }
    geojson["properties"]["payload_sha256"] = hashlib.sha256(
        canonical_json(geojson).encode("utf-8")
    ).hexdigest()
    return geojson


class InsightPacker:
    """Packs Watchdog-verified flood alerts into compact GeoJSON and telemetry JSON."""

    def __init__(self, config: PipelineConfig, output_dir: str | Path | None = None) -> None:
        self._config = require_instance(config, PipelineConfig, "config")
        self._output_dir = (
            Path(output_dir) if output_dir is not None else Path(config.input.output_dir)
        )

    @property
    def output_dir(self) -> Path:
        """Configured root output directory."""
        return self._output_dir

    def write_flood_alert(
        self,
        frame: FramePacket,
        inference: InferenceResult,
        verdict: WatchdogVerdict,
    ) -> tuple[Path, int]:
        """Serialize a Watchdog-verified flood alert into compact GeoJSON."""
        require_instance(frame, FramePacket, "frame")
        require_instance(inference, InferenceResult, "inference")
        require_instance(verdict, WatchdogVerdict, "verdict")
        if frame.frame_id != inference.frame_id or frame.frame_id != verdict.frame_id:
            raise ValueError("frame_id mismatch across frame, inference, and verdict")
        if not verdict.passed:
            raise ValueError(
                f"Refusing to emit alert for failed Watchdog verdict on '{frame.frame_id}'"
            )

        geojson = _build_geojson_payload(
            frame,
            inference,
            verdict,
            self._config.inference.flood_prob_threshold,
            self._config.enrichment,
        )
        alerts_dir = self._output_dir / "alerts"
        alert_path = alerts_dir / f"{_safe_stem(frame.frame_id)}_alert.geojson"
        if alert_path.resolve().parent != alerts_dir.resolve():
            raise ValueError(f"Alert path escaped alerts directory: {alert_path}")
        return alert_path, atomic_write_json(alert_path, geojson)

    def write_telemetry_summary(self, metrics: dict[str, Any]) -> tuple[Path, int]:
        """Write provenance and downlink compression telemetry atomically."""
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be a dict")
        raw_bytes = require_float(metrics.get("total_raw_bytes", 0), "total_raw_bytes", min_value=0.0)
        out_bytes = require_float(metrics.get("total_output_bytes", 0), "total_output_bytes", min_value=0.0)
        summary = dict(metrics)
        summary["downlink_reduction_pct"] = (
            round((1.0 - out_bytes / raw_bytes) * 100.0, 4) if raw_bytes > 0 else 0.0
        )
        summary_path = self._output_dir / "telemetry_summary.json"
        return summary_path, atomic_write_json(summary_path, summary)
