"""Declarative, pluggable Layer 5 spectral enrichment registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import math
from typing import Any

import numpy as np

from src.schemas import (
    FramePacket,
    require_float,
    require_instance,
    require_str,
    validate_numeric_array,
)

logger = logging.getLogger(__name__)

_EPSILON = np.float64(1e-6)
_NDVI_VEG_THRESHOLD = 0.25
_BAND_ALIASES: dict[str, tuple[str, ...]] = {
    "coastal-blue": ("coastal-blue", "b01"),
    "blue": ("blue", "b02"),
    "green": ("green", "b03"),
    "red": ("red", "b04"),
    "red-edge": ("red-edge", "b05"),
    "nir": ("nir", "nir-2", "b08", "nir-1", "b06"),
    "swir": ("swir", "swir-1", "swir1", "swir-2", "swir2", "b11", "b12"),
}

SpectralEvaluator = Callable[[dict[str, np.ndarray], np.ndarray], dict[str, Any]]


@dataclass(frozen=True)
class SpectralIndexSpec:
    """Declarative plugin descriptor for a single spectral enrichment index."""

    name: str
    required_bands: tuple[str, ...]
    evaluator: SpectralEvaluator

    def __post_init__(self) -> None:
        require_str(self.name, "SpectralIndexSpec.name")
        if not isinstance(self.required_bands, tuple):
            raise ValueError("SpectralIndexSpec.required_bands must be a tuple")
        for idx, band in enumerate(self.required_bands):
            require_str(band, f"required_bands[{idx}]")
        if not callable(self.evaluator):
            raise ValueError("SpectralIndexSpec.evaluator must be callable")


SPECTRAL_INDEX_REGISTRY: dict[str, SpectralIndexSpec] = {}


def register_spectral_index(spec: SpectralIndexSpec, *, overwrite: bool = False) -> None:
    """Register a spectral index plugin spec into SPECTRAL_INDEX_REGISTRY."""
    require_instance(spec, SpectralIndexSpec, "spec")
    if spec.name in SPECTRAL_INDEX_REGISTRY and not overwrite:
        raise ValueError(f"Spectral index '{spec.name}' is already registered")
    SPECTRAL_INDEX_REGISTRY[spec.name] = spec


def _find_band_index(required_band: str, band_names: tuple[str, ...]) -> int | None:
    lookup: dict[str, int] = {}
    for idx, name in enumerate(band_names):
        lookup.setdefault(name.strip().lower(), idx)
    key = required_band.strip().lower()
    candidates = (key, *_BAND_ALIASES.get(key, ()))
    return next((lookup[c] for c in candidates if c in lookup), None)


def _reconstruct_band(frame: FramePacket, band_index: int) -> np.ndarray:
    band_f64 = frame.image_chw[band_index].astype(np.float64, copy=True)
    if frame.band_scale_bounds is None:
        band_f64.setflags(write=False)
        return band_f64

    low, high = frame.band_scale_bounds[band_index]
    span = float(high) - float(low)
    if math.isfinite(span):
        reconstructed = float(low) + band_f64 * span
    else:
        half_span = float(high) * 0.5 - float(low) * 0.5
        reconstructed = (float(low) * 0.5 + band_f64 * half_span) * 2.0
    reconstructed.setflags(write=False)
    return reconstructed


def _safe_normalized_diff(band_a: np.ndarray, band_b: np.ndarray) -> np.ndarray:
    a = band_a.astype(np.float64, copy=False)
    b = band_b.astype(np.float64, copy=False)
    denom = a + b
    valid = (
        np.isfinite(a) & np.isfinite(b) & (a >= 0.0) & (b >= 0.0) & np.isfinite(denom) & (denom > _EPSILON)
    )
    out = np.full(a.shape, np.nan, dtype=np.float64)
    np.divide(a - b, denom, out=out, where=valid)
    return out


def _summarize_water_index(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"mean_in_flood": None, "positive_water_agreement_fraction": None}
    return {
        "mean_in_flood": round(float(np.mean(finite, dtype=np.float64)), 6),
        "positive_water_agreement_fraction": round(float(np.mean(finite > 0.0)), 6),
    }


def _eval_ndwi(bands: dict[str, np.ndarray], flood_mask: np.ndarray) -> dict[str, float | None]:
    return _summarize_water_index(_safe_normalized_diff(bands["green"][flood_mask], bands["nir"][flood_mask]))


def _eval_mndwi(bands: dict[str, np.ndarray], flood_mask: np.ndarray) -> dict[str, float | None]:
    return _summarize_water_index(_safe_normalized_diff(bands["green"][flood_mask], bands["swir"][flood_mask]))


def _eval_ndvi(bands: dict[str, np.ndarray], flood_mask: np.ndarray) -> dict[str, float | None]:
    land_mask = ~flood_mask
    ndvi = _safe_normalized_diff(bands["nir"][land_mask], bands["red"][land_mask])
    finite = ndvi[np.isfinite(ndvi)]
    if finite.size == 0:
        return {"mean_surrounding_land": None, "vegetated_adjacent_fraction": None}
    return {
        "mean_surrounding_land": round(float(np.mean(finite, dtype=np.float64)), 6),
        "vegetated_adjacent_fraction": round(float(np.mean(finite >= _NDVI_VEG_THRESHOLD)), 6),
    }


def _eval_turbidity_red_green(
    bands: dict[str, np.ndarray], flood_mask: np.ndarray
) -> dict[str, float | None]:
    red = bands["red"][flood_mask].astype(np.float64, copy=False)
    green = bands["green"][flood_mask].astype(np.float64, copy=False)
    valid = np.isfinite(red) & np.isfinite(green) & (red >= 0.0) & (green > _EPSILON)
    ratio = np.full(red.shape, np.nan, dtype=np.float64)
    np.divide(red, green, out=ratio, where=valid)
    finite = ratio[np.isfinite(ratio)]
    return {
        "mean_in_flood": None if finite.size == 0 else round(float(np.mean(finite, dtype=np.float64)), 6)
    }


def _sanitize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Non-finite metric value returned: {value!r}")
        return numeric
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    raise TypeError(f"Unsupported metric value type: {type(value).__name__}")


def _prepare_plugin_bands(
    spec: SpectralIndexSpec, frame: FramePacket, band_cache: dict[int, np.ndarray]
) -> tuple[dict[str, np.ndarray], list[str]]:
    resolved: dict[str, int] = {}
    missing: list[str] = []
    for req_band in spec.required_bands:
        idx = _find_band_index(req_band, frame.band_names)
        if idx is None:
            missing.append(req_band)
        else:
            resolved[req_band] = idx
    if missing:
        return {}, missing

    plugin_bands: dict[str, np.ndarray] = {}
    for req_band, idx in resolved.items():
        if idx not in band_cache:
            band_cache[idx] = _reconstruct_band(frame, idx)
        plugin_bands[req_band] = band_cache[idx]
    return plugin_bands, []


def _run_plugin(
    index_name: str,
    frame: FramePacket,
    flood_mask: np.ndarray,
    band_cache: dict[int, np.ndarray],
) -> dict[str, Any]:
    spec = SPECTRAL_INDEX_REGISTRY.get(index_name)
    if spec is None:
        logger.error("Unknown spectral index '%s' for frame '%s'", index_name, frame.frame_id)
        return {"status": "error", "error": f"Unknown spectral index '{index_name}'"}

    plugin_bands, missing = _prepare_plugin_bands(spec, frame, band_cache)
    if missing:
        return {"status": "skipped_missing_bands", "missing_bands": missing}

    try:
        raw_metrics = spec.evaluator(plugin_bands, flood_mask)
        if not isinstance(raw_metrics, Mapping):
            raise TypeError(
                f"Plugin '{index_name}' must return a mapping, got {type(raw_metrics).__name__}"
            )
        sanitized = _sanitize_json_value(dict(raw_metrics))
        json.dumps(sanitized, allow_nan=False)
    except Exception as exc:
        logger.exception(
            "Spectral enrichment plugin '%s' failed on frame '%s': %s",
            index_name,
            frame.frame_id,
            exc,
        )
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    return {"status": "ok", **{k: v for k, v in sanitized.items() if k != "status"}}


def compute_spectral_enrichment(
    frame: FramePacket,
    prob_map_hw: np.ndarray,
    flood_threshold: float = 0.5,
    enabled_indices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute configured spectral indices on flood/land regions with fault containment."""
    require_instance(frame, FramePacket, "frame")
    validate_numeric_array(prob_map_hw, "prob_map_hw", expected_ndim=2, require_finite=True)
    expected_hw = frame.image_chw.shape[1:]
    if prob_map_hw.shape != expected_hw:
        raise ValueError(
            f"prob_map_hw shape {prob_map_hw.shape} != frame spatial shape {expected_hw}"
        )
    thresh = require_float(flood_threshold, "flood_threshold", min_value=0.0, max_value=1.0)

    flood_mask = prob_map_hw >= thresh
    requested = tuple(SPECTRAL_INDEX_REGISTRY.keys()) if enabled_indices is None else tuple(enabled_indices)
    band_cache: dict[int, np.ndarray] = {}
    return {
        "enabled": True,
        "radiometric_reconstructed": frame.band_scale_bounds is not None,
        "indices": {
            name: _run_plugin(name, frame, flood_mask, band_cache) for name in requested
        },
    }


for _spec in (
    SpectralIndexSpec("ndwi", ("green", "nir"), _eval_ndwi),
    SpectralIndexSpec("ndvi", ("nir", "red"), _eval_ndvi),
    SpectralIndexSpec("turbidity_red_green", ("red", "green"), _eval_turbidity_red_green),
    SpectralIndexSpec("mndwi", ("green", "swir"), _eval_mndwi),
):
    register_spectral_index(_spec)
