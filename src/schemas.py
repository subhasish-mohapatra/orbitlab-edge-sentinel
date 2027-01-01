"""Immutable layer contracts and validated configuration schemas."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from pathlib import Path
import re
from typing import Any, TypeVar

import numpy as np
import yaml

VALID_RUNTIME_MODES = frozenset({"orbitlab", "local"})
_TOP_SECTIONS = frozenset({"runtime", "input", "gatekeeper", "inference", "watchdog"})
_ALLOWED_SECTIONS = _TOP_SECTIONS | frozenset({"enrichment"})
_DEFAULT_ENRICHMENT_INDICES = ("ndwi", "ndvi", "turbidity_red_green", "mndwi")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_T = TypeVar("_T")


def require_instance(value: Any, cls: type[_T], name: str) -> _T:
    """Validate that value is an instance of cls."""
    if not isinstance(value, cls):
        raise ValueError(f"{name} must be a {cls.__name__} instance")
    return value


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field} must be >= {min_value}, got {value}")
    return value


def require_float(
    value: Any,
    field: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate that value is a finite number within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite, got {value}")
    if min_value is not None and (numeric <= min_value if strict_min else numeric < min_value):
        op = ">" if strict_min else ">="
        raise ValueError(f"{field} must be {op} {min_value}, got {numeric}")
    if max_value is not None and numeric > max_value:
        raise ValueError(f"{field} must be <= {max_value}, got {numeric}")
    return numeric


def require_str(value: Any, field: str, *, allow_empty: bool = False) -> str:
    """Validate that value is a string and non-empty unless allow_empty=True."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a str, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_unique_strs(
    value: Any, field: str, *, allow_empty: bool = False, label: str = "band names"
) -> tuple[str, ...]:
    if not isinstance(value, tuple) or (not allow_empty and not value):
        kind = "a tuple" if allow_empty else "a non-empty tuple"
        raise ValueError(f"{field} must be {kind} of strings")
    cleaned = tuple(require_str(item, f"{field}[{idx}]") for idx, item in enumerate(value))
    normalized = [item.strip().lower() for item in cleaned]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field} must not contain duplicate {label}: {list(cleaned)}")
    return cleaned


def deduplicate_frame_id(raw_id: str, seen_ids: set[str]) -> str:
    """Return raw_id unchanged on first sight or suffix collisions deterministically."""
    candidate = raw_id
    suffix = 2
    while candidate in seen_ids:
        candidate = f"{raw_id}__{suffix}"
        suffix += 1
    seen_ids.add(candidate)
    return candidate


def _validate_band_scale_bounds(
    bounds: Any, expected_len: int
) -> tuple[tuple[float, float], ...] | None:
    if bounds is None:
        return None
    if not isinstance(bounds, tuple) or len(bounds) != expected_len:
        raise ValueError(
            f"band_scale_bounds must be None or a {expected_len}-tuple of (low, high) pairs"
        )
    validated: list[tuple[float, float]] = []
    for idx, pair in enumerate(bounds):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"band_scale_bounds[{idx}] must be a 2-tuple (low, high)")
        low = require_float(pair[0], f"band_scale_bounds[{idx}][0]")
        high = require_float(pair[1], f"band_scale_bounds[{idx}][1]")
        if high < low:
            raise ValueError(f"band_scale_bounds[{idx}] requires high >= low, got ({low}, {high})")
        validated.append((low, high))
    return tuple(validated)


def _validate_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    if not isinstance(bbox, tuple) or len(bbox) != 4:
        raise ValueError("bbox must be None or a 4-tuple of finite numbers")
    min_lon, min_lat, max_lon, max_lat = (
        require_float(v, f"bbox[{i}]") for i, v in enumerate(bbox)
    )
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValueError(
            f"bbox longitudes must satisfy -180 <= min_lon < max_lon <= 180, got ({min_lon}, {max_lon})"
        )
    if not (-90.0 <= min_lat < max_lat <= 90.0):
        raise ValueError(
            f"bbox latitudes must satisfy -90 <= min_lat < max_lat <= 90, got ({min_lat}, {max_lat})"
        )
    return (min_lon, min_lat, max_lon, max_lat)


def coerce_wgs84_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    """Convert list/tuple or OrbitLab dict bbox into a validated WGS84 4-tuple."""
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, Mapping):
        keys = ("min_lng", "min_lat", "max_lng", "max_lat")
        if not all(k in raw_bbox for k in keys):
            raise ValueError(f"Sidecar bbox dict missing required keys {keys}")
        raw_seq: tuple[Any, ...] = tuple(raw_bbox[k] for k in keys)
    elif isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        raw_seq = tuple(raw_bbox)
    else:
        raise ValueError(f"Unsupported bbox format: {raw_bbox!r}")
    return _validate_bbox(raw_seq)


def validate_cloud_pct(raw_val: Any) -> float | None:
    """Validate optional cloud cover percentage strictly within [0.0, 100.0]."""
    if raw_val is None:
        return None
    return require_float(raw_val, "cloud_meta_pct", min_value=0.0, max_value=100.0)


def validate_numeric_array(
    arr: Any, field: str, *, expected_ndim: int, require_finite: bool
) -> None:
    """Validate ndarray rank, non-zero shape, real numeric dtype, and optional finiteness."""
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{field} must be a numpy.ndarray, got {type(arr).__name__}")
    if (
        np.issubdtype(arr.dtype, np.bool_)
        or np.issubdtype(arr.dtype, np.complexfloating)
        or not np.issubdtype(arr.dtype, np.number)
    ):
        raise ValueError(f"{field} must have a numeric dtype, got {arr.dtype}")
    if arr.ndim != expected_ndim:
        raise ValueError(f"{field} must be {expected_ndim}D, got {arr.ndim}D")
    if any(dim <= 0 for dim in arr.shape):
        raise ValueError(f"{field} dimensions must be > 0, got shape {arr.shape}")
    if require_finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{field} contains NaN or Inf values")


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime execution mode and compute/memory budget settings."""

    mode: str
    wall_clock_budget_sec: float
    tile_size: int
    max_memory_mb: int

    def __post_init__(self) -> None:
        if require_str(self.mode, "runtime.mode") not in VALID_RUNTIME_MODES:
            raise ValueError(
                f"runtime.mode must be one of {sorted(VALID_RUNTIME_MODES)}, got {self.mode!r}"
            )
        budget = require_float(
            self.wall_clock_budget_sec,
            "runtime.wall_clock_budget_sec",
            min_value=0.0,
            strict_min=True,
        )
        object.__setattr__(self, "wall_clock_budget_sec", budget)
        _require_int(self.tile_size, "runtime.tile_size", min_value=1)
        _require_int(self.max_memory_mb, "runtime.max_memory_mb", min_value=1)


@dataclass(frozen=True)
class InputConfig:
    """Input band contract and filesystem I/O directory settings."""

    required_bands: tuple[str, ...]
    local_data_dir: str
    output_dir: str

    def __post_init__(self) -> None:
        _require_unique_strs(self.required_bands, "input.required_bands")
        require_str(self.local_data_dir, "input.local_data_dir")
        require_str(self.output_dir, "input.output_dir")


@dataclass(frozen=True)
class GatekeeperConfig:
    """CPU quality gate thresholds for sharpness and cloud/bright pixel rejection."""

    min_sharpness_laplacian: float
    max_cloud_fraction: float
    max_bright_pixel_fraction: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "min_sharpness_laplacian",
            require_float(self.min_sharpness_laplacian, "gatekeeper.min_sharpness_laplacian", min_value=0.0),
        )
        for field in ("max_cloud_fraction", "max_bright_pixel_fraction"):
            val = require_float(getattr(self, field), f"gatekeeper.{field}", min_value=0.0, max_value=1.0)
            object.__setattr__(self, field, val)


@dataclass(frozen=True)
class InferenceConfig:
    """ONNX model path, integrity digest, device flag, and flood alert thresholds."""

    model_path: str
    expected_sha256: str
    use_gpu: bool
    flood_prob_threshold: float
    alert_area_fraction_threshold: float

    def __post_init__(self) -> None:
        require_str(self.model_path, "inference.model_path")
        require_str(self.expected_sha256, "inference.expected_sha256", allow_empty=True)
        if self.expected_sha256 != "" and not _HEX64_RE.fullmatch(self.expected_sha256.strip()):
            raise ValueError(
                "inference.expected_sha256 must be empty or a 64-character hex string"
            )
        _require_bool(self.use_gpu, "inference.use_gpu")
        for field in ("flood_prob_threshold", "alert_area_fraction_threshold"):
            val = require_float(getattr(self, field), f"inference.{field}", min_value=0.0, max_value=1.0)
            object.__setattr__(self, field, val)


@dataclass(frozen=True)
class WatchdogConfig:
    """Radiation fault tolerance and double-check inference tolerance settings."""

    enable_double_check_on_alert: bool
    max_double_check_diff: float

    def __post_init__(self) -> None:
        _require_bool(self.enable_double_check_on_alert, "watchdog.enable_double_check_on_alert")
        diff = require_float(
            self.max_double_check_diff, "watchdog.max_double_check_diff", min_value=0.0, max_value=1.0
        )
        object.__setattr__(self, "max_double_check_diff", diff)


@dataclass(frozen=True)
class EnrichmentConfig:
    """Optional Layer 5 spectral enrichment plugin configuration."""

    enabled: bool = True
    enabled_indices: tuple[str, ...] = _DEFAULT_ENRICHMENT_INDICES

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enrichment.enabled")
        _require_unique_strs(
            self.enabled_indices, "enrichment.enabled_indices", allow_empty=True, label="index names"
        )


_SECTION_CLASSES: dict[str, type[Any]] = {
    "runtime": RuntimeConfig,
    "input": InputConfig,
    "gatekeeper": GatekeeperConfig,
    "inference": InferenceConfig,
    "watchdog": WatchdogConfig,
    "enrichment": EnrichmentConfig,
}


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level validated configuration for the 5-layer pipeline."""

    runtime: RuntimeConfig
    input: InputConfig
    gatekeeper: GatekeeperConfig
    inference: InferenceConfig
    watchdog: WatchdogConfig
    enrichment: EnrichmentConfig = EnrichmentConfig()

    def __post_init__(self) -> None:
        for name, cls in _SECTION_CLASSES.items():
            require_instance(getattr(self, name), cls, name)


@dataclass(frozen=True)
class FramePacket:
    """Layer 1 -> Layer 2 contract holding a single normalized multi-band frame."""

    frame_id: str
    aoi_name: str
    capture_time_utc: str
    image_chw: np.ndarray
    band_names: tuple[str, ...]
    bbox: tuple[float, float, float, float] | None
    raw_bytes: int
    cloud_meta_pct: float | None
    band_scale_bounds: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        require_str(self.frame_id, "frame_id")
        require_str(self.aoi_name, "aoi_name")
        require_str(self.capture_time_utc, "capture_time_utc")
        validate_numeric_array(self.image_chw, "image_chw", expected_ndim=3, require_finite=True)
        bands = _require_unique_strs(self.band_names, "band_names")
        if self.image_chw.shape[0] != len(bands):
            raise ValueError(
                f"image_chw channel count ({self.image_chw.shape[0]}) "
                f"does not match len(band_names) ({len(bands)})"
            )
        _validate_bbox(self.bbox)
        _require_int(self.raw_bytes, "raw_bytes", min_value=0)
        validate_cloud_pct(self.cloud_meta_pct)
        _validate_band_scale_bounds(self.band_scale_bounds, len(bands))


@dataclass(frozen=True)
class GatekeeperResult:
    """Layer 2 -> Layer 3 contract recording CPU blur and cloud screening verdict."""

    frame_id: str
    passed: bool
    sharpness_score: float
    cloud_fraction: float
    reject_reason: str | None

    def __post_init__(self) -> None:
        require_str(self.frame_id, "frame_id")
        _require_bool(self.passed, "passed")
        require_float(self.sharpness_score, "sharpness_score", min_value=0.0)
        require_float(self.cloud_fraction, "cloud_fraction", min_value=0.0, max_value=1.0)
        if self.reject_reason is not None:
            require_str(self.reject_reason, "reject_reason")


@dataclass(frozen=True)
class InferenceResult:
    """Layer 3 -> Layer 4 contract holding raw segmentation output and telemetry."""

    frame_id: str
    prob_map_hw: np.ndarray
    flood_fraction: float
    latency_ms: float
    execution_provider: str
    model_sha256: str

    def __post_init__(self) -> None:
        require_str(self.frame_id, "frame_id")
        # Watchdog (Layer 4) is responsible for detecting NaN/Inf/range faults.
        validate_numeric_array(self.prob_map_hw, "prob_map_hw", expected_ndim=2, require_finite=False)
        require_float(self.flood_fraction, "flood_fraction", min_value=0.0, max_value=1.0)
        require_float(self.latency_ms, "latency_ms", min_value=0.0)
        require_str(self.execution_provider, "execution_provider")
        require_str(self.model_sha256, "model_sha256", allow_empty=True)


@dataclass(frozen=True)
class WatchdogVerdict:
    """Layer 4 -> Layer 5 contract certifying integrity and double-check agreement."""

    frame_id: str
    passed: bool
    weight_checksum_ok: bool
    output_sanity_ok: bool
    double_check_ran: bool
    double_check_max_diff: float | None
    failure_reason: str | None

    def __post_init__(self) -> None:
        require_str(self.frame_id, "frame_id")
        _require_bool(self.passed, "passed")
        _require_bool(self.weight_checksum_ok, "weight_checksum_ok")
        _require_bool(self.output_sanity_ok, "output_sanity_ok")
        _require_bool(self.double_check_ran, "double_check_ran")
        if self.double_check_max_diff is not None:
            require_float(self.double_check_max_diff, "double_check_max_diff", min_value=0.0)
        if self.failure_reason is not None:
            require_str(self.failure_reason, "failure_reason")


@dataclass(frozen=True)
class CheckpointEntry:
    """Layer 5 atomic checkpoint record persisted in checkpoint.jsonl."""

    frame_id: str
    status: str
    timestamp_utc: str
    output_bytes: int
    latency_ms: float
    model_sha256: str

    def __post_init__(self) -> None:
        require_str(self.frame_id, "frame_id")
        require_str(self.status, "status")
        require_str(self.timestamp_utc, "timestamp_utc")
        _require_int(self.output_bytes, "output_bytes", min_value=0)
        require_float(self.latency_ms, "latency_ms", min_value=0.0)
        require_str(self.model_sha256, "model_sha256", allow_empty=True)


_LIST_TUPLE_FIELDS: dict[str, tuple[str, str]] = {
    "input": ("required_bands", "input.required_bands must be a list of strings"),
    "enrichment": ("enabled_indices", "enrichment.enabled_indices must be a list of strings"),
}


def _parse_section(
    raw: Mapping[str, Any], section: str, cls: type[Any], *, optional: bool = False
) -> Any:
    sec = raw[section]
    if not isinstance(sec, Mapping):
        raise ValueError(f"Config section '{section}' must be a mapping")
    expected = frozenset(f.name for f in fields(cls))
    actual = frozenset(sec.keys())
    missing = [] if optional else sorted(expected - actual, key=str)
    unknown = sorted(actual - expected, key=str)
    if missing or unknown:
        raise ValueError(
            f"Config section '{section}' key mismatch: missing={missing}, unknown={unknown}"
        )
    kwargs = dict(sec)
    if section in _LIST_TUPLE_FIELDS:
        key, err = _LIST_TUPLE_FIELDS[section]
        if key in kwargs:
            if not isinstance(kwargs[key], list):
                raise ValueError(err)
            kwargs[key] = tuple(kwargs[key])
    return cls(**kwargs)


def load_config(path: str | Path) -> PipelineConfig:
    """Load and strictly validate PipelineConfig from a YAML file."""
    cfg_path = Path(path)
    raw_text = cfg_path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML config '{cfg_path}': {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Config '{cfg_path}' must contain a top-level YAML mapping")

    actual_sections = frozenset(parsed.keys())
    missing = sorted(_TOP_SECTIONS - actual_sections, key=str)
    unknown = sorted(actual_sections - _ALLOWED_SECTIONS, key=str)
    if missing or unknown:
        raise ValueError(
            f"Config '{cfg_path}' section mismatch: missing={missing}, unknown={unknown}"
        )

    return PipelineConfig(
        runtime=_parse_section(parsed, "runtime", RuntimeConfig),
        input=_parse_section(parsed, "input", InputConfig),
        gatekeeper=_parse_section(parsed, "gatekeeper", GatekeeperConfig),
        inference=_parse_section(parsed, "inference", InferenceConfig),
        watchdog=_parse_section(parsed, "watchdog", WatchdogConfig),
        enrichment=(
            _parse_section(parsed, "enrichment", EnrichmentConfig, optional=True)
            if "enrichment" in parsed
            else EnrichmentConfig()
        ),
    )
