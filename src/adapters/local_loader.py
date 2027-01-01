"""Layer 1 local filesystem frame adapter for .npy and optional GeoTIFF inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.adapters.normalizer import normalize_frame_chw_with_bounds
from src.schemas import (
    FramePacket,
    PipelineConfig,
    coerce_wgs84_bbox,
    deduplicate_frame_id,
    require_instance,
    validate_cloud_pct,
)

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = frozenset({".npy", ".tif", ".tiff"})
_T = TypeVar("_T")


class _BandShapeContractError(ValueError):
    """Raised when a readable frame violates configured 3D band count contract."""


def _load_image_array(file_path: Path) -> np.ndarray:
    """Load a numeric .npy or GeoTIFF (C, H, W) array without pickle."""
    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(file_path, allow_pickle=False)
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"Expected ndarray in '{file_path}', got {type(arr).__name__}")
        return arr
    if suffix in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError(
                f"Reading GeoTIFF '{file_path}' requires 'rasterio', which is not installed"
            ) from exc
        with rasterio.open(file_path) as src:
            return src.read()
    raise ValueError(f"Unsupported image extension '{suffix}' for '{file_path}'")


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {constant!r}")


def _parse_sidecar(file_path: Path, resolved_root: Path | None = None) -> dict[str, Any]:
    """Read optional <stem>.json sidecar metadata, degrading safely on corruption."""
    sidecar_path = file_path.with_suffix(".json")
    if not sidecar_path.exists() and not sidecar_path.is_symlink():
        return {}
    try:
        resolved_sidecar = sidecar_path.resolve(strict=True)
        if resolved_root is not None and not resolved_sidecar.is_relative_to(resolved_root):
            logger.warning("Ignoring sidecar escaping local_data_dir: '%s'", sidecar_path)
            return {}
        if not resolved_sidecar.is_file():
            return {}
        parsed = json.loads(
            resolved_sidecar.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Ignoring invalid sidecar metadata '%s': %s", sidecar_path, exc)
        return {}
    if not isinstance(parsed, dict):
        logger.warning("Ignoring non-object sidecar metadata '%s'", sidecar_path)
        return {}
    return parsed


def _safe_parse(
    parser: Callable[[Any], _T], raw_val: Any, field: str, label: str
) -> _T | None:
    try:
        return parser(raw_val)
    except ValueError as exc:
        logger.warning("Ignoring invalid %s for '%s': %s", field, label, exc)
        return None


def _non_empty_str(raw_val: Any, fallback: str) -> str:
    return raw_val.strip() if isinstance(raw_val, str) and raw_val.strip() else fallback


class LocalFrameAdapter:
    """Streams single multi-band frames from a local directory."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = require_instance(config, PipelineConfig, "config")

    def _discover_files(self) -> tuple[list[Path], Path]:
        data_dir = Path(self._config.input.local_data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Local data directory not found: {data_dir}")
        if not data_dir.is_dir():
            raise NotADirectoryError(f"Local data path is not a directory: {data_dir}")
        resolved_root = data_dir.resolve()
        accepted: list[Path] = []
        for entry in sorted(data_dir.iterdir(), key=lambda p: p.name):
            if entry.suffix.lower() not in _SUPPORTED_EXTENSIONS:
                continue
            try:
                resolved = entry.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                logger.warning("Skipping unreadable or broken frame path '%s': %s", entry.name, exc)
                continue
            if not resolved.is_relative_to(resolved_root):
                logger.warning("Skipping symlink escaping local_data_dir: '%s'", entry.name)
                continue
            if resolved.is_file():
                accepted.append(entry)
        return accepted, resolved_root

    def _build_packet(
        self, file_path: Path, resolved_root: Path, seen_ids: set[str]
    ) -> FramePacket:
        file_stat = file_path.stat()
        raw_arr = _load_image_array(file_path)
        expected_bands = self._config.input.required_bands
        if raw_arr.ndim != 3:
            raise _BandShapeContractError(
                f"Frame '{file_path.name}' must be 3D (C, H, W), got shape {raw_arr.shape}"
            )
        if raw_arr.shape[0] != len(expected_bands):
            raise _BandShapeContractError(
                f"Frame '{file_path.name}' band count ({raw_arr.shape[0]}) "
                f"does not match required_bands ({len(expected_bands)})"
            )

        normalized, band_scale_bounds = normalize_frame_chw_with_bounds(raw_arr)
        meta = _parse_sidecar(file_path, resolved_root)
        cloud_raw = meta.get("cloud_meta_pct", meta.get("max_cloud_coverage"))
        default_time = datetime.fromtimestamp(
            file_stat.st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        return FramePacket(
            frame_id=deduplicate_frame_id(file_path.stem, seen_ids),
            aoi_name=_non_empty_str(meta.get("aoi_name"), "local_aoi"),
            capture_time_utc=_non_empty_str(
                meta.get("capture_time_utc") or meta.get("capture_date"), default_time
            ),
            image_chw=normalized,
            band_names=expected_bands,
            bbox=_safe_parse(coerce_wgs84_bbox, meta.get("bbox"), "sidecar bbox", file_path.name),
            raw_bytes=file_stat.st_size,
            cloud_meta_pct=_safe_parse(validate_cloud_pct, cloud_raw, "cloud_meta_pct", file_path.name),
            band_scale_bounds=band_scale_bounds,
        )

    def _iter_packets(self, files: list[Path], resolved_root: Path) -> Iterator[FramePacket]:
        seen_ids: set[str] = set()
        for file_path in files:
            try:
                yield self._build_packet(file_path, resolved_root, seen_ids)
            except (ImportError, _BandShapeContractError):
                raise
            except Exception as exc:
                logger.warning("Skipping corrupt or unreadable frame '%s': %s", file_path.name, exc)

    def stream_frames(self) -> Iterator[FramePacket]:
        """Stream normalized FramePackets one at a time in sorted filename order."""
        files, resolved_root = self._discover_files()
        return self._iter_packets(files, resolved_root)
