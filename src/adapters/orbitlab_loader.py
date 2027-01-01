"""Layer 1 OrbitLab AICubeImageLoader streaming adapter."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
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
_T = TypeVar("_T")
_MAX_CONSECUTIVE_ITER_FAULTS = 16
_META_EXC = (TypeError, ValueError, AttributeError, UnicodeDecodeError, OSError)

_BAND_ALIASES: dict[str, tuple[str, ...]] = {
    "coastal-blue": ("coastal-blue", "B01"),
    "blue": ("blue", "B02"),
    "green": ("green", "B03"),
    "red": ("red", "B04"),
    "red-edge": ("red-edge", "B05"),
    "nir": ("nir", "nir-2", "B08", "nir-1", "B06"),
    "nir-1": ("nir-1", "B06", "nir"),
    "nir-2": ("nir-2", "B08", "nir"),
    "water-vapor": ("water-vapor", "B09"),
}


def _resolve_band_mapping(
    required_bands: Sequence[str], available_bands: Sequence[str]
) -> tuple[list[int], list[str]]:
    lower_lookup: dict[str, tuple[int, str]] = {}
    for idx, name in enumerate(available_bands):
        lower_lookup.setdefault(str(name).lower(), (idx, str(name)))

    indices: list[int] = []
    resolved_names: list[str] = []
    for req in required_bands:
        candidates = _BAND_ALIASES.get(req.lower(), (req,))
        match = next(
            (lower_lookup[c.lower()] for c in candidates if c.lower() in lower_lookup),
            None,
        )
        if match is None:
            raise ValueError(
                f"Required band '{req}' (aliases={candidates}) is missing from "
                f"available bands {list(available_bands)}"
            )
        indices.append(match[0])
        resolved_names.append(match[1])
    return indices, resolved_names


def _safe_loader_call(
    loader: Any, method_name: str, image_path: str, desc: str
) -> Any:
    fn = getattr(loader, method_name, None)
    if not callable(fn):
        return None
    try:
        return fn(image_path)
    except _META_EXC as exc:
        logger.warning(
            "Ignoring invalid %s metadata from %s for '%s': %s",
            desc,
            method_name,
            image_path,
            exc,
        )
        return None


def _extract_capture_time(loader: Any, record: Any) -> str:
    raw_meta = getattr(record, "metadata", None)
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    dt = _safe_loader_call(loader, "get_capture_time", record.path, "capture_time")
    if isinstance(dt, datetime):
        utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_time = meta.get("capture_time_utc") or meta.get("capture_date")
    if isinstance(raw_time, str) and raw_time.strip():
        return raw_time
    path_obj = Path(record.path)
    dt = (
        datetime.fromtimestamp(path_obj.stat().st_mtime, tz=timezone.utc)
        if path_obj.is_file()
        else datetime.now(timezone.utc)
    )
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_meta(
    loader: Any,
    record: Any,
    getter_name: str,
    meta_keys: tuple[str, ...],
    parser: Callable[[Any], _T],
    desc: str,
) -> _T | None:
    raw = _safe_loader_call(loader, getter_name, record.path, desc)
    if raw is None:
        raw_meta = getattr(record, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        raw = next((meta[k] for k in meta_keys if k in meta), None)
    try:
        return parser(raw)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Ignoring invalid %s metadata for '%s': %s",
            desc,
            getattr(record, "name", record.path),
            exc,
        )
        return None


def _call_wait(orig_wait: Any, timeout: float, poll: float) -> Any:
    try:
        return orig_wait(timeout=timeout, poll_interval=poll)
    except TypeError:
        try:
            return orig_wait(timeout=timeout)
        except TypeError:
            return orig_wait()


def _wrap_wait(loader: Any, deadline: float) -> Callable[[], None] | None:
    orig_wait = getattr(loader, "wait_for_next_image", None)
    if not callable(orig_wait):
        return None

    def _bounded_wait(timeout: float | None = None, poll_interval: float | None = None) -> Any:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            logger.warning("OrbitLab wait timeout bounded by wall_clock_budget_sec")
            return None
        if getattr(loader, "total_guidance_targets", None) == 0:
            get_next = getattr(loader, "get_next_image", None)
            return get_next() if callable(get_next) else _call_wait(orig_wait, min(remaining, 0.01), 0.0)
        req = timeout if timeout is not None else getattr(loader, "max_wait", remaining)
        eff_timeout = min(float(req), remaining)
        req_poll = poll_interval if poll_interval is not None else getattr(loader, "poll_interval", eff_timeout)
        return _call_wait(orig_wait, eff_timeout, min(float(req_poll), eff_timeout))

    try:
        loader.wait_for_next_image = _bounded_wait
        return lambda: setattr(loader, "wait_for_next_image", orig_wait)
    except (AttributeError, TypeError):
        return None


def _wrap_get_metadata(loader: Any) -> Callable[[], None] | None:
    orig_meta = getattr(loader, "get_metadata", None)
    if not callable(orig_meta):
        return None

    def _safe_get_meta(image_path: str) -> Any:
        try:
            return orig_meta(image_path)
        except _META_EXC as exc:
            logger.warning("Ignoring corrupt sidecar for '%s': %s", image_path, exc)
            return None

    try:
        loader.get_metadata = _safe_get_meta
        return lambda: setattr(loader, "get_metadata", orig_meta)
    except (AttributeError, TypeError):
        return None


def _install_loader_guards(loader: Any, deadline: float) -> Callable[[], None]:
    restorers = [r for r in (_wrap_wait(loader, deadline), _wrap_get_metadata(loader)) if r is not None]
    return lambda: [fn() for fn in restorers]


class OrbitLabFrameAdapter:
    """Streams single multi-band frames from an OrbitLab AICubeImageLoader."""

    def __init__(self, config: PipelineConfig, loader: Any | None = None) -> None:
        self._config = require_instance(config, PipelineConfig, "config")
        if loader is None:
            from aicube_image_loader import AICubeImageLoader

            loader = AICubeImageLoader()
        self._loader = loader

    def _validate_loader_bands(self) -> list[int]:
        available = list(getattr(self._loader, "selected_bands", ()))
        if not available:
            raise ValueError("AICubeImageLoader.selected_bands is empty")
        indices, resolved_names = _resolve_band_mapping(
            self._config.input.required_bands, available
        )
        require_fn = getattr(self._loader, "require_bands", None)
        if callable(require_fn):
            require_fn(resolved_names)
        return indices

    def _record_to_packet(
        self, record: Any, band_indices: list[int], seen_ids: set[str]
    ) -> FramePacket:
        data = getattr(record, "data", None)
        if not isinstance(data, np.ndarray) or data.ndim != 3:
            raise ValueError(f"Record '{getattr(record, 'name', '?')}' has invalid data")

        raw_meta = getattr(record, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        saved = meta.get("bands_saved")
        if saved is not None:
            if not isinstance(saved, Sequence) or isinstance(saved, (str, bytes)):
                raise ValueError("sidecar bands_saved must be a sequence of band names")
            effective_indices, _ = _resolve_band_mapping(
                self._config.input.required_bands, list(saved)
            )
            expected_count = len(saved)
        else:
            effective_indices = band_indices
            expected_count = len(getattr(self._loader, "selected_bands", ()))

        if data.shape[0] != expected_count:
            raise ValueError(
                f"Channel count {data.shape[0]} != expected band count {expected_count}"
            )
        normalized, band_scale_bounds = normalize_frame_chw_with_bounds(data[effective_indices])
        path_obj = Path(record.path)
        raw_bytes = int(path_obj.stat().st_size) if path_obj.is_file() else int(data.nbytes)
        raw_id = str(getattr(record, "name", "") or path_obj.stem)
        return FramePacket(
            frame_id=deduplicate_frame_id(raw_id, seen_ids),
            aoi_name=str(getattr(record, "aoi_name", "") or "orbitlab_aoi"),
            capture_time_utc=_extract_capture_time(self._loader, record),
            image_chw=normalized,
            band_names=self._config.input.required_bands,
            bbox=_extract_meta(
                self._loader, record, "get_bbox", ("bbox",), coerce_wgs84_bbox, "bbox"
            ),
            raw_bytes=raw_bytes,
            cloud_meta_pct=_extract_meta(
                self._loader,
                record,
                "get_cloud_coverage",
                ("cloud_meta_pct", "max_cloud_coverage"),
                validate_cloud_pct,
                "cloud coverage",
            ),
            band_scale_bounds=band_scale_bounds,
        )

    def _iter_records(self, band_indices: list[int]) -> Iterator[FramePacket]:
        deadline = time.monotonic() + float(self._config.runtime.wall_clock_budget_sec)
        restore = _install_loader_guards(self._loader, deadline)
        seen_ids: set[str] = set()
        consecutive_faults = 0
        try:
            iterator = iter(self._loader.iter_images(load=True))
            while consecutive_faults < _MAX_CONSECUTIVE_ITER_FAULTS:
                try:
                    record = next(iterator)
                except StopIteration:
                    break
                except Exception as exc:
                    consecutive_faults += 1
                    logger.warning("Skipping OrbitLab frame after loader error: %s", exc)
                    continue
                consecutive_faults = 0
                try:
                    yield self._record_to_packet(record, band_indices, seen_ids)
                except Exception as exc:
                    name = getattr(record, "name", getattr(record, "path", "<unknown>"))
                    logger.warning("Skipping malformed OrbitLab frame '%s': %s", name, exc)
        finally:
            restore()

    def stream_frames(self) -> Iterator[FramePacket]:
        """Stream normalized FramePackets one at a time via AICubeImageLoader."""
        return self._iter_records(self._validate_loader_bands())
