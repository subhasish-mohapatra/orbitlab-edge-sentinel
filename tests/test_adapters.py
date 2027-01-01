"""Unit tests for Layer 1 adapters (normalizer, local loader, OrbitLab loader)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.local_loader import LocalFrameAdapter
from src.adapters.normalizer import normalize_frame_chw
from src.adapters.orbitlab_loader import OrbitLabFrameAdapter
from src.schemas import (
    FramePacket,
    GatekeeperConfig,
    InferenceConfig,
    InputConfig,
    PipelineConfig,
    RuntimeConfig,
    WatchdogConfig,
)


def _make_test_config(local_data_dir: Path) -> PipelineConfig:
    """Build a valid PipelineConfig pointing at a temporary local_data_dir."""
    return PipelineConfig(
        runtime=RuntimeConfig(
            mode="local",
            wall_clock_budget_sec=120.0,
            tile_size=64,
            max_memory_mb=512,
        ),
        input=InputConfig(
            required_bands=("blue", "green", "red", "nir"),
            local_data_dir=str(local_data_dir),
            output_dir="results",
        ),
        gatekeeper=GatekeeperConfig(25.0, 0.85, 0.85),
        inference=InferenceConfig("models/flood.onnx", "", False, 0.5, 0.05),
        watchdog=WatchdogConfig(True, 0.02),
    )


@dataclass
class _MockImageRecord:
    """Lightweight stand-in for aicube_image_loader.ImageRecord."""

    path: str
    name: str
    aoi_name: str
    index: int
    total: int
    metadata: dict[str, Any] | None = None
    data: np.ndarray | None = None
    geo: dict[str, Any] | None = None


class _MockAICubeLoader:
    """Mock AICubeImageLoader exposing the streaming and metadata API."""

    def __init__(
        self,
        selected_bands: list[str],
        records: list[_MockImageRecord],
    ) -> None:
        self.selected_bands = list(selected_bands)
        self._records = list(records)

    def require_bands(self, required: list[str]) -> dict[str, int]:
        missing = [b for b in required if b not in self.selected_bands]
        if missing:
            raise ValueError(f"Missing required bands: {missing}")
        return {b: self.selected_bands.index(b) for b in required}

    def iter_images(self, load: bool = True) -> Any:
        assert load is True
        yield from self._records

    def get_capture_time(self, image_path: str) -> datetime | None:
        rec = self._find_record(image_path)
        raw = (rec.metadata or {}).get("capture_date")
        if not raw:
            return None
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))

    def get_bbox(self, image_path: str) -> tuple[float, float, float, float] | None:
        rec = self._find_record(image_path)
        bbox = (rec.metadata or {}).get("bbox")
        if not isinstance(bbox, dict):
            return None
        return (bbox["min_lng"], bbox["min_lat"], bbox["max_lng"], bbox["max_lat"])

    def get_cloud_coverage(self, image_path: str) -> int | None:
        rec = self._find_record(image_path)
        val = (rec.metadata or {}).get("max_cloud_coverage")
        return int(val) if val is not None else None

    def _find_record(self, image_path: str) -> _MockImageRecord:
        for rec in self._records:
            if rec.path == image_path:
                return rec
        raise KeyError(image_path)


def test_normalizer_sentinel2_scale_and_outlier_clipping() -> None:
    """Sentinel-2 uint16 bands normalize independently and clip extreme outliers."""
    ramp = np.linspace(0, 10000, num=100, dtype=np.uint16).reshape(10, 10)
    arr = np.stack([ramp, ramp * 2, ramp + 500, ramp], axis=0).astype(np.uint16)
    arr[0, 0, 0] = 65535  # single extreme sensor glitch in blue channel

    norm = normalize_frame_chw(arr)
    assert norm.dtype == np.float32
    assert norm.shape == (4, 10, 10)
    assert np.all(np.isfinite(norm))
    assert float(norm.min()) == pytest.approx(0.0)
    assert float(norm.max()) == pytest.approx(1.0)
    # Glitch pixel is clipped to 1.0, while median stays near 0.5 (not crushed to ~0).
    assert norm[0, 0, 0] == pytest.approx(1.0)
    assert 0.40 < float(np.median(norm[0])) < 0.60


def test_normalizer_constant_and_zero_channels_safe() -> None:
    """All-zero and constant channels produce 0.0 without NaN or Inf."""
    arr = np.zeros((4, 8, 8), dtype=np.float32)
    arr[1, :, :] = 4200.0
    arr[2] = np.arange(64, dtype=np.float32).reshape(8, 8)

    norm = normalize_frame_chw(arr)
    assert norm.dtype == np.float32
    assert np.all(np.isfinite(norm))
    assert np.array_equal(norm[0], np.zeros((8, 8), dtype=np.float32))
    assert np.array_equal(norm[1], np.zeros((8, 8), dtype=np.float32))
    assert float(norm[2].max()) == pytest.approx(1.0)


@pytest.mark.parametrize("bad_scalar", [np.nan, np.inf, -np.inf])
def test_normalizer_rejects_non_finite_and_bad_shape(bad_scalar: float) -> None:
    """Non-finite values and non-3D arrays raise ValueError."""
    arr = np.ones((4, 4, 4), dtype=np.float32)
    arr[1, 2, 3] = bad_scalar
    with pytest.raises(ValueError):
        normalize_frame_chw(arr)

    with pytest.raises(ValueError):
        normalize_frame_chw(np.ones((4, 4), dtype=np.float32))


def test_local_adapter_streams_sorted_npy_and_sidecar_metadata(tmp_path: Path) -> None:
    """LocalFrameAdapter yields frames one-by-one in sorted order with exact raw_bytes."""
    b_path = tmp_path / "frame_02.npy"
    a_path = tmp_path / "frame_01.npy"
    np.save(b_path, np.full((4, 6, 6), 200, dtype=np.uint16))
    np.save(a_path, np.arange(4 * 6 * 6, dtype=np.uint16).reshape(4, 6, 6))

    sidecar = {
        "aoi_name": "brahmaputra_basin",
        "capture_time_utc": "2027-01-01T01:23:45Z",
        "bbox": [89.1, 24.2, 89.3, 24.4],
        "cloud_meta_pct": 14.5,
    }
    a_path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")

    adapter = LocalFrameAdapter(_make_test_config(tmp_path))
    stream = adapter.stream_frames()
    first = next(stream)
    second = next(stream)
    with pytest.raises(StopIteration):
        next(stream)

    assert isinstance(first, FramePacket)
    assert first.frame_id == "frame_01"
    assert first.aoi_name == "brahmaputra_basin"
    assert first.capture_time_utc == "2027-01-01T01:23:45Z"
    assert first.bbox == (89.1, 24.2, 89.3, 24.4)
    assert first.cloud_meta_pct == pytest.approx(14.5)
    assert first.raw_bytes == a_path.stat().st_size
    assert first.image_chw.dtype == np.float32

    assert second.frame_id == "frame_02"
    assert second.aoi_name == "local_aoi"
    assert second.bbox is None
    assert second.cloud_meta_pct is None
    assert second.raw_bytes == b_path.stat().st_size
    assert np.all(second.image_chw == 0.0)


def test_local_adapter_error_handling(tmp_path: Path) -> None:
    """Wrong band count raises ValueError and missing directory raises FileNotFoundError."""
    bad_arr = np.ones((3, 8, 8), dtype=np.float32)
    np.save(tmp_path / "bad_bands.npy", bad_arr)
    adapter = LocalFrameAdapter(_make_test_config(tmp_path))
    with pytest.raises(ValueError, match="band count"):
        list(adapter.stream_frames())

    missing_cfg = _make_test_config(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError):
        LocalFrameAdapter(missing_cfg).stream_frames()


def test_local_adapter_lazy_tiff_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TIFF loading uses lazy rasterio import and surfaces ImportError when absent."""
    tif_path = tmp_path / "scene_01.tif"
    tif_path.write_bytes(b"fake-tiff-header")
    adapter = LocalFrameAdapter(_make_test_config(tmp_path))

    monkeypatch.setitem(sys.modules, "rasterio", None)
    with pytest.raises(ImportError, match="rasterio"):
        list(adapter.stream_frames())

    class _FakeDataset:
        def __enter__(self) -> _FakeDataset:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> np.ndarray:
            return np.arange(4 * 5 * 5, dtype=np.uint16).reshape(4, 5, 5)

    fake_rasterio = types.ModuleType("rasterio")
    fake_rasterio.open = lambda path: _FakeDataset()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rasterio", fake_rasterio)

    packets = list(adapter.stream_frames())
    assert len(packets) == 1
    assert packets[0].raw_bytes == tif_path.stat().st_size
    assert packets[0].image_chw.shape == (4, 5, 5)


def test_orbitlab_adapter_streams_reorders_bands_and_extracts_metadata(
    tmp_path: Path,
) -> None:
    """OrbitLabFrameAdapter maps nir->nir-2, reorders channels, and extracts metadata."""
    img_path = tmp_path / "aoi_alpha" / "img_0.tif"
    img_path.parent.mkdir(parents=True)
    img_path.write_bytes(b"simulated-geotiff-bytes")

    # Stored in order: [red, nir-2, green, blue] — intentionally shuffled vs config!
    red = np.linspace(10, 100, 16, dtype=np.float32).reshape(4, 4)
    nir = np.linspace(200, 400, 16, dtype=np.float32).reshape(4, 4)
    green = np.full((4, 4), 50.0, dtype=np.float32)  # constant -> 0.0
    blue = np.linspace(1000, 2000, 16, dtype=np.float32).reshape(4, 4)
    data_chw = np.stack([red, nir, green, blue], axis=0)

    record = _MockImageRecord(
        path=str(img_path),
        name="img_0",
        aoi_name="aoi_alpha",
        index=1,
        total=1,
        metadata={
            "capture_date": "2027-01-01T06:30:00Z",
            "bbox": {"min_lng": 10.0, "min_lat": 20.0, "max_lng": 10.5, "max_lat": 20.5},
            "max_cloud_coverage": 8,
            "bands_saved": ["red", "nir-2", "green", "blue"],
        },
        data=data_chw,
    )
    mock_loader = _MockAICubeLoader(["red", "nir-2", "green", "blue"], [record])
    adapter = OrbitLabFrameAdapter(_make_test_config(tmp_path), loader=mock_loader)

    packets = list(adapter.stream_frames())
    assert len(packets) == 1
    pkt = packets[0]
    assert pkt.frame_id == "img_0"
    assert pkt.aoi_name == "aoi_alpha"
    assert pkt.capture_time_utc == "2027-01-01T06:30:00Z"
    assert pkt.band_names == ("blue", "green", "red", "nir")
    assert pkt.bbox == (10.0, 20.0, 10.5, 20.5)
    assert pkt.raw_bytes == img_path.stat().st_size
    assert pkt.cloud_meta_pct == pytest.approx(8.0)
    # Channel 1 is green (constant -> all zeros); channels 0, 2, 3 are non-constant.
    assert np.all(pkt.image_chw[1] == 0.0)
    assert pkt.image_chw[0, 0, 0] == pytest.approx(0.0)
    assert pkt.image_chw[0, 3, 3] == pytest.approx(1.0)


def test_orbitlab_adapter_skips_malformed_frames_and_rejects_missing_config_bands(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Malformed frames are logged and skipped while healthy frames still stream."""
    valid_arr = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    nan_arr = valid_arr.copy()
    nan_arr[0, 0, 0] = np.nan

    records = [
        _MockImageRecord("/fake/aoi/img_0.tif", "img_0", "aoi", 1, 4, data=None),
        _MockImageRecord("/fake/aoi/img_1.tif", "img_1", "aoi", 2, 4, data=nan_arr),
        _MockImageRecord(
            "/fake/aoi/img_2.tif",
            "img_2",
            "aoi",
            3,
            4,
            metadata={"bands_saved": ["blue", "green", "red"]},
            data=valid_arr,
        ),
        _MockImageRecord(
            "/fake/aoi/img_3.tif",
            "img_3",
            "aoi",
            4,
            4,
            metadata={"capture_date": "2027-01-01T12:00:00Z"},
            data=valid_arr,
        ),
    ]
    loader = _MockAICubeLoader(["blue", "green", "red", "nir-2"], records)
    adapter = OrbitLabFrameAdapter(_make_test_config(tmp_path), loader=loader)

    with caplog.at_level(logging.WARNING):
        packets = list(adapter.stream_frames())

    assert len(packets) == 1
    assert packets[0].frame_id == "img_3"
    assert packets[0].raw_bytes == valid_arr.nbytes
    assert "img_0" in caplog.text
    assert "img_1" in caplog.text
    assert "img_2" in caplog.text

    bad_loader = _MockAICubeLoader(["blue", "green", "red"], [])
    with pytest.raises(ValueError, match="nir"):
        OrbitLabFrameAdapter(_make_test_config(tmp_path), loader=bad_loader).stream_frames()


def test_orbitlab_adapter_maps_sentinel2_band_names(tmp_path: Path) -> None:
    """Sentinel-2 band names (B02, B03, B04, B08) map cleanly to config bands."""
    arr = np.arange(4 * 4 * 4, dtype=np.uint16).reshape(4, 4, 4)
    record = _MockImageRecord(
        path="/fake/aoi_s2/img_0.tif",
        name="img_0",
        aoi_name="aoi_s2",
        index=1,
        total=1,
        metadata={"capture_date": "2027-01-01T08:00:00Z"},
        data=arr,
    )
    loader = _MockAICubeLoader(["B02", "B03", "B04", "B08"], [record])
    packets = list(OrbitLabFrameAdapter(_make_test_config(tmp_path), loader=loader).stream_frames())
    assert len(packets) == 1
    assert packets[0].band_names == ("blue", "green", "red", "nir")
    assert packets[0].image_chw.shape == (4, 4, 4)
