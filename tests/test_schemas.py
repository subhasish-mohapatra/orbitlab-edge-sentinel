"""Unit tests for config loading and immutable layer contract schemas."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.schemas import (
    CheckpointEntry,
    FramePacket,
    GatekeeperResult,
    InferenceResult,
    PipelineConfig,
    WatchdogVerdict,
    load_config,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "pipeline.yaml"


def _base_config_dict() -> dict[str, dict[str, Any]]:
    """Return a fresh valid config dictionary matching pipeline.yaml."""
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def _write_yaml(tmp_path: Path, payload: Any, name: str = "pipeline.yaml") -> Path:
    """Serialize payload to a temporary YAML file and return its path."""
    path = tmp_path / name
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _make_frame_packet(
    *,
    image_chw: np.ndarray | None = None,
    band_names: tuple[str, ...] = ("blue", "green", "red", "nir"),
    bbox: tuple[float, float, float, float] | None = (-122.5, 37.5, -122.4, 37.6),
    raw_bytes: int = 4096,
    cloud_meta_pct: float | None = 12.5,
) -> FramePacket:
    """Construct a valid FramePacket with optional overrides for tests."""
    arr = (
        np.ones((4, 16, 16), dtype=np.float32)
        if image_chw is None
        else image_chw
    )
    return FramePacket(
        frame_id="img_0",
        aoi_name="delta_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=arr,
        band_names=band_names,
        bbox=bbox,
        raw_bytes=raw_bytes,
        cloud_meta_pct=cloud_meta_pct,
    )


def test_load_default_pipeline_config() -> None:
    """Default config/pipeline.yaml loads cleanly into frozen PipelineConfig."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.runtime.mode in {"orbitlab", "local"}
    assert cfg.runtime.wall_clock_budget_sec == 1080.0
    assert cfg.runtime.tile_size == 256
    assert cfg.runtime.max_memory_mb == 2048
    assert cfg.input.required_bands == ("blue", "green", "red", "nir")
    assert cfg.input.local_data_dir == "data/sample"
    assert cfg.input.output_dir == "results"
    assert cfg.gatekeeper.min_sharpness_laplacian == 25.0
    assert cfg.gatekeeper.max_cloud_fraction == 0.85
    assert cfg.gatekeeper.max_bright_pixel_fraction == 0.85
    assert cfg.inference.model_path == "models/flood_unet_mobilenet.onnx"
    assert cfg.inference.expected_sha256 == ""
    assert cfg.inference.use_gpu is True
    assert cfg.inference.flood_prob_threshold == 0.5
    assert cfg.inference.alert_area_fraction_threshold == 0.05
    assert cfg.watchdog.enable_double_check_on_alert is True
    assert cfg.watchdog.max_double_check_diff == 0.02

    with pytest.raises(FrozenInstanceError):
        cfg.runtime.tile_size = 512  # type: ignore[misc]


def test_load_config_accepts_local_mode(tmp_path: Path) -> None:
    """Both 'orbitlab' and 'local' runtime modes are accepted."""
    data = _base_config_dict()
    data["runtime"]["mode"] = "local"
    cfg = load_config(_write_yaml(tmp_path, data))
    assert cfg.runtime.mode == "local"


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("runtime", "mode", "cloud"),
        ("runtime", "wall_clock_budget_sec", 0),
        ("runtime", "wall_clock_budget_sec", -5.0),
        ("runtime", "wall_clock_budget_sec", float("nan")),
        ("runtime", "tile_size", 0),
        ("runtime", "tile_size", -256),
        ("runtime", "tile_size", 256.5),
        ("runtime", "tile_size", True),
        ("runtime", "max_memory_mb", -1),
        ("runtime", "max_memory_mb", 0),
        ("input", "required_bands", []),
        ("input", "required_bands", ["blue", "blue"]),
        ("input", "required_bands", "blue"),
        ("input", "local_data_dir", ""),
        ("input", "output_dir", "   "),
        ("gatekeeper", "min_sharpness_laplacian", -0.1),
        ("gatekeeper", "min_sharpness_laplacian", float("inf")),
        ("gatekeeper", "max_cloud_fraction", -0.01),
        ("gatekeeper", "max_cloud_fraction", 1.01),
        ("gatekeeper", "max_bright_pixel_fraction", -0.5),
        ("gatekeeper", "max_bright_pixel_fraction", 1.5),
        ("inference", "model_path", ""),
        ("inference", "use_gpu", "true"),
        ("inference", "flood_prob_threshold", -0.1),
        ("inference", "flood_prob_threshold", 1.1),
        ("inference", "alert_area_fraction_threshold", -0.05),
        ("inference", "alert_area_fraction_threshold", 1.2),
        ("watchdog", "enable_double_check_on_alert", 1),
        ("watchdog", "max_double_check_diff", -0.01),
        ("watchdog", "max_double_check_diff", 1.5),
    ],
)
def test_load_config_rejects_invalid_values(
    tmp_path: Path, section: str, key: str, bad_value: Any
) -> None:
    """Invalid, negative, or out-of-range config values raise ValueError."""
    data = _base_config_dict()
    data[section][key] = bad_value
    cfg_path = _write_yaml(tmp_path, data)
    with pytest.raises(ValueError):
        load_config(cfg_path)


def test_load_config_rejects_structural_errors(tmp_path: Path) -> None:
    """Missing files, bad YAML syntax, missing sections, and unknown keys fail."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("runtime: [unclosed", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_yaml)

    missing_sec = _base_config_dict()
    del missing_sec["watchdog"]
    with pytest.raises(ValueError):
        load_config(_write_yaml(tmp_path, missing_sec, "missing_sec.yaml"))

    extra_key = _base_config_dict()
    extra_key["watchdog"]["unexpected"] = 123
    with pytest.raises(ValueError):
        load_config(_write_yaml(tmp_path, extra_key, "extra_key.yaml"))


def test_valid_frame_packet_creation_and_immutability() -> None:
    """Valid 3D CHW arrays and optional None metadata create frozen FramePackets."""
    packet = _make_frame_packet()
    assert packet.frame_id == "img_0"
    assert packet.image_chw.shape == (4, 16, 16)
    assert packet.band_names == ("blue", "green", "red", "nir")

    minimal = _make_frame_packet(bbox=None, cloud_meta_pct=None)
    assert minimal.bbox is None
    assert minimal.cloud_meta_pct is None

    with pytest.raises(FrozenInstanceError):
        packet.frame_id = "img_1"  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_shape",
    [
        (16,),
        (16, 16),
        (1, 4, 16, 16),
        (4, 0, 16),
        (4, 16, 0),
    ],
)
def test_frame_packet_rejects_wrong_dimensions(bad_shape: tuple[int, ...]) -> None:
    """Non-3D or zero-sized image arrays are rejected."""
    arr = np.zeros(bad_shape, dtype=np.float32)
    with pytest.raises(ValueError):
        _make_frame_packet(image_chw=arr)


@pytest.mark.parametrize(
    ("channels", "bands"),
    [
        (3, ("blue", "green", "red", "nir")),
        (4, ("blue", "green", "red")),
        (4, ("blue", "green", "red", "red")),
    ],
)
def test_frame_packet_rejects_band_mismatch_or_duplicates(
    channels: int, bands: tuple[str, ...]
) -> None:
    """Mismatched channel counts or duplicate band names raise ValueError."""
    arr = np.ones((channels, 8, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        _make_frame_packet(image_chw=arr, band_names=bands)


@pytest.mark.parametrize("bad_scalar", [np.nan, np.inf, -np.inf])
def test_frame_packet_rejects_non_finite_pixels(bad_scalar: float) -> None:
    """Frames containing any NaN or +/-Inf pixel raise ValueError."""
    arr = np.ones((4, 8, 8), dtype=np.float32)
    arr[2, 3, 4] = bad_scalar
    with pytest.raises(ValueError):
        _make_frame_packet(image_chw=arr)


def test_frame_packet_rejects_bad_metadata_fields() -> None:
    """Invalid metadata values (raw_bytes, cloud_meta_pct, bbox) raise ValueError."""
    with pytest.raises(ValueError):
        _make_frame_packet(raw_bytes=-1)
    with pytest.raises(ValueError):
        _make_frame_packet(cloud_meta_pct=101.0)
    with pytest.raises(ValueError):
        _make_frame_packet(bbox=(0.0, 1.0, 2.0))  # type: ignore[arg-type]


def test_downstream_layer_contracts() -> None:
    """Gatekeeper, Inference, Watchdog, and Checkpoint contracts validate cleanly."""
    gate = GatekeeperResult("img_0", True, 42.0, 0.1, None)
    assert gate.passed is True

    corrupted_prob = np.array([[0.2, np.nan], [0.8, 1.2]], dtype=np.float32)
    inf = InferenceResult("img_0", corrupted_prob, 0.25, 14.5, "CPUExecutionProvider", "abc")
    assert inf.prob_map_hw.shape == (2, 2)

    verdict = WatchdogVerdict("img_0", False, True, False, False, None, "non_finite_output")
    assert verdict.output_sanity_ok is False

    ckpt = CheckpointEntry("img_0", "rejected", "2027-01-01T00:00:01Z", 0, 0.0, "")
    assert ckpt.output_bytes == 0

    with pytest.raises(ValueError):
        InferenceResult("img_0", np.zeros((1, 2, 2), dtype=np.float32), 0.1, 1.0, "CPU", "")
    with pytest.raises(ValueError):
        GatekeeperResult("img_0", False, -1.0, 0.5, "blur")
    with pytest.raises(ValueError):
        WatchdogVerdict("img_0", True, True, True, True, -0.01, None)
    with pytest.raises(ValueError):
        CheckpointEntry("img_0", "ok", "2027-01-01T00:00:01Z", -5, 1.0, "sha")
