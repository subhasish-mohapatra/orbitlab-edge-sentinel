"""Unit tests for Layer 2 CPU quality gatekeeper."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gatekeeper.quality_filter import (
    FrameGatekeeper,
    _compute_bright_pixel_fraction,
    _compute_sharpness_laplacian,
)
from src.schemas import (
    FramePacket,
    GatekeeperConfig,
    GatekeeperResult,
    InferenceConfig,
    InputConfig,
    PipelineConfig,
    RuntimeConfig,
    WatchdogConfig,
)


def _make_config(
    *,
    min_sharpness: float = 25.0,
    max_cloud: float = 0.85,
    max_bright: float = 0.85,
    bands: tuple[str, ...] = ("blue", "green", "red", "nir"),
) -> PipelineConfig:
    """Create a PipelineConfig with tunable gatekeeper thresholds."""
    return PipelineConfig(
        runtime=RuntimeConfig("local", 1080.0, 256, 2048),
        input=InputConfig(bands, "data/sample", "results"),
        gatekeeper=GatekeeperConfig(min_sharpness, max_cloud, max_bright),
        inference=InferenceConfig("models/flood.onnx", "", False, 0.5, 0.05),
        watchdog=WatchdogConfig(True, 0.02),
    )


def _make_frame(
    image_chw: np.ndarray,
    *,
    band_names: tuple[str, ...] = ("blue", "green", "red", "nir"),
    cloud_meta_pct: float | None = None,
) -> FramePacket:
    """Create a FramePacket for gatekeeper evaluation."""
    return FramePacket(
        frame_id="test_frame_0",
        aoi_name="test_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=image_chw,
        band_names=band_names,
        bbox=(89.0, 24.0, 89.2, 24.2),
        raw_bytes=int(image_chw.nbytes),
        cloud_meta_pct=cloud_meta_pct,
    )


def _textured_frame(height: int = 32, width: int = 32, low: float = 0.1, high: float = 0.5) -> np.ndarray:
    """Build a dark, crisp 2x2-block checkerboard-textured 4-band frame."""
    yy, xx = np.indices((height, width))
    pattern = np.where(((yy // 2) + (xx // 2)) % 2 == 0, low, high).astype(np.float32)
    return np.stack([pattern, pattern, pattern, np.full_like(pattern, 0.9)], axis=0)


def test_sharp_textured_dark_frame_passes() -> None:
    """Sharp textured RGB with dark pixels passes even when NIR is bright."""
    arr = _textured_frame()
    gatekeeper = FrameGatekeeper(_make_config())
    result = gatekeeper.evaluate(_make_frame(arr, cloud_meta_pct=15.0))

    assert isinstance(result, GatekeeperResult)
    assert result.passed is True
    assert result.reject_reason is None
    assert result.sharpness_score > 1000.0
    assert result.cloud_fraction == pytest.approx(0.15)

    with pytest.raises(FrozenInstanceError):
        result.passed = False  # type: ignore[misc]


def test_motion_blurred_frame_rejected() -> None:
    """Heavily smoothed low-contrast gradient frame is rejected for blur."""
    xx = np.linspace(0.1, 0.3, 32, dtype=np.float32)
    yy = np.linspace(0.1, 0.3, 32, dtype=np.float32)
    smooth = (yy[:, None] + xx[None, :]) * 0.5
    arr = np.repeat(smooth[None, :, :], 4, axis=0)

    result = FrameGatekeeper(_make_config()).evaluate(_make_frame(arr))
    assert result.passed is False
    assert result.reject_reason == "motion_blur_or_flat_frame"
    assert result.sharpness_score < 25.0


def test_flat_zero_and_solid_cloud_frames_rejected() -> None:
    """Uniform all-zero and all-one frames have zero sharpness and are rejected."""
    gatekeeper = FrameGatekeeper(_make_config())

    zero_res = gatekeeper.evaluate(_make_frame(np.zeros((4, 16, 16), dtype=np.float32)))
    assert zero_res.passed is False
    assert zero_res.sharpness_score == pytest.approx(0.0)
    assert zero_res.cloud_fraction == pytest.approx(0.0)
    assert zero_res.reject_reason == "motion_blur_or_flat_frame"

    one_res = gatekeeper.evaluate(_make_frame(np.ones((4, 16, 16), dtype=np.float32)))
    assert one_res.passed is False
    assert one_res.sharpness_score == pytest.approx(0.0)
    assert one_res.cloud_fraction == pytest.approx(1.0)
    assert one_res.reject_reason == "bright_cloud_fraction_exceeded"


def test_bright_cloud_fraction_exceeded_even_when_sharp() -> None:
    """Frame with >85% bright RGB pixels (>=0.80) is rejected despite sharp edges."""
    arr = _textured_frame(32, 32, low=0.82, high=0.98)
    arr[:3, :3, :] = 0.1  # 3/32 rows dark -> 29/32 = 90.625% bright
    result = FrameGatekeeper(_make_config()).evaluate(_make_frame(arr))

    assert result.sharpness_score > 25.0
    assert result.cloud_fraction == pytest.approx(29.0 / 32.0)
    assert result.passed is False
    assert result.reject_reason == "bright_cloud_fraction_exceeded"


def test_cloud_metadata_exceeded_rejects_sharp_dark_frame() -> None:
    """Metadata cloud_meta_pct=92.0 rejects frame even when pixels are sharp and dark."""
    arr = _textured_frame()
    result = FrameGatekeeper(_make_config()).evaluate(
        _make_frame(arr, cloud_meta_pct=92.0)
    )

    assert result.passed is False
    assert result.reject_reason == "cloud_metadata_exceeded"
    assert result.cloud_fraction == pytest.approx(0.92)
    assert result.sharpness_score > 25.0


def test_tiny_frame_and_non_rgb_band_fallback() -> None:
    """Frames <3x3 do not crash, 3x3 works, and non-RGB bands fall back cleanly."""
    gatekeeper = FrameGatekeeper(_make_config())

    tiny_2x2 = np.ones((4, 2, 2), dtype=np.float32) * 0.2
    tiny_res = gatekeeper.evaluate(_make_frame(tiny_2x2))
    assert tiny_res.sharpness_score == pytest.approx(0.0)
    assert tiny_res.passed is False
    assert tiny_res.reject_reason == "motion_blur_or_flat_frame"

    tiny_1x5 = np.ones((4, 1, 5), dtype=np.float32) * 0.2
    assert _compute_sharpness_laplacian(tiny_1x5, ("blue", "green", "red", "nir")) == 0.0

    exact_3x3 = _textured_frame(3, 3)
    res_3x3 = gatekeeper.evaluate(_make_frame(exact_3x3))
    assert res_3x3.sharpness_score == pytest.approx(0.0)

    non_rgb_bands = ("b01", "b02", "b03", "b04")
    non_rgb_arr = _textured_frame(16, 16, low=0.1, high=0.5)
    non_rgb_arr[3] = 0.2  # keep 4th band below 0.80 so all-band bright check stays 0.0
    non_rgb_cfg = _make_config(bands=non_rgb_bands)
    non_rgb_res = FrameGatekeeper(non_rgb_cfg).evaluate(
        _make_frame(non_rgb_arr, band_names=non_rgb_bands)
    )
    assert non_rgb_res.passed is True
    assert non_rgb_res.sharpness_score > 25.0
    assert _compute_bright_pixel_fraction(
        np.full((4, 4, 4), 0.85, dtype=np.float32), non_rgb_bands
    ) == pytest.approx(1.0)


def test_gatekeeper_respects_config_thresholds_and_validates_inputs() -> None:
    """Thresholds come strictly from config and invalid inputs raise ValueError."""
    arr = _textured_frame(16, 16, low=0.1, high=0.2)
    assert FrameGatekeeper(_make_config(min_sharpness=25.0)).evaluate(_make_frame(arr)).passed is True
    strict_cfg = _make_config(min_sharpness=20000.0)
    res = FrameGatekeeper(strict_cfg).evaluate(_make_frame(arr))
    assert res.passed is False
    assert res.reject_reason == "motion_blur_or_flat_frame"

    with pytest.raises(ValueError):
        FrameGatekeeper("not_a_config")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FrameGatekeeper(_make_config()).evaluate("not_a_frame")  # type: ignore[arg-type]
