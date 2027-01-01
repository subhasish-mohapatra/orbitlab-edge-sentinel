"""Unit tests for Layer 4 integrity watchdog and SEU temporal redundancy."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.onnx_engine import compute_file_sha256
from src.schemas import (
    FramePacket,
    GatekeeperConfig,
    InferenceConfig,
    InferenceResult,
    InputConfig,
    PipelineConfig,
    RuntimeConfig,
    WatchdogConfig,
    WatchdogVerdict,
)
from src.watchdog.integrity_guard import IntegrityWatchdog


def _make_config(
    model_path: Path,
    *,
    expected_sha256: str = "",
    alert_threshold: float = 0.05,
    enable_double_check: bool = True,
    max_double_check_diff: float = 0.02,
) -> PipelineConfig:
    """Build a PipelineConfig for Watchdog unit tests."""
    return PipelineConfig(
        runtime=RuntimeConfig("local", 1080.0, 256, 2048),
        input=InputConfig(("blue", "green", "red", "nir"), "data/sample", "results"),
        gatekeeper=GatekeeperConfig(25.0, 0.85, 0.85),
        inference=InferenceConfig(
            str(model_path), expected_sha256, False, 0.5, alert_threshold
        ),
        watchdog=WatchdogConfig(enable_double_check, max_double_check_diff),
    )


def _make_frame(frame_id: str = "frame_0", hw: tuple[int, int] = (8, 8)) -> FramePacket:
    """Create a valid normalized FramePacket."""
    arr = np.full((4, hw[0], hw[1]), 0.3, dtype=np.float32)
    return FramePacket(
        frame_id=frame_id,
        aoi_name="test_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=arr,
        band_names=("blue", "green", "red", "nir"),
        bbox=(89.0, 24.0, 89.2, 24.2),
        raw_bytes=int(arr.nbytes),
        cloud_meta_pct=5.0,
    )


def _make_inference(
    prob_map_hw: np.ndarray,
    model_sha256: str,
    *,
    frame_id: str = "frame_0",
    flood_fraction: float | None = None,
) -> InferenceResult:
    """Create an InferenceResult wrapping prob_map_hw."""
    frac = (
        float(np.mean(prob_map_hw >= 0.5))
        if flood_fraction is None
        else flood_fraction
    )
    return InferenceResult(
        frame_id=frame_id,
        prob_map_hw=prob_map_hw,
        flood_fraction=frac,
        latency_ms=12.3,
        execution_provider="CPUExecutionProvider",
        model_sha256=model_sha256,
    )


def _write_model(tmp_path: Path, data: bytes = b"valid-onnx-model-v1") -> tuple[Path, str]:
    """Write a dummy model file and return (path, sha256)."""
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    return path, compute_file_sha256(path)


def test_clean_non_alert_frame_passes_without_rerun(tmp_path: Path) -> None:
    """Non-alert frames pass checksum and sanity checks without invoking rerun_fn."""
    model_path, sha = _write_model(tmp_path)
    cfg = _make_config(model_path, expected_sha256=sha)
    frame = _make_frame()
    inf = _make_inference(np.full((8, 8), 0.1, dtype=np.float32), sha, flood_fraction=0.01)

    called = False

    def _never_called(_: FramePacket) -> InferenceResult:
        nonlocal called
        called = True
        return inf

    verdict = IntegrityWatchdog(cfg).verify(frame, inf, model_path, rerun_fn=_never_called)
    assert isinstance(verdict, WatchdogVerdict)
    assert verdict.passed is True
    assert verdict.weight_checksum_ok is True
    assert verdict.output_sanity_ok is True
    assert verdict.double_check_ran is False
    assert verdict.double_check_max_diff is None
    assert verdict.failure_reason is None
    assert called is False

    with pytest.raises(FrozenInstanceError):
        verdict.passed = False  # type: ignore[misc]


def test_clean_alert_frame_triggers_single_rerun_and_passes(tmp_path: Path) -> None:
    """Alert frame invokes rerun_fn once and passes when max_diff <= tolerance."""
    model_path, sha = _write_model(tmp_path)
    cfg = _make_config(model_path, expected_sha256=sha, max_double_check_diff=0.02)
    frame = _make_frame()
    first_map = np.full((8, 8), 0.8, dtype=np.float32)
    second_map = np.full((8, 8), 0.81, dtype=np.float32)
    inf = _make_inference(first_map, sha, flood_fraction=0.50)

    calls: list[str] = []

    def _rerun(pkt: FramePacket) -> InferenceResult:
        calls.append(pkt.frame_id)
        return _make_inference(second_map, sha, flood_fraction=0.50)

    verdict = IntegrityWatchdog(cfg).verify(frame, inf, model_path, rerun_fn=_rerun)
    assert calls == ["frame_0"]
    assert verdict.passed is True
    assert verdict.weight_checksum_ok is True
    assert verdict.output_sanity_ok is True
    assert verdict.double_check_ran is True
    assert verdict.double_check_max_diff == pytest.approx(0.01, abs=1e-6)
    assert verdict.failure_reason is None


def test_mid_gpu_bit_flip_caught_by_double_check_divergence(tmp_path: Path) -> None:
    """Divergence exceeding max_double_check_diff fails with clear reason."""
    model_path, sha = _write_model(tmp_path)
    cfg = _make_config(model_path, max_double_check_diff=0.02)
    frame = _make_frame()
    inf = _make_inference(np.full((8, 8), 0.9, dtype=np.float32), sha, flood_fraction=0.80)

    flipped = np.full((8, 8), 0.9, dtype=np.float32)
    flipped[3, 4] = 0.25  # simulated mid-GPU SEU bit flip
    verdict = IntegrityWatchdog(cfg).verify(
        frame, inf, model_path, rerun_fn=lambda _: _make_inference(flipped, sha)
    )

    assert verdict.passed is False
    assert verdict.weight_checksum_ok is True
    assert verdict.output_sanity_ok is True
    assert verdict.double_check_ran is True
    assert verdict.double_check_max_diff == pytest.approx(0.65, abs=1e-6)
    assert verdict.failure_reason == "double_check_divergence_exceeded"


def test_second_pass_nan_fails_double_check_sanity(tmp_path: Path) -> None:
    """NaN produced on second inference pass fails with double_check_output_invalid."""
    model_path, sha = _write_model(tmp_path)
    cfg = _make_config(model_path)
    frame = _make_frame()
    inf = _make_inference(np.full((8, 8), 0.9, dtype=np.float32), sha, flood_fraction=0.90)

    bad_second = np.full((8, 8), 0.9, dtype=np.float32)
    bad_second[1, 1] = np.nan
    verdict = IntegrityWatchdog(cfg).verify(
        frame,
        inf,
        model_path,
        rerun_fn=lambda _: _make_inference(bad_second, sha, flood_fraction=0.88),
    )

    assert verdict.passed is False
    assert verdict.weight_checksum_ok is True
    assert verdict.output_sanity_ok is False
    assert verdict.double_check_ran is True
    assert verdict.double_check_max_diff is None
    assert verdict.failure_reason == "double_check_output_invalid"


@pytest.mark.parametrize(
    ("bad_map", "expected_reason"),
    [
        (np.array([[np.nan]], dtype=np.float32), "output_shape_mismatch"),
        (np.full((8, 8), np.nan, dtype=np.float32), "output_non_finite_or_out_of_range"),
        (np.full((8, 8), np.inf, dtype=np.float32), "output_non_finite_or_out_of_range"),
        (np.full((8, 8), 1.5, dtype=np.float32), "output_non_finite_or_out_of_range"),
        (np.full((8, 8), -0.1, dtype=np.float32), "output_non_finite_or_out_of_range"),
    ],
)
def test_corrupted_first_pass_outputs_rejected_before_double_check(
    tmp_path: Path, bad_map: np.ndarray, expected_reason: str
) -> None:
    """Wrong shape, NaN, Inf, or out-of-range first-pass outputs abort before rerun."""
    model_path, sha = _write_model(tmp_path)
    cfg = _make_config(model_path)
    frame = _make_frame()
    inf = _make_inference(bad_map, sha, flood_fraction=0.75)

    rerun_called = False

    def _rerun(_: FramePacket) -> InferenceResult:
        nonlocal rerun_called
        rerun_called = True
        return inf

    verdict = IntegrityWatchdog(cfg).verify(frame, inf, model_path, rerun_fn=_rerun)
    assert verdict.passed is False
    assert verdict.weight_checksum_ok is True
    assert verdict.output_sanity_ok is False
    assert verdict.double_check_ran is False
    assert verdict.failure_reason == expected_reason
    assert rerun_called is False


def test_weight_checksum_tampering_and_unreadable_file(tmp_path: Path) -> None:
    """Modified disk weights, expected_sha256 mismatch, and missing model fail."""
    model_path, original_sha = _write_model(tmp_path)
    frame = _make_frame()
    inf = _make_inference(np.full((8, 8), 0.1, dtype=np.float32), original_sha)

    # 1) expected_sha256 mismatch
    bad_expected_cfg = _make_config(model_path, expected_sha256="0" * 64)
    v1 = IntegrityWatchdog(bad_expected_cfg).verify(frame, inf, model_path)
    assert v1.passed is False
    assert v1.weight_checksum_ok is False
    assert v1.failure_reason == "model_checksum_mismatch"

    # 2) On-disk bit flip after inference.model_sha256 was recorded
    model_path.write_bytes(b"corrupted-onnx-weights")
    v2 = IntegrityWatchdog(_make_config(model_path)).verify(frame, inf, model_path)
    assert v2.passed is False
    assert v2.weight_checksum_ok is False
    assert v2.failure_reason == "model_checksum_mismatch"

    # 3) Missing / unreadable model file
    missing_path = tmp_path / "gone.onnx"
    v3 = IntegrityWatchdog(_make_config(model_path)).verify(frame, inf, missing_path)
    assert v3.passed is False
    assert v3.weight_checksum_ok is False
    assert v3.failure_reason == "model_file_unreadable"


def test_missing_rerun_and_frame_id_mismatch_raise_value_error(tmp_path: Path) -> None:
    """Missing rerun_fn on alert and mismatched frame_id raise ValueError."""
    model_path, sha = _write_model(tmp_path)
    cfg = _make_config(model_path)
    frame = _make_frame(frame_id="frame_0")
    alert_inf = _make_inference(
        np.full((8, 8), 0.8, dtype=np.float32), sha, frame_id="frame_0", flood_fraction=0.5
    )

    with pytest.raises(ValueError, match="rerun_fn"):
        IntegrityWatchdog(cfg).verify(frame, alert_inf, model_path, rerun_fn=None)

    wrong_id_inf = _make_inference(
        np.full((8, 8), 0.1, dtype=np.float32), sha, frame_id="frame_999"
    )
    with pytest.raises(ValueError, match="frame_id"):
        IntegrityWatchdog(cfg).verify(frame, wrong_id_inf, model_path)
