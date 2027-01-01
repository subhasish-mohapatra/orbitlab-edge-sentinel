"""Unit tests for Layer 3 ONNX Runtime tiled segmentation engine."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.onnx_engine import OnnxFloodEngine, compute_file_sha256
from src.schemas import (
    FramePacket,
    GatekeeperConfig,
    InferenceConfig,
    InferenceResult,
    InputConfig,
    PipelineConfig,
    RuntimeConfig,
    WatchdogConfig,
)


def _make_config(
    model_path: Path | str,
    *,
    tile_size: int = 256,
    max_memory_mb: int = 2048,
    use_gpu: bool = True,
    flood_prob_threshold: float = 0.5,
) -> PipelineConfig:
    """Build a PipelineConfig for ONNX engine unit tests."""
    return PipelineConfig(
        runtime=RuntimeConfig("local", 1080.0, tile_size, max_memory_mb),
        input=InputConfig(("blue", "green", "red", "nir"), "data/sample", "results"),
        gatekeeper=GatekeeperConfig(25.0, 0.85, 0.85),
        inference=InferenceConfig(
            str(model_path), "", use_gpu, flood_prob_threshold, 0.05
        ),
        watchdog=WatchdogConfig(True, 0.02),
    )


def _make_frame(image_chw: np.ndarray) -> FramePacket:
    """Wrap a normalized (C, H, W) array in a FramePacket."""
    return FramePacket(
        frame_id="frame_682",
        aoi_name="test_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=image_chw,
        band_names=("blue", "green", "red", "nir"),
        bbox=(89.0, 24.0, 89.2, 24.2),
        raw_bytes=int(image_chw.nbytes),
        cloud_meta_pct=5.0,
    )


class _MockSession:
    """Mock onnxruntime.InferenceSession tracking batch=1 tile calls."""

    def __init__(self, fn: Any, providers: list[str] | None = None) -> None:
        self._fn = fn
        self._providers = providers or ["CPUExecutionProvider"]
        self.calls: list[tuple[int, ...]] = []
        self.padded_edge_checks: list[bool] = []

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="image")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="probs")]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        assert output_names == ["probs"]
        batch = input_feed["image"]
        self.calls.append(tuple(batch.shape))
        assert batch.shape[0] == 1
        assert batch.dtype == np.float32
        assert batch.flags["C_CONTIGUOUS"]
        return [self._fn(batch)]


def _dummy_onnx(tmp_path: Path, payload: bytes = b"dummy-onnx-graph") -> Path:
    """Create a dummy .onnx file for engine initialization."""
    path = tmp_path / "flood.onnx"
    path.write_bytes(payload)
    return path


@pytest.mark.parametrize("bad_ext", [".pt", ".pth", ".pkl", ".pickle"])
def test_zero_pickle_guard_and_missing_onnx(tmp_path: Path, bad_ext: str) -> None:
    """Non-.onnx paths raise ValueError and missing .onnx raises FileNotFoundError."""
    bad_file = tmp_path / f"weights{bad_ext}"
    bad_file.write_bytes(b"pickle-bytes")
    with pytest.raises(ValueError, match="\\.onnx"):
        OnnxFloodEngine(_make_config(bad_file), session=_MockSession(lambda x: x[:, :1]))

    missing_onnx = tmp_path / "missing.onnx"
    with pytest.raises(FileNotFoundError):
        OnnxFloodEngine(_make_config(missing_onnx), session=_MockSession(lambda x: x[:, :1]))


def test_compute_file_sha256_and_large_model_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """SHA-256 streams multi-chunk files accurately and warns above 15 MB."""
    payload = b"orbital-flood-unet-" * 10000  # > 128 KB (multiple 64 KB chunks)
    onnx_path = _dummy_onnx(tmp_path, payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert compute_file_sha256(onnx_path) == expected

    engine = OnnxFloodEngine(_make_config(onnx_path), session=_MockSession(lambda x: x[:, :1]))
    assert engine.model_sha256 == expected
    assert engine.model_path == onnx_path.resolve()

    large_path = tmp_path / "large.onnx"
    with large_path.open("wb") as handle:
        handle.seek(15 * 1024 * 1024 + 1024)
        handle.write(b"\x00")
    with caplog.at_level(logging.WARNING):
        OnnxFloodEngine(_make_config(large_path), session=_MockSession(lambda x: x[:, :1]))
    assert "15 MB" in caplog.text


def test_non_divisible_682_tiling_padding_and_stitching(tmp_path: Path) -> None:
    """4x682x682 with tile_size=256 runs 9 batch-1 tiles, pads edges, and stitches."""
    onnx_path = _dummy_onnx(tmp_path)
    # Encode normalized channel 0 values linearly in [0, 1] to verify exact alignment.
    band0 = np.linspace(0.0, 1.0, 682 * 682, dtype=np.float32).reshape(682, 682)
    image_chw = np.stack([band0, band0 * 0.5, band0 * 0.25, band0 * 0.1], axis=0)

    def _echo_channel0(batch: np.ndarray) -> np.ndarray:
        assert np.all(np.isfinite(batch))
        return batch[:, 0:1, :, :]

    session = _MockSession(_echo_channel0)
    engine = OnnxFloodEngine(_make_config(onnx_path, tile_size=256), session=session)
    result = engine.predict(_make_frame(image_chw))

    assert isinstance(result, InferenceResult)
    assert len(session.calls) == 9
    assert all(shape == (1, 4, 256, 256) for shape in session.calls)
    assert result.prob_map_hw.shape == (682, 682)
    assert result.prob_map_hw.dtype == np.float32
    assert np.allclose(result.prob_map_hw, band0)
    assert result.flood_fraction == pytest.approx(float(np.mean(band0 >= 0.5)))
    assert result.execution_provider == "CPUExecutionProvider"

    # Verify edge-padding replicates boundary pixels rather than inserting zeros.
    edge_frame = _make_frame(np.full((4, 3, 5), 0.75, dtype=np.float32))
    observed_batches: list[np.ndarray] = []
    edge_sess = _MockSession(lambda b: (observed_batches.append(b.copy()), b[:, 0:1])[1])
    edge_res = OnnxFloodEngine(_make_config(onnx_path, tile_size=8), session=edge_sess).predict(edge_frame)
    assert edge_res.prob_map_hw.shape == (3, 5)
    assert np.allclose(observed_batches[0], 0.75)

    with pytest.raises(FrozenInstanceError):
        result.flood_fraction = 0.0  # type: ignore[misc]


def test_supported_output_shapes_and_bad_shape_rejection(tmp_path: Path) -> None:
    """Handles (1,1,T,T), (1,T,T), and (1,C>=2,T,T) channel-1; rejects bad shapes."""
    onnx_path = _dummy_onnx(tmp_path)
    cfg = _make_config(onnx_path, tile_size=8)
    frame = _make_frame(np.full((4, 8, 8), 0.25, dtype=np.float32))

    res_3d = OnnxFloodEngine(
        cfg, session=_MockSession(lambda b: np.full((1, 8, 8), 0.7, dtype=np.float32))
    ).predict(frame)
    assert np.allclose(res_3d.prob_map_hw, 0.7)

    def _two_class(batch: np.ndarray) -> np.ndarray:
        out = np.zeros((1, 2, 8, 8), dtype=np.float32)
        out[:, 0] = 0.1  # background class
        out[:, 1] = 0.9  # flood class (index 1)
        return out

    res_2cls = OnnxFloodEngine(cfg, session=_MockSession(_two_class)).predict(frame)
    assert np.allclose(res_2cls.prob_map_hw, 0.9)
    assert res_2cls.flood_fraction == pytest.approx(1.0)

    bad_engine = OnnxFloodEngine(
        cfg, session=_MockSession(lambda b: np.zeros((2, 1, 8, 8), dtype=np.float32))
    )
    with pytest.raises(ValueError, match="Unexpected 4D ONNX output shape"):
        bad_engine.predict(frame)


def test_radiation_glitch_passthrough_untouched(tmp_path: Path) -> None:
    """NaN and out-of-range outputs pass through prob_map_hw untouched for Watchdog."""
    onnx_path = _dummy_onnx(tmp_path)
    cfg = _make_config(onnx_path, tile_size=4)
    frame = _make_frame(np.full((4, 4, 4), 0.3, dtype=np.float32))

    def _corrupted_tile(batch: np.ndarray) -> np.ndarray:
        out = np.full((1, 1, 4, 4), 0.2, dtype=np.float32)
        out[0, 0, 0, 0] = np.nan
        out[0, 0, 0, 1] = 1.7
        out[0, 0, 0, 2] = -0.3
        return out

    result = OnnxFloodEngine(cfg, session=_MockSession(_corrupted_tile)).predict(frame)
    assert np.isnan(result.prob_map_hw[0, 0])
    assert result.prob_map_hw[0, 1] == pytest.approx(1.7)
    assert result.prob_map_hw[0, 2] == pytest.approx(-0.3)
    assert result.flood_fraction == pytest.approx(1.0 / 16.0)


def test_execution_provider_cuda_limit_and_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selects CUDA with gpu_mem_limit when available, else falls back to CPU."""
    onnx_path = _dummy_onnx(tmp_path)
    recorded_calls: list[dict[str, Any]] = []

    class _FakeSession:
        def __init__(self, path: str, sess_options: Any, providers: list[Any]) -> None:
            recorded_calls.append(
                {"path": path, "options": sess_options, "providers": providers}
            )
            self._active = (
                ["CUDAExecutionProvider"]
                if isinstance(providers[0], tuple)
                else ["CPUExecutionProvider"]
            )

        def get_providers(self) -> list[str]:
            return self._active

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="x")]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="y")]

    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    cuda_engine = OnnxFloodEngine(_make_config(onnx_path, max_memory_mb=1024, use_gpu=True))
    assert cuda_engine.execution_provider == "CUDAExecutionProvider"
    assert recorded_calls[-1]["providers"] == [
        ("CUDAExecutionProvider", {"gpu_mem_limit": 1024 * 1024 * 1024}),
        "CPUExecutionProvider",
    ]
    assert recorded_calls[-1]["options"].enable_mem_pattern is True
    assert recorded_calls[-1]["options"].enable_cpu_mem_arena is True

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    fallback_engine = OnnxFloodEngine(_make_config(onnx_path, use_gpu=True))
    assert fallback_engine.execution_provider == "CPUExecutionProvider"
    assert recorded_calls[-1]["providers"] == ["CPUExecutionProvider"]

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    cpu_forced = OnnxFloodEngine(_make_config(onnx_path, use_gpu=False))
    assert cpu_forced.execution_provider == "CPUExecutionProvider"
    assert recorded_calls[-1]["providers"] == ["CPUExecutionProvider"]
