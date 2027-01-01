"""Round 2 adversarial red-team regression suite (RT2-01..RT2-19 + Static Risk #2)."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.local_loader import LocalFrameAdapter
from src.adapters.normalizer import normalize_frame_chw_with_bounds
from src.adapters.orbitlab_loader import OrbitLabFrameAdapter
from src.gatekeeper.quality_filter import FrameGatekeeper
from src.inference.onnx_engine import OnnxFloodEngine, compute_file_sha256
from src.output.checkpointer import AtomicCheckpointer, atomic_write_json
from src.output.spectral_enrichment import compute_spectral_enrichment
from src.pipeline import EdgeSentinelPipeline
from src.schemas import (
    CheckpointEntry,
    EnrichmentConfig,
    FramePacket,
    GatekeeperConfig,
    InferenceConfig,
    InferenceResult,
    InputConfig,
    PipelineConfig,
    RuntimeConfig,
    WatchdogConfig,
    load_config,
)
from src.watchdog.integrity_guard import IntegrityWatchdog


def _make_config(
    data_dir: Path,
    output_dir: Path,
    model_path: Path,
    *,
    mode: str = "local",
    expected_sha256: str = "",
    wall_clock_budget_sec: float = 120.0,
    tile_size: int = 64,
    bands: tuple[str, ...] = ("blue", "green", "red", "nir"),
) -> PipelineConfig:
    return PipelineConfig(
        runtime=RuntimeConfig(mode, wall_clock_budget_sec, tile_size, 512),
        input=InputConfig(bands, str(data_dir), str(output_dir)),
        gatekeeper=GatekeeperConfig(25.0, 0.85, 0.85),
        inference=InferenceConfig(str(model_path), expected_sha256, False, 0.5, 0.05),
        watchdog=WatchdogConfig(True, 0.02),
        enrichment=EnrichmentConfig(enabled=True),
    )


def _sharp_flood_raw(height: int = 64, width: int = 64) -> np.ndarray:
    yy, xx = np.indices((height, width))
    blk = ((yy // 2) + (xx // 2)) % 2 == 0
    blue = np.where(blk, 500, 100)
    green = np.where((yy // 2) % 2 == 0, 500, 100)
    red = np.where((xx // 2) % 2 == 0, 500, 100)
    nir = np.where((yy // 4) % 2 == 0, 500, 100)
    return np.stack([blue, green, red, nir], axis=0).astype(np.uint16)


def _make_frame(
    arr: np.ndarray,
    *,
    frame_id: str = "r2_frame",
    band_names: tuple[str, ...] = ("blue", "green", "red", "nir"),
    cloud_meta_pct: float | None = None,
    bounds: tuple[tuple[float, float], ...] | None = None,
) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        aoi_name="r2_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=arr,
        band_names=band_names,
        bbox=(89.0, 24.0, 89.4, 24.4),
        raw_bytes=int(arr.nbytes),
        cloud_meta_pct=cloud_meta_pct,
        band_scale_bounds=bounds,
    )


class _DummySession:
    def __init__(self, prob: float = 0.9) -> None:
        self._prob = prob

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="output")]

    def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        _, _, h, w = feed["input"].shape
        return [np.full((1, 1, h, w), self._prob, dtype=np.float32)]


def _patch_ort(monkeypatch: pytest.MonkeyPatch, calls: list[Any], prob: float = 0.9) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    def _ctor(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return _DummySession(prob)

    monkeypatch.setattr(ort, "InferenceSession", _ctor)


# ---------------------------------------------------------------------------
# Pillar 1: Zero-TOCTOU Model Loading & Fail-Stop Integrity
# ---------------------------------------------------------------------------


def test_rt2_01_directory_model_path_fails_stop_watchdog_and_engine(tmp_path: Path) -> None:
    """RT2-01: Directory-replaced .onnx raises cleanly on load and fail-stops Watchdog."""
    dir_onnx = tmp_path / "dir_as_model.onnx"
    dir_onnx.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        compute_file_sha256(dir_onnx)
    with pytest.raises(ValueError, match="regular file"):
        OnnxFloodEngine(_make_config(tmp_path, tmp_path, dir_onnx))

    cfg = _make_config(tmp_path, tmp_path, dir_onnx)
    frame = _make_frame(np.full((4, 8, 8), 0.2, dtype=np.float32))
    inf = InferenceResult("r2_frame", np.full((8, 8), 0.1, dtype=np.float32), 0.0, 1.0, "CPU", "a" * 64)
    verdict = IntegrityWatchdog(cfg).verify(frame, inf, dir_onnx)
    assert verdict.passed is False
    assert verdict.weight_checksum_ok is False
    assert verdict.failure_reason == "model_file_unreadable"


def test_rt2_03_weight_corruption_abort_audit_trail_and_auto_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-03: weight_corruption_abort is logged in checkpoint.jsonl but excluded from skip set."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"good-weights-v1")
    good_sha = compute_file_sha256(model_path)
    data_dir.mkdir()
    np.save(data_dir / "innocent_01.npy", _sharp_flood_raw())

    calls: list[Any] = []
    _patch_ort(monkeypatch, calls, prob=0.9)
    cfg = _make_config(data_dir, out_dir, model_path, expected_sha256=good_sha)
    pipeline = EdgeSentinelPipeline(cfg)

    # Post-init tamper triggers Watchdog fail-stop on frame 1.
    model_path.write_bytes(b"tampered-weights")
    summary_abort = pipeline.run()
    assert summary_abort["aborted_weight_corruption"] is True
    assert summary_abort["alerts_emitted"] == 0

    lines = [json.loads(line) for line in (out_dir / "checkpoint.jsonl").read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["frame_id"] == "innocent_01"
    assert lines[0]["status"] == "weight_corruption_abort"
    assert AtomicCheckpointer(out_dir).load_completed_frame_ids() == set()

    # After valid weights are uplinked, innocent_01 processes automatically.
    model_path.write_bytes(b"good-weights-v1")
    summary_resume = EdgeSentinelPipeline(cfg).run()
    assert summary_resume["aborted_weight_corruption"] is False
    assert summary_resume["frames_skipped_checkpoint"] == 0
    assert summary_resume["frames_inferred"] == 1
    assert summary_resume["alerts_emitted"] == 1


def test_rt2_04_preload_sha_gate_blocks_ort_and_aborts_even_on_cloudy_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-04: Pre-load SHA mismatch blocks ORT session init and fail-stops 0-inferred pass."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    model_path = tmp_path / "bad.onnx"
    model_path.write_bytes(b"untrusted-onnx-payload")
    data_dir.mkdir()
    # All-cloudy frame: 0 frames would reach inference without pre-load gate.
    np.save(data_dir / "cloudy_01.npy", np.full((4, 32, 32), 10000, dtype=np.uint16))

    ort_calls: list[Any] = []
    _patch_ort(monkeypatch, ort_calls)
    cfg = _make_config(data_dir, out_dir, model_path, expected_sha256="f" * 64)

    engine = OnnxFloodEngine(cfg)
    assert engine.integrity_error == "model_checksum_mismatch"
    assert len(ort_calls) == 0
    with pytest.raises(RuntimeError, match="unverified model"):
        engine.predict(_make_frame(np.full((4, 8, 8), 0.2, dtype=np.float32)))

    summary = EdgeSentinelPipeline(cfg, engine=engine).run()
    assert summary["aborted_weight_corruption"] is True
    assert summary["alerts_emitted"] == 0
    assert summary["frames_inferred"] == 0
    assert (out_dir / "telemetry_summary.json").is_file()
    assert len(ort_calls) == 0


def test_rt2_04_bytes_load_zero_toctou_and_schema_sha_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-04: Engine passes in-memory bytes to ORT; schema rejects blank/non-hex SHA."""
    model_path = tmp_path / "valid.onnx"
    payload = b"exact-verified-bytes"
    model_path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()

    ort_calls: list[Any] = []
    _patch_ort(monkeypatch, ort_calls)
    cfg = _make_config(tmp_path, tmp_path, model_path, expected_sha256=sha)
    engine = OnnxFloodEngine(cfg)
    assert engine.integrity_error is None
    assert ort_calls[0][0][0] == payload

    for bad_sha in ("   ", "\n\t", "abc123", "z" * 64, "0x" + "a" * 62):
        with pytest.raises(ValueError, match="64-character hex"):
            InferenceConfig("models/flood.onnx", bad_sha, False, 0.5, 0.05)


def test_rt2_13_runtime_symlink_swap_caught_by_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-13: Keeping unresolved model_path lets Watchdog catch runtime symlink swaps."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    np.save(data_dir / "frame_01.npy", _sharp_flood_raw())

    weights_v1 = tmp_path / "v1.onnx"
    weights_v2 = tmp_path / "v2.onnx"
    weights_v1.write_bytes(b"trusted-model-v1")
    weights_v2.write_bytes(b"swapped-model-v2")
    symlink_path = tmp_path / "active.onnx"
    symlink_path.symlink_to(weights_v1)

    ort_calls: list[Any] = []
    _patch_ort(monkeypatch, ort_calls, prob=0.9)
    cfg = _make_config(data_dir, out_dir, symlink_path, expected_sha256="")
    engine = OnnxFloodEngine(cfg)
    assert engine.model_path == symlink_path

    # Swap symlink target on disk after engine init.
    symlink_path.unlink()
    symlink_path.symlink_to(weights_v2)

    summary = EdgeSentinelPipeline(cfg, engine=engine).run()
    assert summary["aborted_weight_corruption"] is True
    assert summary["alerts_emitted"] == 0


# ---------------------------------------------------------------------------
# Pillar 2: Crash-Safe POSIX Storage & O_NOFOLLOW Containment
# ---------------------------------------------------------------------------


def test_rt2_02_torn_write_prefix_newline_and_fsync_recovery(tmp_path: Path) -> None:
    """RT2-02: Partial tail without trailing newline never glues onto next checkpoint."""
    ckpt = AtomicCheckpointer(tmp_path)
    ckpt.append(CheckpointEntry("f1", "clean", "2027-01-01T00:00:01Z", 0, 1.0, "a" * 64))
    # Simulate power loss mid-line with NO trailing newline.
    with ckpt.path.open("ab") as handle:
        handle.write(b'{"frame_id":"f_torn","stat')

    ckpt.append(CheckpointEntry("f2", "alert", "2027-01-01T00:00:02Z", 512, 2.0, "a" * 64))
    completed = ckpt.load_completed_frame_ids()
    assert completed == {"f1", "f2"}


def test_rt2_12_checkpoint_and_local_loader_symlink_containment(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """RT2-12: O_NOFOLLOW rejects symlinked checkpoint; local_loader rejects escaping symlinks."""
    secret = tmp_path / "outside_secret.json"
    secret.write_text('{"frame_id":"pwned","status":"clean"}\n', encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "checkpoint.jsonl").symlink_to(secret)
    ckpt = AtomicCheckpointer(out_dir)

    with pytest.raises(OSError) as exc_info:
        ckpt.append(CheckpointEntry("f1", "clean", "2027-01-01T00:00:01Z", 0, 1.0, ""))
    assert exc_info.value.errno == errno.ELOOP
    with pytest.raises(OSError) as read_exc:
        ckpt.load_completed_frame_ids()
    assert read_exc.value.errno == errno.ELOOP

    # Symlink escaping local_data_dir is rejected; inside symlink and valid files pass.
    outside_npy = tmp_path / "outside.npy"
    np.save(outside_npy, _sharp_flood_raw(16, 16))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "01_escape.npy").symlink_to(outside_npy)
    np.save(data_dir / "02_local.npy", _sharp_flood_raw(16, 16))
    (data_dir / "02_local.json").symlink_to(secret)

    cfg = _make_config(data_dir, out_dir, tmp_path / "m.onnx")
    with caplog.at_level(logging.WARNING):
        pkts = list(LocalFrameAdapter(cfg).stream_frames())
    assert [p.frame_id for p in pkts] == ["02_local"]
    assert caplog.text.count("escaping local_data_dir") == 2


def test_rt2_14_directory_checkpoint_and_readonly_storage_propagates_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """RT2-14: Directory at checkpoint.jsonl fails with OSError; read-only output re-raises cleanly."""
    dir_out = tmp_path / "dir_ckpt"
    dir_out.mkdir()
    (dir_out / "checkpoint.jsonl").mkdir()
    ckpt = AtomicCheckpointer(dir_out)
    with pytest.raises(OSError):
        ckpt.load_completed_frame_ids()
    with pytest.raises(OSError):
        ckpt.append(CheckpointEntry("f1", "clean", "2027-01-01T00:00:01Z", 0, 1.0, ""))

    # Read-only output_dir during alert/checkpoint write re-raises OSError once cleanly.
    data_dir = tmp_path / "data"
    ro_out = tmp_path / "ro_out"
    model_path = tmp_path / "m.onnx"
    data_dir.mkdir()
    ro_out.mkdir()
    model_path.write_bytes(b"ro-test-onnx")
    np.save(data_dir / "f1.npy", _sharp_flood_raw())

    ort_calls: list[Any] = []
    _patch_ort(monkeypatch, ort_calls, prob=0.9)
    cfg = _make_config(data_dir, ro_out, model_path)
    pipeline = EdgeSentinelPipeline(cfg)

    os.chmod(ro_out, 0o555)
    try:
        with caplog.at_level(logging.ERROR):
            with pytest.raises(OSError):
                pipeline.run()
    finally:
        os.chmod(ro_out, 0o755)

    assert "Quarantining frame" not in caplog.text


# ---------------------------------------------------------------------------
# Pillar 3: Physics-Grounded Gatekeeper
# ---------------------------------------------------------------------------


def test_rt2_05_noise_and_dead_columns_cannot_bypass_blur_gatekeeper(
    tmp_path: Path,
) -> None:
    """RT2-05: 5px blurred scene + sigma=0.008 Gaussian noise or 2 dead columns is rejected."""
    cfg = _make_config(tmp_path, tmp_path, tmp_path / "m.onnx")
    gk = FrameGatekeeper(cfg)

    yy, xx = np.indices((256, 256), dtype=np.float32)
    landscape = np.stack([1000.0 + 200.0 * np.sin(yy / 12.0) * np.cos(xx / 15.0)] * 4, axis=0)
    padded = np.pad(landscape, ((0, 0), (2, 2), (0, 0)), mode="edge")
    blurred = sum(padded[:, i : i + 256, :] for i in range(5)) / 5.0
    blur_norm, bounds = normalize_frame_chw_with_bounds(blurred)

    rng = np.random.default_rng(42)
    noisy_blur = np.clip(
        blur_norm + rng.normal(0.0, 0.008, size=blur_norm.shape).astype(np.float32), 0.0, 1.0
    )
    dead_blur = blur_norm.copy()
    dead_blur[:, :, 40] = 0.0
    dead_blur[:, :, 120] = 1.0

    for label, arr in (("noisy_blur", noisy_blur), ("dead_cols_blur", dead_blur)):
        res = gk.evaluate(_make_frame(arr, frame_id=label, bounds=bounds))
        assert res.passed is False
        assert res.sharpness_score < 25.0
        assert res.reject_reason == "motion_blur_or_flat_frame"


def test_rt2_16_sentinel2_visible_band_aliases_caught_when_cloudy(tmp_path: Path) -> None:
    """RT2-16: B02/B03/B04 visible clouds are detected even when B08 (NIR) is dark."""
    s2_bands = ("B02", "B03", "B04", "B08")
    cfg = _make_config(tmp_path, tmp_path, tmp_path / "m.onnx", bands=s2_bands)
    arr = np.full((4, 32, 32), 0.92, dtype=np.float32)
    arr[3, :, :] = 0.20  # dark NIR should not mask overcast visible bands
    arr[:, :2, :2] = 0.10  # add edge so sharpness alone would pass

    res = FrameGatekeeper(cfg).evaluate(_make_frame(arr, band_names=s2_bands))
    assert res.passed is False
    assert res.cloud_fraction > 0.95
    assert res.reject_reason == "bright_cloud_fraction_exceeded"


# ---------------------------------------------------------------------------
# Pillar 4: Numerical Stability & Strict Schema Contracts
# ---------------------------------------------------------------------------


def test_rt2_11_normalizer_float64_extremes_and_float32_precision(tmp_path: Path) -> None:
    """RT2-11: Extreme float64 [-1e308, 1e308] and float32 [0, 3e38] normalize without NaN/Inf."""
    extreme_f64 = np.zeros((4, 16, 16), dtype=np.float64)
    extreme_f64[:, :8, :] = -1e308
    extreme_f64[:, 8:, :] = 1e308
    norm_f64, bounds_f64 = normalize_frame_chw_with_bounds(extreme_f64)
    assert norm_f64.dtype == np.float32
    assert np.all(np.isfinite(norm_f64))
    assert float(norm_f64.min()) == pytest.approx(0.0)
    assert float(norm_f64.max()) == pytest.approx(1.0)
    assert all(np.isfinite(lo) and np.isfinite(hi) for lo, hi in bounds_f64)

    extreme_f32 = np.zeros((4, 16, 16), dtype=np.float32)
    extreme_f32[:, 8:, :] = np.float32(3e38)
    norm_f32, _ = normalize_frame_chw_with_bounds(extreme_f32)
    assert np.all(np.isfinite(norm_f32))
    assert float(norm_f32.max()) == pytest.approx(1.0)


def test_rt2_17_spectral_enrichment_high_magnitude_bounds_float64(tmp_path: Path) -> None:
    """RT2-17: 1e40 scale bounds reconstruct cleanly in float64 without float32 Inf overflow."""
    raw = np.zeros((4, 16, 16), dtype=np.float64)
    raw[0] = 1e40
    raw[1, :8, :] = 2.0e40
    raw[1, 8:, :] = 0.5e40
    raw[2] = 0.8e40
    raw[3, :8, :] = 0.4e40
    raw[3, 8:, :] = 2.5e40
    norm, bounds = normalize_frame_chw_with_bounds(raw)
    prob = np.where(np.indices((16, 16))[0] < 8, 0.9, 0.1).astype(np.float32)

    res = compute_spectral_enrichment(_make_frame(norm, bounds=bounds), prob, 0.5)
    assert res["indices"]["ndwi"]["status"] == "ok"
    assert res["indices"]["ndwi"]["mean_in_flood"] == pytest.approx((2.0 - 0.4) / 2.4, abs=1e-3)
    assert res["indices"]["ndvi"]["status"] == "ok"
    assert res["indices"]["turbidity_red_green"]["status"] == "ok"


def test_rt2_15_18_19_schema_complex_duplicate_bands_and_mixed_yaml_keys(
    tmp_path: Path,
) -> None:
    """RT2-15/18/19: Rejects complex arrays, case/space duplicate bands, and mixed YAML keys."""
    complex_arr = np.ones((4, 8, 8), dtype=np.complex64)
    with pytest.raises(ValueError, match="numeric dtype"):
        _make_frame(complex_arr)

    for dup_bands in (("blue", "BLUE", "green", "red"), ("blue", " blue ", "green", "red")):
        with pytest.raises(ValueError, match="duplicate"):
            InputConfig(dup_bands, "data/sample", "results")
        with pytest.raises(ValueError, match="duplicate"):
            _make_frame(np.ones((4, 8, 8), dtype=np.float32), band_names=dup_bands)

    base_yaml = yaml.safe_load((REPO_ROOT / "config" / "pipeline.yaml").read_text())
    base_yaml[1] = "mixed_int_key"
    bad_top = tmp_path / "mixed_top.yaml"
    bad_top.write_text(yaml.safe_dump(base_yaml), encoding="utf-8")
    with pytest.raises(ValueError, match="section mismatch"):
        load_config(bad_top)

    sec_yaml = yaml.safe_load((REPO_ROOT / "config" / "pipeline.yaml").read_text())
    sec_yaml["watchdog"][99] = "mixed_section_int"
    bad_sec = tmp_path / "mixed_sec.yaml"
    bad_sec.write_text(yaml.safe_dump(sec_yaml), encoding="utf-8")
    with pytest.raises(ValueError, match="key mismatch"):
        load_config(bad_sec)


# ---------------------------------------------------------------------------
# Pillar 5: Adapter Collision & OrbitLab Contract Resilience
# ---------------------------------------------------------------------------


def test_rt2_07_duplicate_frame_id_stems_disambiguated_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-07: Duplicate stems across extensions/AOIs disambiguate without skipping frames."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    np.save(data_dir / "scene_01.npy", _sharp_flood_raw(16, 16))
    (data_dir / "scene_01.tif").write_bytes(b"fake-tif")

    class _FakeTif:
        def __enter__(self) -> _FakeTif:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> np.ndarray:
            return _sharp_flood_raw(16, 16)

    fake_rio = SimpleNamespace(open=lambda _p: _FakeTif())
    monkeypatch.setitem(sys.modules, "rasterio", fake_rio)

    cfg = _make_config(data_dir, out_dir, tmp_path / "m.onnx")
    local_ids = [pkt.frame_id for pkt in LocalFrameAdapter(cfg).stream_frames()]
    assert local_ids == ["scene_01", "scene_01__2"]

    rec1 = SimpleNamespace(path=str(tmp_path / "a1" / "img_0.tif"), name="img_0", aoi_name="a1", metadata=None, data=_sharp_flood_raw(8, 8))
    rec2 = SimpleNamespace(path=str(tmp_path / "a2" / "img_0.tif"), name="img_0", aoi_name="a2", metadata=None, data=_sharp_flood_raw(8, 8))
    loader = SimpleNamespace(
        selected_bands=["blue", "green", "red", "nir"],
        require_bands=lambda req: None,
        iter_images=lambda load=True: iter([rec1, rec2]),
    )
    orbit_ids = [pkt.frame_id for pkt in OrbitLabFrameAdapter(cfg, loader=loader).stream_frames()]
    assert orbit_ids == ["img_0", "img_0__2"]


def test_rt2_08_09_orbitlab_metadata_and_iterator_fault_isolation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """RT2-08/09: Malformed getter calls degrade per field; loader faults never kill telemetry."""
    good_arr = _sharp_flood_raw(16, 16)
    rec = SimpleNamespace(
        path=str(tmp_path / "img_0.tif"),
        name="img_0",
        aoi_name="aoi_1",
        metadata={"capture_date": 12345, "bbox": [99.0, 20.0, 10.0, 25.0], "max_cloud_coverage": "bad"},
        data=good_arr,
    )

    class _FaultyMetaLoader:
        selected_bands = ["blue", "green", "red", "nir"]

        def require_bands(self, req: list[str]) -> dict[str, int]:
            return {b: i for i, b in enumerate(req)}

        def get_capture_time(self, _p: str) -> Any:
            raise AttributeError("'int' object has no attribute 'replace'")

        def get_bbox(self, _p: str) -> Any:
            raise TypeError("list indices must be integers")

        def get_cloud_coverage(self, _p: str) -> Any:
            raise ValueError("invalid literal for int()")

        def iter_images(self, load: bool = True) -> Any:
            yield rec
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    cfg = _make_config(tmp_path, tmp_path / "out", tmp_path / "m.onnx", mode="orbitlab")
    adapter = OrbitLabFrameAdapter(cfg, loader=_FaultyMetaLoader())
    with caplog.at_level(logging.WARNING):
        pkts = list(adapter.stream_frames())
    assert len(pkts) == 1
    assert pkts[0].bbox is None
    assert pkts[0].cloud_meta_pct is None
    assert "Ignoring invalid" in caplog.text
    assert "Skipping OrbitLab frame after loader error" in caplog.text


def test_rt2_10_orbitlab_wait_bounded_and_zero_targets_no_stall(tmp_path: Path) -> None:
    """RT2-10: wait_for_next_image respects budget and does not sleep 300s when targets==0."""
    from aicube_image_loader import AICubeImageLoader

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    aoi_dir = in_dir / "aoi_0"
    aoi_dir.mkdir(parents=True)
    # player.config with bands configured and aoi_exec=[] -> total_guidance_targets == 0.
    (in_dir / "player.config").write_text(
        json.dumps({"bands": ["blue", "green", "red", "nir-2"], "aoi_exec": []}),
        encoding="utf-8",
    )
    loader = AICubeImageLoader(
        data_dir=str(in_dir), output_dir=str(out_dir), max_wait=300, poll_interval=5
    )
    cfg = _make_config(in_dir, out_dir, tmp_path / "m.onnx", mode="orbitlab", wall_clock_budget_sec=0.5)
    t0 = time.monotonic()
    pkts = list(OrbitLabFrameAdapter(cfg, loader=loader).stream_frames())
    elapsed = time.monotonic() - t0
    assert pkts == []
    assert elapsed < 0.5

    # Also test budget clamping when total_guidance_targets > 0.
    observed_timeouts: list[float] = []

    class _SlowLoader:
        selected_bands = ["blue", "green", "red", "nir"]
        total_guidance_targets = 2
        max_wait = 300.0
        poll_interval = 5.0

        def require_bands(self, req: list[str]) -> dict[str, int]:
            return {b: i for i, b in enumerate(req)}

        def wait_for_next_image(self, timeout: float | None = None, poll_interval: float | None = None) -> Any:
            observed_timeouts.append(float(timeout or 0.0))
            return None

        def iter_images(self, load: bool = True) -> Any:
            if self.wait_for_next_image() is None:
                return
            yield None

    cfg_short = _make_config(in_dir, out_dir, tmp_path / "m.onnx", mode="orbitlab", wall_clock_budget_sec=0.25)
    assert list(OrbitLabFrameAdapter(cfg_short, loader=_SlowLoader()).stream_frames()) == []
    assert len(observed_timeouts) == 1
    assert 0.0 < observed_timeouts[0] <= 0.25


def test_static_risk_2_orbitlab_uses_bands_saved_channel_order(tmp_path: Path) -> None:
    """Static Risk #2: Reorders raster using indices from bands_saved when order differs."""
    blue = np.full((8, 8), 10.0, dtype=np.float32)
    green = np.linspace(100.0, 200.0, 64, dtype=np.float32).reshape(8, 8)
    red = np.full((8, 8), 30.0, dtype=np.float32)
    nir = np.linspace(500.0, 900.0, 64, dtype=np.float32).reshape(8, 8)

    # selected_bands says [blue, green, red, nir], but raster saved as [nir-2, red, green, blue].
    saved_order = ["nir-2", "red", "green", "blue"]
    data = np.stack([nir, red, green, blue], axis=0)
    rec = SimpleNamespace(
        path=str(tmp_path / "img_0.tif"),
        name="img_0",
        aoi_name="aoi_s2",
        metadata={"bands_saved": saved_order},
        data=data,
    )
    loader = SimpleNamespace(
        selected_bands=["blue", "green", "red", "nir"],
        require_bands=lambda req: None,
        iter_images=lambda load=True: iter([rec]),
    )
    cfg = _make_config(tmp_path, tmp_path, tmp_path / "m.onnx", mode="orbitlab")
    pkts = list(OrbitLabFrameAdapter(cfg, loader=loader).stream_frames())
    assert len(pkts) == 1
    assert pkts[0].band_scale_bounds is not None
    # Channel 0 (blue) and channel 2 (red) are constant; channels 1 (green) and 3 (nir) vary.
    assert pkts[0].band_scale_bounds[0] == pytest.approx((10.0, 10.0))
    assert pkts[0].band_scale_bounds[2] == pytest.approx((30.0, 30.0))
    assert pkts[0].band_scale_bounds[1][1] > 150.0
    assert pkts[0].band_scale_bounds[3][1] > 700.0
