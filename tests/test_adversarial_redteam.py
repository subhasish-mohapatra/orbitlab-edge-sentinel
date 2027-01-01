"""Adversarial flight-software red-team test suite across all 5 pipeline layers."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.local_loader import LocalFrameAdapter
from src.adapters.normalizer import (
    normalize_frame_chw,
    normalize_frame_chw_with_bounds,
)
from src.adapters.orbitlab_loader import OrbitLabFrameAdapter
from src.gatekeeper.quality_filter import FrameGatekeeper
from src.inference.onnx_engine import OnnxFloodEngine, compute_file_sha256
from src.output.checkpointer import AtomicCheckpointer, atomic_write_json
from src.output.insight_packer import InsightPacker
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
    WatchdogVerdict,
)
from src.watchdog.integrity_guard import IntegrityWatchdog

REAL_ONNX_PATH = REPO_ROOT / "models" / "flood_unet_mobilenet.onnx"
MANIFEST_PATH = REPO_ROOT / "models" / "model_manifest.json"


def _make_config(
    data_dir: Path,
    output_dir: Path,
    model_path: Path,
    *,
    expected_sha256: str = "",
    tile_size: int = 256,
    use_gpu: bool = False,
    min_sharpness: float = 25.0,
    max_cloud: float = 0.85,
    max_bright: float = 0.85,
    flood_threshold: float = 0.5,
    alert_threshold: float = 0.05,
    max_double_check_diff: float = 0.02,
    enrichment_enabled: bool = True,
) -> PipelineConfig:
    """Build a PipelineConfig tailored for adversarial red-team scenarios."""
    return PipelineConfig(
        runtime=RuntimeConfig(
            mode="local",
            wall_clock_budget_sec=1080.0,
            tile_size=tile_size,
            max_memory_mb=2048,
        ),
        input=InputConfig(
            required_bands=("blue", "green", "red", "nir"),
            local_data_dir=str(data_dir),
            output_dir=str(output_dir),
        ),
        gatekeeper=GatekeeperConfig(
            min_sharpness_laplacian=min_sharpness,
            max_cloud_fraction=max_cloud,
            max_bright_pixel_fraction=max_bright,
        ),
        inference=InferenceConfig(
            model_path=str(model_path),
            expected_sha256=expected_sha256,
            use_gpu=use_gpu,
            flood_prob_threshold=flood_threshold,
            alert_area_fraction_threshold=alert_threshold,
        ),
        watchdog=WatchdogConfig(
            enable_double_check_on_alert=True,
            max_double_check_diff=max_double_check_diff,
        ),
        enrichment=EnrichmentConfig(enabled=enrichment_enabled),
    )


def _make_valid_flood_raw(height: int = 64, width: int = 64) -> np.ndarray:
    """Build a sharp, low-cloud 4-band uint16 flood scene (green >> nir)."""
    yy, xx = np.indices((height, width))
    blue = np.where(yy % 2 == 0, 500, 100)
    green = np.where(yy % 4 != 0, 500, 100)
    red = np.where(xx % 2 == 0, 500, 100)
    nir = np.where(yy % 8 == 0, 500, 100)
    return np.stack([blue, green, red, nir], axis=0).astype(np.uint16)


def _make_frame_packet(
    image_chw: np.ndarray,
    *,
    frame_id: str = "adv_frame",
    bbox: tuple[float, float, float, float] | None = (89.0, 24.0, 89.4, 24.4),
    cloud_meta_pct: float | None = 5.0,
    band_scale_bounds: tuple[tuple[float, float], ...] | None = None,
) -> FramePacket:
    """Wrap an image array in a FramePacket for adversarial layer tests."""
    return FramePacket(
        frame_id=frame_id,
        aoi_name="redteam_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=image_chw,
        band_names=("blue", "green", "red", "nir"),
        bbox=bbox,
        raw_bytes=int(image_chw.nbytes),
        cloud_meta_pct=cloud_meta_pct,
        band_scale_bounds=band_scale_bounds,
    )


def _make_inference_result(
    prob_map_hw: np.ndarray,
    model_sha256: str,
    *,
    frame_id: str = "adv_frame",
    flood_fraction: float | None = None,
) -> InferenceResult:
    """Wrap prob_map_hw in an InferenceResult."""
    frac = (
        float(np.mean(prob_map_hw >= 0.5))
        if flood_fraction is None
        else flood_fraction
    )
    return InferenceResult(
        frame_id=frame_id,
        prob_map_hw=prob_map_hw,
        flood_fraction=frac,
        latency_ms=5.0,
        execution_provider="CPUExecutionProvider",
        model_sha256=model_sha256,
    )


class _DeterministicFloodSession:
    """Lightweight mock ort.InferenceSession that returns constant flood probs."""

    def __init__(self, prob_value: float = 0.9) -> None:
        self._prob_value = prob_value

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="flood_prob")]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        batch = input_feed["input"]
        _, _, h, w = batch.shape
        return [np.full((1, 1, h, w), self._prob_value, dtype=np.float32)]


def _patch_mock_ort(monkeypatch: pytest.MonkeyPatch, prob_value: float = 0.9) -> None:
    """Patch onnxruntime to avoid needing real weights for non-ONNX tests."""
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda *args, **kwargs: _DeterministicFloodSession(prob_value),
    )


# ---------------------------------------------------------------------------
# Vector 1: Layer 1 — Poisoned Inputs & Metadata Chaos
# ---------------------------------------------------------------------------


def test_v1_corrupt_and_zero_byte_npy_skipped_valid_frame_runs_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """0-byte, garbage, and truncated .npy files are warned & skipped; valid frame runs."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "dummy.onnx"
    model_path.write_bytes(b"dummy-onnx")
    data_dir.mkdir()

    (data_dir / "01_zero.npy").write_bytes(b"")
    (data_dir / "02_garbage.npy").write_bytes(b"not_a_numpy_file")
    np.save(data_dir / "03_truncated.npy", _make_valid_flood_raw())
    trunc_bytes = (data_dir / "03_truncated.npy").read_bytes()
    (data_dir / "03_truncated.npy").write_bytes(trunc_bytes[: len(trunc_bytes) // 2])
    np.save(data_dir / "04_valid_flood.npy", _make_valid_flood_raw())

    _patch_mock_ort(monkeypatch, prob_value=0.92)
    cfg = _make_config(data_dir, output_dir, model_path, tile_size=64)

    with caplog.at_level(logging.WARNING):
        summary = EdgeSentinelPipeline(cfg).run()

    assert summary["frames_seen"] == 1
    assert summary["frames_inferred"] == 1
    assert summary["alerts_emitted"] == 1
    assert summary["aborted_weight_corruption"] is False
    assert (output_dir / "telemetry_summary.json").is_file()
    assert "01_zero.npy" in caplog.text
    assert "02_garbage.npy" in caplog.text
    assert "03_truncated.npy" in caplog.text


def test_v1_schema_rejects_inverted_and_out_of_range_bbox() -> None:
    """FramePacket schema strictly rejects inverted or out-of-Earth WGS84 bboxes."""
    arr = np.full((4, 8, 8), 0.2, dtype=np.float32)
    bad_bboxes = [
        (89.5, 24.0, 89.0, 24.5),    # min_lon > max_lon
        (89.0, 24.0, 89.0, 24.5),    # min_lon == max_lon
        (89.0, 24.5, 89.5, 24.0),    # min_lat > max_lat
        (89.0, 24.0, 89.5, 24.0),    # min_lat == max_lat
        (89.0, 95.0, 89.5, 96.0),    # lat > 90
        (89.0, -95.0, 89.5, -80.0),  # lat < -90
        (-190.0, 24.0, 89.5, 24.5),  # lon < -180
        (89.0, 24.0, 185.0, 24.5),   # lon > 180
    ]
    for bad_bbox in bad_bboxes:
        with pytest.raises(ValueError):
            _make_frame_packet(arr, bbox=bad_bbox)


def test_v1_poisoned_sidecar_json_does_not_kill_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Malformed, non-dict, NaN, and out-of-range sidecar JSONs degrade safely."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "dummy.onnx"
    model_path.write_bytes(b"dummy-onnx")
    data_dir.mkdir()

    poisoned_sidecars: dict[str, str] = {
        "f01_malformed": "{not valid json",
        "f02_non_dict": "[1, 2, 3]",
        "f03_inv_bbox": json.dumps({"bbox": [89.5, 24.0, 89.0, 24.5]}),
        "f04_oob_lat": json.dumps({"bbox": [89.0, 95.0, 89.5, 96.0]}),
        "f05_nan_json": '{"cloud_meta_pct": NaN, "bbox": [89.0, 24.0, 89.5, 24.5]}',
        "f06_str_cloud": json.dumps({"cloud_meta_pct": "heavy"}),
        "f07_neg_cloud": json.dumps({"cloud_meta_pct": -10}),
        "f08_over_cloud": json.dumps({"cloud_meta_pct": 250}),
    }
    for stem, sidecar_text in poisoned_sidecars.items():
        np.save(data_dir / f"{stem}.npy", _make_valid_flood_raw())
        (data_dir / f"{stem}.json").write_text(sidecar_text, encoding="utf-8")

    _patch_mock_ort(monkeypatch, prob_value=0.90)
    cfg = _make_config(data_dir, output_dir, model_path, tile_size=64)

    with caplog.at_level(logging.WARNING):
        packets = list(LocalFrameAdapter(cfg).stream_frames())
        summary = EdgeSentinelPipeline(cfg).run()

    assert len(packets) == len(poisoned_sidecars)
    assert all(pkt.bbox is None for pkt in packets)
    assert all(pkt.cloud_meta_pct is None for pkt in packets)
    assert summary["frames_seen"] == len(poisoned_sidecars)
    assert summary["frames_inferred"] == len(poisoned_sidecars)
    assert summary["alerts_emitted"] == len(poisoned_sidecars)
    assert (output_dir / "telemetry_summary.json").is_file()


def test_v1_orbitlab_poisoned_metadata_degrades_safely(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """OrbitLabFrameAdapter keeps valid rasters when sidecar bbox/cloud are poisoned."""
    arr = _make_valid_flood_raw(16, 16)
    rec = SimpleNamespace(
        path=str(tmp_path / "img_0.tif"),
        name="img_0",
        aoi_name="aoi_orbitlab",
        metadata={
            "capture_date": "2027-01-01T00:00:00Z",
            "bbox": [89.5, 24.0, 89.0, 24.5],
            "max_cloud_coverage": "heavy",
        },
        data=arr,
    )
    loader = SimpleNamespace(
        selected_bands=["blue", "green", "red", "nir"],
        require_bands=lambda req: None,
        iter_images=lambda load=True: iter([rec]),
    )
    cfg = _make_config(tmp_path, tmp_path, tmp_path / "m.onnx")
    with caplog.at_level(logging.WARNING):
        packets = list(OrbitLabFrameAdapter(cfg, loader=loader).stream_frames())
    assert len(packets) == 1
    assert packets[0].bbox is None
    assert packets[0].cloud_meta_pct is None
    assert "Ignoring invalid" in caplog.text


def test_v1_pathological_pixel_arrays_and_nan_file_in_dir(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Handles int16 -1000 offsets, micro/odd/negative-stride/flat arrays; rejects NaN/Inf."""
    # 1) Sentinel-2 L2A PB04.00 negative int16 offsets (-1000)
    pb04 = np.linspace(-1000, 3000, 4 * 16 * 16, dtype=np.int16).reshape(4, 16, 16)
    norm_pb04, bounds_pb04 = normalize_frame_chw_with_bounds(pb04)
    assert norm_pb04.dtype == np.float32
    assert np.all(np.isfinite(norm_pb04))
    assert 0.0 <= float(norm_pb04.min()) <= float(norm_pb04.max()) <= 1.0
    assert bounds_pb04[0][0] < 0.0

    # 2) Micro 1x1, 2x2, odd (4, 17, 513), negative-stride non-contiguous, zeros, constants
    for arr in (
        np.array([[[10]], [[20]], [[30]], [[40]]], dtype=np.int16),
        np.full((4, 2, 2), 42.0, dtype=np.float32),
        np.linspace(-500, 2500, 4 * 17 * 513, dtype=np.float32).reshape(4, 17, 513),
        np.arange(4 * 17 * 513, dtype=np.float32).reshape(4, 17, 513)[:, ::-1, ::-1],
        np.zeros((4, 16, 16), dtype=np.float32),
        np.full((4, 16, 16), 999.0, dtype=np.float32),
    ):
        norm = normalize_frame_chw(arr)
        pkt = _make_frame_packet(norm)
        assert pkt.image_chw.dtype == np.float32
        assert np.all(np.isfinite(pkt.image_chw))
        assert float(pkt.image_chw.min()) >= 0.0
        assert float(pkt.image_chw.max()) <= 1.0

    # 3) Isolated NaN / Inf pixels rejected directly and skipped cleanly in local dir
    for bad_val in (np.nan, np.inf, -np.inf):
        bad = np.ones((4, 8, 8), dtype=np.float32)
        bad[2, 3, 4] = bad_val
        with pytest.raises(ValueError):
            normalize_frame_chw(bad)
        with pytest.raises(ValueError):
            _make_frame_packet(bad)

    data_dir = tmp_path / "dir_with_nan"
    data_dir.mkdir()
    nan_arr = np.ones((4, 8, 8), dtype=np.float32)
    nan_arr[0, 0, 0] = np.nan
    np.save(data_dir / "01_nan.npy", nan_arr)
    np.save(data_dir / "02_ok.npy", _make_valid_flood_raw(8, 8))
    cfg = _make_config(data_dir, tmp_path / "out", tmp_path / "m.onnx")
    with caplog.at_level(logging.WARNING):
        pkts = list(LocalFrameAdapter(cfg).stream_frames())
    assert [p.frame_id for p in pkts] == ["02_ok"]
    assert "01_nan.npy" in caplog.text


# ---------------------------------------------------------------------------
# Vector 2: Layer 2 — Gatekeeper Boundary & Micro-Frame Torture
# ---------------------------------------------------------------------------


def test_v2_micro_frames_and_exact_threshold_boundaries(tmp_path: Path) -> None:
    """1x1, 2x2, exact cloud/sharpness boundaries, and split cloud frames behave cleanly."""
    dummy_model = tmp_path / "m.onnx"
    cfg = _make_config(tmp_path, tmp_path, dummy_model)
    gk = FrameGatekeeper(cfg)

    # 1x1 and 2x2 frames never crash or return NaN
    for hw in ((1, 1), (2, 2)):
        for fill in (0.1, 0.95):
            res = gk.evaluate(_make_frame_packet(np.full((4, *hw), fill, dtype=np.float32)))
            assert res.passed is False
            assert res.sharpness_score == pytest.approx(0.0)
            assert np.isfinite(res.cloud_fraction)

    # Sharp textured dark frame at exact cloud_meta_pct == 85.0 (max_cloud_fraction=0.85)
    yy, xx = np.indices((20, 20))
    sharp_dark = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 0.1, 0.5).astype(np.float32)
    arr_sharp = np.stack([sharp_dark, sharp_dark, sharp_dark, sharp_dark], axis=0)
    res_cloud_eq = gk.evaluate(_make_frame_packet(arr_sharp, cloud_meta_pct=85.0))
    assert res_cloud_eq.passed is True
    assert res_cloud_eq.cloud_fraction == pytest.approx(0.85)

    res_cloud_over = gk.evaluate(_make_frame_packet(arr_sharp, cloud_meta_pct=85.01))
    assert res_cloud_over.passed is False
    assert res_cloud_over.reject_reason == "cloud_metadata_exceeded"

    # Exact bright_fraction == 0.85 (17/20 rows bright >= 0.80, 3 rows dark)
    split_eq = np.full((4, 20, 20), 0.90, dtype=np.float32)
    split_eq[:, :3, :] = np.where(((yy[:3, :] // 2) + (xx[:3, :] // 2)) % 2 == 0, 0.05, 0.55)
    res_bright_eq = gk.evaluate(_make_frame_packet(split_eq, cloud_meta_pct=None))
    assert res_bright_eq.cloud_fraction == pytest.approx(0.85)
    assert res_bright_eq.passed is True

    # Exact sharpness_score == min_sharpness_laplacian
    exact_sharpness = res_cloud_eq.sharpness_score
    cfg_eq = _make_config(tmp_path, tmp_path, dummy_model, min_sharpness=exact_sharpness)
    assert FrameGatekeeper(cfg_eq).evaluate(_make_frame_packet(arr_sharp)).passed is True
    cfg_strict = _make_config(
        tmp_path, tmp_path, dummy_model, min_sharpness=exact_sharpness + 1e-3
    )
    res_strict = FrameGatekeeper(cfg_strict).evaluate(_make_frame_packet(arr_sharp))
    assert res_strict.passed is False
    assert res_strict.reject_reason == "motion_blur_or_flat_frame"

    # Half-black / half-blinding-cloud split frame passes (50% cloud <= 85%, sharp step)
    half_split = np.zeros((4, 32, 32), dtype=np.float32)
    half_split[:, 16:, :] = 1.0
    res_half = gk.evaluate(_make_frame_packet(half_split, cloud_meta_pct=None))
    assert res_half.cloud_fraction == pytest.approx(0.50)
    assert res_half.sharpness_score > 25.0
    assert res_half.passed is True

    # 88% blinding cloud / 12% black split frame rejected despite sharp step edge
    cloudy_split = np.ones((4, 25, 25), dtype=np.float32)
    cloudy_split[:, :3, :] = 0.0
    res_cloudy_split = gk.evaluate(_make_frame_packet(cloudy_split, cloud_meta_pct=None))
    assert res_cloudy_split.sharpness_score > 25.0
    assert res_cloudy_split.passed is False
    assert res_cloudy_split.reject_reason == "bright_cloud_fraction_exceeded"


# ---------------------------------------------------------------------------
# Vector 3: Layer 3 — Real 7.56 MB .onnx Runtime & Boundary Stress
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_ONNX_PATH.is_file(),
    reason="Real frozen ONNX weights absent in environment",
)
def test_v3_real_onnx_odd_tiny_and_non_contiguous_shapes(tmp_path: Path) -> None:
    """Real 7.56 MB MobileNetV2 ONNX handles 4x1x1, 4x17x513, 4x682x682, negative strides."""
    cfg = _make_config(tmp_path, tmp_path, REAL_ONNX_PATH, tile_size=256, use_gpu=False)
    engine = OnnxFloodEngine(cfg)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert engine.model_sha256 == manifest["sha256"]

    test_arrays = [
        np.full((4, 1, 1), 0.5, dtype=np.float32),
        np.linspace(0.0, 1.0, 4 * 17 * 513, dtype=np.float32).reshape(4, 17, 513),
        np.linspace(0.0, 1.0, 4 * 17 * 513, dtype=np.float32).reshape(4, 17, 513)[
            :, ::-1, ::-1
        ],
        np.linspace(0.0, 1.0, 4 * 682 * 682, dtype=np.float32).reshape(4, 682, 682),
    ]
    for arr in test_arrays:
        pkt = _make_frame_packet(arr)
        res = engine.predict(pkt)
        assert res.prob_map_hw.shape == arr.shape[1:]
        assert res.prob_map_hw.dtype == np.float32
        assert np.all(np.isfinite(res.prob_map_hw))
        assert float(res.prob_map_hw.min()) >= 0.0
        assert float(res.prob_map_hw.max()) <= 1.0


def test_v3_zero_byte_and_truncated_onnx_raise_clean_exception(tmp_path: Path) -> None:
    """0-byte and truncated .onnx files raise clean Python exceptions without crashing."""
    empty_onnx = tmp_path / "empty.onnx"
    empty_onnx.write_bytes(b"")
    trunc_onnx = tmp_path / "truncated.onnx"
    if REAL_ONNX_PATH.is_file():
        trunc_onnx.write_bytes(REAL_ONNX_PATH.read_bytes()[:1024])
    else:
        trunc_onnx.write_bytes(b"\x08\x08\x12\x07pytorch")

    for bad_model in (empty_onnx, trunc_onnx):
        for use_gpu in (False, True):
            cfg = _make_config(tmp_path, tmp_path, bad_model, use_gpu=use_gpu)
            with pytest.raises(Exception) as exc_info:
                OnnxFloodEngine(cfg)
            assert isinstance(exc_info.value, Exception)


# ---------------------------------------------------------------------------
# Vector 4: Layer 4 — Subtle Watchdog & TOCTOU Fault Injection
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_ONNX_PATH.is_file(),
    reason="Real frozen ONNX weights absent in environment",
)
def test_v4_toctou_one_bit_flip_real_onnx_copy_fail_stops_pipeline(
    tmp_path: Path,
) -> None:
    """Flipping 1 bit on disk after engine init fails Watchdog and aborts pipeline."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_copy = tmp_path / "flood_copy.onnx"
    shutil.copy2(REAL_ONNX_PATH, model_copy)
    expected_sha = compute_file_sha256(model_copy)

    data_dir.mkdir()
    np.save(data_dir / "frame_01.npy", _make_valid_flood_raw(64, 64))
    np.save(data_dir / "frame_02.npy", _make_valid_flood_raw(64, 64))

    cfg = _make_config(
        data_dir, output_dir, model_copy, expected_sha256=expected_sha, tile_size=256
    )
    engine = OnnxFloodEngine(cfg)
    watchdog = IntegrityWatchdog(cfg)

    # First check direct Watchdog TOCTOU on a single inferred frame after 1-bit flip
    pkt = _make_frame_packet(normalize_frame_chw(_make_valid_flood_raw(64, 64)))
    inf = engine.predict(pkt)
    raw_bytes = bytearray(model_copy.read_bytes())
    raw_bytes[len(raw_bytes) // 2] ^= 0x01
    model_copy.write_bytes(bytes(raw_bytes))

    verdict = watchdog.verify(pkt, inf, model_copy, rerun_fn=engine.predict)
    assert verdict.passed is False
    assert verdict.weight_checksum_ok is False
    assert verdict.failure_reason == "model_checksum_mismatch"

    # Now verify full pipeline fail-stops cleanly on frame 1 and never runs frame 2
    pipeline = EdgeSentinelPipeline(cfg, engine=engine, watchdog=watchdog)
    summary = pipeline.run()
    assert summary["aborted_weight_corruption"] is True
    assert summary["frames_inferred"] == 1
    assert summary["frames_watchdog_failed"] == 1
    assert summary["alerts_emitted"] == 0


def test_v4_subtle_seu_boundary_and_uppercase_whitespace_sha(tmp_path: Path) -> None:
    """SEU +/-1e-6 around max_double_check_diff and uppercase/padded expected_sha256."""
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"watchdog-boundary-model")
    sha = compute_file_sha256(model_path)

    padded_upper_sha = f"  {sha.upper()} \n"
    cfg = _make_config(
        tmp_path,
        tmp_path,
        model_path,
        expected_sha256=padded_upper_sha,
        max_double_check_diff=0.02,
    )
    wd = IntegrityWatchdog(cfg)
    pkt = _make_frame_packet(np.full((4, 8, 8), 0.3, dtype=np.float32))
    base_prob = np.full((8, 8), 0.5, dtype=np.float32)
    inf = _make_inference_result(base_prob, sha, flood_fraction=1.0)

    # Just under tolerance: 0.02 - 1e-6 -> passes
    under_prob = base_prob.copy()
    under_prob[0, 0] = np.float32(0.5 - (0.02 - 1e-6))
    verdict_pass = wd.verify(
        pkt, inf, model_path, rerun_fn=lambda _: _make_inference_result(under_prob, sha)
    )
    assert verdict_pass.passed is True
    assert verdict_pass.double_check_ran is True
    assert verdict_pass.double_check_max_diff is not None
    assert verdict_pass.double_check_max_diff <= 0.02

    # Just over tolerance: 0.02 + 1e-6 -> fails
    over_prob = base_prob.copy()
    over_prob[0, 0] = np.float32(0.5 - (0.02 + 1e-6))
    verdict_fail = wd.verify(
        pkt, inf, model_path, rerun_fn=lambda _: _make_inference_result(over_prob, sha)
    )
    assert verdict_fail.passed is False
    assert verdict_fail.weight_checksum_ok is True
    assert verdict_fail.double_check_ran is True
    assert verdict_fail.failure_reason == "double_check_divergence_exceeded"


def test_v4_rerun_runtime_error_mid_double_check_does_not_abort_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient RuntimeError in Watchdog rerun fails that frame without killing the pass."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"double-check-crash-model")
    sha = compute_file_sha256(model_path)
    data_dir.mkdir()

    np.save(data_dir / "frame_01_crash_rerun.npy", _make_valid_flood_raw())
    np.save(data_dir / "frame_02_healthy.npy", _make_valid_flood_raw())

    cfg = _make_config(data_dir, output_dir, model_path, expected_sha256=sha, tile_size=64)
    pkt = _make_frame_packet(np.full((4, 8, 8), 0.3, dtype=np.float32))
    alert_inf = _make_inference_result(np.full((8, 8), 0.9, dtype=np.float32), sha)

    def _crashing_rerun(_: FramePacket) -> InferenceResult:
        raise RuntimeError("transient CUDA ECC fault mid-double-check")

    verdict = IntegrityWatchdog(cfg).verify(pkt, alert_inf, model_path, rerun_fn=_crashing_rerun)
    assert verdict.passed is False
    assert verdict.weight_checksum_ok is True
    assert verdict.double_check_ran is True
    assert verdict.failure_reason is not None

    # Full pipeline pass: frame 1 fails on rerun, frame 2 still completes and emits alert
    call_counts: dict[str, int] = {}

    class _RerunCrashOnFrame1Session(_DeterministicFloodSession):
        def __init__(self) -> None:
            super().__init__(0.9)

    _patch_mock_ort(monkeypatch, prob_value=0.9)
    engine = OnnxFloodEngine(cfg)
    orig_predict = engine.predict

    def _flaky_rerun_predict(frame: FramePacket) -> InferenceResult:
        call_counts[frame.frame_id] = call_counts.get(frame.frame_id, 0) + 1
        if frame.frame_id == "frame_01_crash_rerun" and call_counts[frame.frame_id] == 2:
            raise RuntimeError("transient GPU crash during Watchdog double-check")
        return orig_predict(frame)

    monkeypatch.setattr(engine, "predict", _flaky_rerun_predict)
    summary = EdgeSentinelPipeline(cfg, engine=engine).run()
    assert summary["frames_seen"] == 2
    assert summary["frames_watchdog_failed"] == 1
    assert summary["alerts_emitted"] == 1
    assert summary["aborted_weight_corruption"] is False
    assert (output_dir / "telemetry_summary.json").is_file()


# ---------------------------------------------------------------------------
# Vector 5: Layer 5 — Storage Corruption, Checkerboard Overload & Enrichment
# ---------------------------------------------------------------------------


def test_v5_poisoned_checkpoint_binary_nul_non_utf8_and_non_dict(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """checkpoint.jsonl with NUL/invalid UTF-8, non-dicts, and missing frame_id survives."""
    ckpt = AtomicCheckpointer(tmp_path)
    ckpt.append(CheckpointEntry("ok_1", "clean", "2027-01-01T00:00:01Z", 0, 5.0, "a" * 64))

    with ckpt.path.open("ab") as handle:
        handle.write(b"\x00\xff\xfe\n")
        handle.write(b'"oops"\n')
        handle.write(b"[1, 2, 3]\n")
        handle.write(b"123\n")
        handle.write(b'{"status": "clean"}\n')
        handle.write(b'{"frame_id": "   ", "status": "clean"}\n')

    ckpt.append(CheckpointEntry("ok_2", "alert", "2027-01-01T00:00:02Z", 512, 7.0, "a" * 64))

    with caplog.at_level(logging.WARNING):
        completed = ckpt.load_completed_frame_ids()

    assert completed == {"ok_1", "ok_2"}
    assert "Skipping" in caplog.text


def test_v5_checkerboard_200_plus_islands_budget_speed_size_sha(tmp_path: Path) -> None:
    """682x682 mask with 200+ disconnected islands caps at max_regions, <1s, <15KB."""
    prob = np.zeros((682, 682), dtype=np.float32)
    # 22-px stride with 8x8 blocks guarantees >200 disconnected islands even after 64x64 pooling.
    for r in range(0, 660, 22):
        for c in range(0, 660, 22):
            prob[r : r + 8, c : c + 8] = 0.92

    raw = _make_valid_flood_raw(682, 682)
    norm, bounds = normalize_frame_chw_with_bounds(raw)
    pkt = _make_frame_packet(norm, frame_id="checker_682", band_scale_bounds=bounds)
    inf = _make_inference_result(prob, "b" * 64, frame_id="checker_682")
    verdict = WatchdogVerdict("checker_682", True, True, True, True, 0.0, None)

    packer = InsightPacker(_make_config(tmp_path, tmp_path, tmp_path / "m.onnx"))
    t0 = time.perf_counter()
    alert_path, written_bytes = packer.write_flood_alert(pkt, inf, verdict)
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0
    assert written_bytes < 15_360
    doc = json.loads(alert_path.read_text(encoding="utf-8"))
    assert len(doc["features"]) == 16
    recorded_sha = doc["properties"].pop("payload_sha256")
    recomputed = hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    assert recorded_sha == recomputed


def test_v5_spectral_enrichment_zero_bounds_negative_reflectance_and_nan_prob(
    tmp_path: Path,
) -> None:
    """p2==p98==0, negative int16 offsets, and NaN prob maps never leak invalid metrics/JSON."""
    # 1) p2 == p98 == 0.0 (all-zero scene)
    zeros = np.zeros((4, 16, 16), dtype=np.float32)
    zero_bounds = ((0.0, 0.0),) * 4
    prob = np.zeros((16, 16), dtype=np.float32)
    prob[:8, :] = 0.9
    res_zero = compute_spectral_enrichment(
        _make_frame_packet(zeros, band_scale_bounds=zero_bounds), prob, 0.5
    )
    json.dumps(res_zero, allow_nan=False)
    assert res_zero["indices"]["ndwi"]["mean_in_flood"] is None

    # 2) Negative reconstructed reflectance from Sentinel-2 PB04.00 int16 -1000 offsets
    raw_neg = np.zeros((4, 16, 16), dtype=np.int16)
    raw_neg[0] = -1000
    raw_neg[1, :8, :] = -500   # negative green in flood
    raw_neg[1, 8:, :] = 200    # positive green in land
    raw_neg[2, :8, :] = -900   # negative red in flood
    raw_neg[2, 8:, :] = 100
    raw_neg[3, :8, :] = 500    # positive nir in flood (green + nir ~ 0 if unguarded!)
    raw_neg[3, 8:, :] = -200   # negative nir in land
    raw_neg[:, 0, 0] = -999
    raw_neg[1, 0, 1] = -499
    raw_neg[3, 0, 1] = 500

    norm_neg, bounds_neg = normalize_frame_chw_with_bounds(raw_neg)
    res_neg = compute_spectral_enrichment(
        _make_frame_packet(norm_neg, band_scale_bounds=bounds_neg), prob, 0.5
    )
    json.dumps(res_neg, allow_nan=False)
    ndwi_mean = res_neg["indices"]["ndwi"]["mean_in_flood"]
    ndvi_mean = res_neg["indices"]["ndvi"]["mean_surrounding_land"]
    turb_mean = res_neg["indices"]["turbidity_red_green"]["mean_in_flood"]
    assert ndwi_mean is None or (-1.0 <= ndwi_mean <= 1.0)
    assert ndvi_mean is None or (-1.0 <= ndvi_mean <= 1.0)
    assert turb_mean is None or (turb_mean >= 0.0)

    # 3) prob_map_hw containing NaN rejected cleanly even if enrichment disabled
    nan_prob = prob.copy()
    nan_prob[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        compute_spectral_enrichment(_make_frame_packet(zeros), nan_prob, 0.5)

    packer_off = InsightPacker(
        _make_config(tmp_path, tmp_path, tmp_path / "m.onnx", enrichment_enabled=False)
    )
    with pytest.raises(ValueError):
        packer_off.write_flood_alert(
            _make_frame_packet(zeros, frame_id="nan_prob"),
            _make_inference_result(nan_prob, "c" * 64, frame_id="nan_prob"),
            WatchdogVerdict("nan_prob", True, True, True, False, None, None),
        )


def test_v5_stale_tmp_file_does_not_block_atomic_write(tmp_path: Path) -> None:
    """Pre-existing stale .tmp files in output_dir do not corrupt atomic writes."""
    stale_summary_tmp = tmp_path / ".telemetry_summary.json.stale123.tmp"
    stale_summary_tmp.write_bytes(b"corrupt stale temp payload \x00\xff")
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    stale_alert_tmp = alerts_dir / ".frame_0_alert.geojson.stale.tmp"
    stale_alert_tmp.write_bytes(b"{broken")

    target = tmp_path / "custom.json"
    written = atomic_write_json(target, {"status": "ok", "count": 1})
    assert written == target.stat().st_size
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "ok", "count": 1}

    packer = InsightPacker(_make_config(tmp_path, tmp_path, tmp_path / "m.onnx"))
    summary_path, _ = packer.write_telemetry_summary(
        {"total_raw_bytes": 1000, "total_output_bytes": 100}
    )
    assert json.loads(summary_path.read_text(encoding="utf-8"))["downlink_reduction_pct"] == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# Vector 6: Full EdgeSentinelPipeline Pass Survival
# ---------------------------------------------------------------------------


def test_v6_transient_predict_error_on_frame1_quarantines_and_frame2_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Transient RuntimeError in engine.predict on frame 1 quarantines it; frame 2 finishes."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"pass-survival-model")
    data_dir.mkdir()

    np.save(data_dir / "frame_01_fault.npy", _make_valid_flood_raw(64, 64))
    np.save(data_dir / "frame_02_ok.npy", _make_valid_flood_raw(64, 64))

    _patch_mock_ort(monkeypatch, prob_value=0.90)
    cfg = _make_config(data_dir, output_dir, model_path, tile_size=64)
    engine = OnnxFloodEngine(cfg)
    orig_predict = engine.predict

    def _fault_on_frame1(frame: FramePacket) -> InferenceResult:
        if frame.frame_id == "frame_01_fault":
            raise RuntimeError("transient CUDA launch failure")
        return orig_predict(frame)

    monkeypatch.setattr(engine, "predict", _fault_on_frame1)

    with caplog.at_level(logging.ERROR):
        summary = EdgeSentinelPipeline(cfg, engine=engine).run()

    assert summary["frames_seen"] == 2
    assert summary["frames_inferred"] == 1
    assert summary["alerts_emitted"] == 1
    assert summary["aborted_weight_corruption"] is False
    assert "frame_01_fault" in caplog.text

    telemetry_path = output_dir / "telemetry_summary.json"
    assert telemetry_path.is_file()
    ckpt_ids = AtomicCheckpointer(output_dir).load_completed_frame_ids()
    assert ckpt_ids == {"frame_01_fault", "frame_02_ok"}

    # Resume pass skips both quarantined frame_01_fault and completed frame_02_ok
    resumed = EdgeSentinelPipeline(cfg, engine=engine).run()
    assert resumed["frames_skipped_checkpoint"] == 2
    assert resumed["frames_inferred"] == 0
