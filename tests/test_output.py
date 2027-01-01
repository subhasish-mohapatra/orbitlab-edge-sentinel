"""Unit tests for Layer 5 atomic checkpointer and GeoJSON insight packer."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.output.checkpointer import AtomicCheckpointer, atomic_write_json
from src.output.insight_packer import InsightPacker
from src.schemas import (
    CheckpointEntry,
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


def _make_config(output_dir: Path) -> PipelineConfig:
    """Create a valid PipelineConfig pointing to tmp output_dir."""
    return PipelineConfig(
        runtime=RuntimeConfig("local", 1080.0, 256, 2048),
        input=InputConfig(("blue", "green", "red", "nir"), "data/sample", str(output_dir)),
        gatekeeper=GatekeeperConfig(25.0, 0.85, 0.85),
        inference=InferenceConfig("models/flood.onnx", "", False, 0.5, 0.05),
        watchdog=WatchdogConfig(True, 0.02),
    )


def _make_frame(
    frame_id: str = "frame_0",
    *,
    hw: tuple[int, int] = (682, 682),
    bbox: tuple[float, float, float, float] | None = (89.0, 24.0, 89.5, 24.5),
    raw_bytes: int = 7_441_984,
) -> FramePacket:
    """Build a lightweight FramePacket with given metadata."""
    arr = np.full((4, 4, 4), 0.2, dtype=np.float32)
    return FramePacket(
        frame_id=frame_id,
        aoi_name="delta_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=arr,
        band_names=("blue", "green", "red", "nir"),
        bbox=bbox,
        raw_bytes=raw_bytes,
        cloud_meta_pct=5.0,
    )


def _make_inference(
    prob_map_hw: np.ndarray, *, frame_id: str = "frame_0"
) -> InferenceResult:
    """Wrap prob_map_hw in a valid InferenceResult."""
    return InferenceResult(
        frame_id=frame_id,
        prob_map_hw=prob_map_hw,
        flood_fraction=float(np.mean(prob_map_hw >= 0.5)),
        latency_ms=15.2,
        execution_provider="CPUExecutionProvider",
        model_sha256="a" * 64,
    )


def _make_verdict(frame_id: str = "frame_0", *, passed: bool = True) -> WatchdogVerdict:
    """Build a WatchdogVerdict for alert tests."""
    return WatchdogVerdict(
        frame_id=frame_id,
        passed=passed,
        weight_checksum_ok=True,
        output_sanity_ok=True,
        double_check_ran=True,
        double_check_max_diff=0.004 if passed else 0.3,
        failure_reason=None if passed else "double_check_divergence_exceeded",
    )


def test_checkpointer_append_reload_and_corrupt_tail_survival(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Appends fsynced JSONL entries, reloads completed IDs, and survives truncated tail."""
    ckpt = AtomicCheckpointer(tmp_path)
    assert ckpt.load_completed_frame_ids() == set()

    e1 = CheckpointEntry("img_0", "alert", "2027-01-01T00:00:01Z", 1024, 12.0, "a" * 64)
    e2 = CheckpointEntry("img_1", "rejected_gatekeeper", "2027-01-01T00:00:02Z", 0, 0.0, "")
    b1 = ckpt.append(e1)
    b2 = ckpt.append(e2)
    assert b1 > 0 and b2 > 0
    assert ckpt.path.stat().st_size == b1 + b2

    # Simulate sudden power loss leaving a partial JSON line at EOF.
    with ckpt.path.open("a", encoding="utf-8") as handle:
        handle.write("\n{\"frame_id\": \"img_2\", \"stat")

    reloaded = AtomicCheckpointer(tmp_path)
    with caplog.at_level(logging.WARNING):
        completed = reloaded.load_completed_frame_ids()

    assert completed == {"img_0", "img_1"}
    assert "line 4" in caplog.text


def test_insight_packer_georeferenced_geojson_and_sha256_integrity(
    tmp_path: Path,
) -> None:
    """682x682 alert emits valid RFC 7946 GeoJSON < 10 KB with verifiable payload_sha256."""
    prob = np.zeros((682, 682), dtype=np.float32)
    prob[100:220, 300:450] = 0.92
    prob[500:550, 50:120] = 0.85

    bbox = (89.0, 24.0, 89.5, 24.5)
    frame = _make_frame(bbox=bbox)
    inf = _make_inference(prob)
    verdict = _make_verdict()

    packer = InsightPacker(_make_config(tmp_path))
    alert_path, written_bytes = packer.write_flood_alert(frame, inf, verdict)

    assert alert_path.is_file()
    assert written_bytes == alert_path.stat().st_size
    assert written_bytes < 10_240

    doc = json.loads(alert_path.read_text(encoding="utf-8"))
    assert doc["type"] == "FeatureCollection"
    assert len(doc["features"]) == 2
    for feat in doc["features"]:
        assert feat["type"] == "Feature"
        geom = feat["geometry"]
        assert geom["type"] == "Polygon"
        ring = geom["coordinates"][0]
        assert len(ring) == 5
        assert ring[0] == ring[-1]
        for lon, lat in ring:
            assert bbox[0] <= lon <= bbox[2]
            assert bbox[1] <= lat <= bbox[3]

    recorded_hash = doc["properties"].pop("payload_sha256")
    recomputed = hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_hash == recomputed


def test_insight_packer_bbox_none_and_rejection_guards(tmp_path: Path) -> None:
    """Handles bbox=None cleanly and refuses failed Watchdog or mismatched frame_ids."""
    prob = np.zeros((16, 16), dtype=np.float32)
    prob[2:6, 4:10] = 0.9
    packer = InsightPacker(_make_config(tmp_path))

    path, _ = packer.write_flood_alert(
        _make_frame(hw=(16, 16), bbox=None), _make_inference(prob), _make_verdict()
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["features"][0]["geometry"] is None
    assert doc["features"][0]["properties"]["pixel_bbox"] == [2, 4, 6, 10]

    with pytest.raises(ValueError, match="Watchdog"):
        packer.write_flood_alert(
            _make_frame(hw=(16, 16)), _make_inference(prob), _make_verdict(passed=False)
        )
    with pytest.raises(ValueError, match="frame_id"):
        packer.write_flood_alert(
            _make_frame("a", hw=(16, 16)),
            _make_inference(prob, frame_id="b"),
            _make_verdict("a"),
        )


def test_insight_packer_filename_traversal_safety_and_uniqueness(tmp_path: Path) -> None:
    """Unsafe paths stay inside output_dir/alerts and similar IDs never collide."""
    prob = np.full((8, 8), 0.9, dtype=np.float32)
    packer = InsightPacker(_make_config(tmp_path))

    p1, _ = packer.write_flood_alert(
        _make_frame("../../etc/passwd", hw=(8, 8)),
        _make_inference(prob, frame_id="../../etc/passwd"),
        _make_verdict("../../etc/passwd"),
    )
    p2, _ = packer.write_flood_alert(
        _make_frame(".._.._etc_passwd", hw=(8, 8)),
        _make_inference(prob, frame_id=".._.._etc_passwd"),
        _make_verdict(".._.._etc_passwd"),
    )

    alerts_dir = (tmp_path / "alerts").resolve()
    assert p1.resolve().parent == alerts_dir
    assert p2.resolve().parent == alerts_dir
    assert p1 != p2


def test_insight_packer_telemetry_summary_and_atomic_write(tmp_path: Path) -> None:
    """Computes downlink_reduction_pct accurately and handles zero raw bytes safely."""
    packer = InsightPacker(_make_config(tmp_path))

    summary_path, size = packer.write_telemetry_summary(
        {
            "total_frames": 5,
            "total_raw_bytes": 10_000_000,
            "total_output_bytes": 2_000,
        }
    )
    assert summary_path == tmp_path / "telemetry_summary.json"
    assert size == summary_path.stat().st_size
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["downlink_reduction_pct"] == pytest.approx(99.98)

    zero_path, _ = packer.write_telemetry_summary(
        {"total_raw_bytes": 0, "total_output_bytes": 0}
    )
    assert json.loads(zero_path.read_text(encoding="utf-8"))["downlink_reduction_pct"] == 0.0

    # Verify atomic_write_json leaves no stray .tmp files behind.
    custom = tmp_path / "nested" / "meta.json"
    written = atomic_write_json(custom, {"ok": True})
    assert written == custom.stat().st_size
    assert list(custom.parent.glob("*.tmp")) == []
