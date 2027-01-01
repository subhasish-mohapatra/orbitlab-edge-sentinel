"""End-to-end integration tests exercising all 5 real pipeline layers together."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.onnx_engine import compute_file_sha256
from src.main import main as cli_main
from src.pipeline import EdgeSentinelPipeline
from src.schemas import (
    GatekeeperConfig,
    InferenceConfig,
    InputConfig,
    PipelineConfig,
    RuntimeConfig,
    WatchdogConfig,
)


def _make_config(
    data_dir: Path,
    output_dir: Path,
    model_path: Path,
    *,
    mode: str = "local",
    wall_clock_budget_sec: float = 1080.0,
    tile_size: int = 256,
    expected_sha256: str = "",
) -> PipelineConfig:
    """Build a PipelineConfig wired to temporary directories and ONNX model."""
    return PipelineConfig(
        runtime=RuntimeConfig(
            mode=mode,
            wall_clock_budget_sec=wall_clock_budget_sec,
            tile_size=tile_size,
            max_memory_mb=512,
        ),
        input=InputConfig(
            required_bands=("blue", "green", "red", "nir"),
            local_data_dir=str(data_dir),
            output_dir=str(output_dir),
        ),
        gatekeeper=GatekeeperConfig(
            min_sharpness_laplacian=25.0,
            max_cloud_fraction=0.85,
            max_bright_pixel_fraction=0.85,
        ),
        inference=InferenceConfig(
            model_path=str(model_path),
            expected_sha256=expected_sha256,
            use_gpu=False,
            flood_prob_threshold=0.5,
            alert_area_fraction_threshold=0.05,
        ),
        watchdog=WatchdogConfig(
            enable_double_check_on_alert=True,
            max_double_check_diff=0.02,
        ),
    )


def _write_sidecar(frame_path: Path, *, cloud_meta_pct: float = 5.0) -> None:
    """Write a realistic GeoJSON-compatible sidecar metadata JSON next to a frame."""
    meta = {
        "aoi_name": "delta_e2e",
        "capture_time_utc": "2027-01-01T02:00:00Z",
        "bbox": [89.0, 24.0, 89.4, 24.4],
        "cloud_meta_pct": cloud_meta_pct,
    }
    frame_path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


def _make_cloudy_frame(height: int = 300, width: int = 300) -> np.ndarray:
    """Construct a 92% bright cloud frame rejected by Layer 2 pixels + sharpness."""
    arr = np.full((4, height, width), 10000, dtype=np.uint16)
    dark_rows = max(1, int(height * 0.08))
    arr[:, :dark_rows, :] = 100
    return arr


def _make_clean_nonflood_frame(height: int = 300, width: int = 300) -> np.ndarray:
    """Construct a sharp, low-cloud land frame with green <= nir everywhere."""
    yy, xx = np.indices((height, width))
    blue = np.where(yy % 2 == 0, 500, 100)
    green = np.where(yy % 10 == 0, 500, 100)
    red = np.where(xx % 2 == 0, 500, 100)
    nir = np.where(yy % 2 == 0, 500, 100)
    return np.stack([blue, green, red, nir], axis=0).astype(np.uint16)


def _make_flood_frame(height: int = 300, width: int = 300) -> np.ndarray:
    """Construct a sharp, low-cloud flood frame where green >> nir on 75% of pixels."""
    yy, xx = np.indices((height, width))
    blue = np.where(yy % 2 == 0, 500, 100)
    green = np.where(yy % 4 != 0, 500, 100)
    red = np.where(xx % 2 == 0, 500, 100)
    nir = np.where(yy % 8 == 0, 500, 100)
    return np.stack([blue, green, red, nir], axis=0).astype(np.uint16)


class _PhysicalWaterMockSession:
    """Mock ort.InferenceSession running batch-1 tiles with optional SEU simulation."""

    def __init__(self, *, seu_on_pass_number: int | None = None) -> None:
        self._seu_on_pass_number = seu_on_pass_number
        self._flood_passes_seen = 0
        self._current_tile_idx = 0
        self.tile_calls: list[tuple[int, ...]] = []

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="image")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="probs")]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        assert output_names == ["probs"]
        batch = input_feed["image"]
        self.tile_calls.append(tuple(batch.shape))

        green = batch[:, 1:2, :, :]
        nir = batch[:, 3:4, :, :]
        water_mask = (green - nir) > 0.5
        is_flood_tile = bool(np.mean(water_mask) > 0.30)

        if self._current_tile_idx % 4 == 0 and is_flood_tile:
            self._flood_passes_seen += 1
        tile_in_pass = self._current_tile_idx % 4
        self._current_tile_idx += 1

        if (
            self._seu_on_pass_number is not None
            and self._flood_passes_seen == self._seu_on_pass_number
            and tile_in_pass == 0
        ):
            # Simulate silent mid-GPU SEU bit flip on second pass of SEU frame.
            probs = np.full((1, 1, batch.shape[2], batch.shape[3]), 0.05, dtype=np.float32)
            return [probs]

        probs = np.where(water_mask, 0.90, 0.05).astype(np.float32)
        return [probs]


def _install_mock_ort(
    monkeypatch: pytest.MonkeyPatch, session_factory: Any
) -> list[Any]:
    """Patch onnxruntime.InferenceSession and track created session instances."""
    created: list[Any] = []

    def _ctor(*args: Any, **kwargs: Any) -> Any:
        sess = session_factory(*args, **kwargs)
        created.append(sess)
        return sess

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", _ctor)
    return created


def _setup_mixed_4_frames(data_dir: Path) -> dict[str, Path]:
    """Create the 4-frame mixed test set on disk and return their paths."""
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "frame_01_cloudy": _make_cloudy_frame(),
        "frame_02_clean": _make_clean_nonflood_frame(),
        "frame_03_flood": _make_flood_frame(),
        "frame_04_seu": _make_flood_frame(),
    }
    paths: dict[str, Path] = {}
    for name, arr in frames.items():
        path = data_dir / f"{name}.npy"
        np.save(path, arr)
        _write_sidecar(path)
        paths[name] = path
    return paths


def test_e2e_mixed_four_frames_and_crash_reboot_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs all 5 real layers on 4 mixed frames, then resumes and skips all 4."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "flood.onnx"
    model_path.write_bytes(b"real-e2e-onnx-payload")
    frame_paths = _setup_mixed_4_frames(data_dir)
    expected_raw = sum(p.stat().st_size for p in frame_paths.values())

    # Frame 3 runs passes 1 & 2 (clean double-check); Frame 4 SEU happens on flood pass 4.
    sessions = _install_mock_ort(
        monkeypatch, lambda *a, **kw: _PhysicalWaterMockSession(seu_on_pass_number=4)
    )
    cfg = _make_config(data_dir, output_dir, model_path)
    summary = EdgeSentinelPipeline(cfg).run()

    assert len(sessions) == 1
    # Frame 1: 0 tiles, Frame 2: 4 tiles, Frame 3: 8 tiles (rerun), Frame 4: 8 tiles (rerun).
    assert len(sessions[0].tile_calls) == 20
    assert summary["mode"] == "local"
    assert summary["frames_seen"] == 4
    assert summary["frames_skipped_checkpoint"] == 0
    assert summary["frames_rejected_gatekeeper"] == 1
    assert summary["frames_inferred"] == 3
    assert summary["frames_watchdog_failed"] == 1
    assert summary["alerts_emitted"] == 1
    assert summary["budget_exhausted"] is False
    assert summary["aborted_weight_corruption"] is False
    assert summary["total_raw_bytes"] == expected_raw
    assert summary["total_output_bytes"] > 0
    assert summary["total_inference_ms"] >= 0.0
    assert summary["wall_clock_elapsed_sec"] >= 0.0
    assert summary["peak_ram_mb"] > 0.0
    assert summary["execution_provider"] == "CPUExecutionProvider"

    alert_files = list((output_dir / "alerts").glob("*.geojson"))
    assert len(alert_files) == 1
    assert alert_files[0].name.startswith("frame_03_flood_")
    alert_size = alert_files[0].stat().st_size
    assert alert_size < 10_240
    assert summary["total_output_bytes"] == alert_size

    alert_doc = json.loads(alert_files[0].read_text(encoding="utf-8"))
    assert alert_doc["type"] == "FeatureCollection"
    assert alert_doc["properties"]["frame_id"] == "frame_03_flood"
    assert alert_doc["properties"]["double_check_ran"] is True
    assert alert_doc["properties"]["double_check_max_diff"] == pytest.approx(0.0)
    recorded_sha = alert_doc["properties"].pop("payload_sha256")
    recomputed_sha = hashlib.sha256(
        json.dumps(alert_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_sha == recomputed_sha

    ckpt_lines = (output_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ckpt_lines) == 4
    ckpt_records = [json.loads(line) for line in ckpt_lines]
    assert [rec["frame_id"] for rec in ckpt_records] == [
        "frame_01_cloudy",
        "frame_02_clean",
        "frame_03_flood",
        "frame_04_seu",
    ]
    assert [rec["status"] for rec in ckpt_records] == [
        "rejected_gatekeeper",
        "clean",
        "alert",
        "watchdog_failed",
    ]

    telemetry_doc = json.loads(
        (output_dir / "telemetry_summary.json").read_text(encoding="utf-8")
    )
    assert telemetry_doc["alerts_emitted"] == 1
    assert telemetry_doc["downlink_reduction_pct"] > 99.0

    # Crash/reboot resume: re-running skips all 4 frames and never invokes ONNX.
    resume_sessions = _install_mock_ort(
        monkeypatch, lambda *a, **kw: _PhysicalWaterMockSession()
    )
    resume_summary = EdgeSentinelPipeline(cfg).run()
    assert len(resume_sessions[0].tile_calls) == 0
    assert resume_summary["frames_seen"] == 4
    assert resume_summary["frames_skipped_checkpoint"] == 4
    assert resume_summary["frames_inferred"] == 0
    assert resume_summary["alerts_emitted"] == 0


def test_e2e_wall_clock_budget_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic fake clock halts pipeline cleanly when budget expires mid-pass."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "flood.onnx"
    model_path.write_bytes(b"budget-test-onnx")
    data_dir.mkdir(parents=True)

    for idx in range(3):
        p = data_dir / f"frame_{idx:02d}.npy"
        np.save(p, _make_clean_nonflood_frame())
        _write_sidecar(p)

    now = {"sec": 100.0}

    class _ClockAdvancingSession(_PhysicalWaterMockSession):
        def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            now["sec"] = 115.0  # exceeds 10.0s budget during frame 0
            return super().run(output_names, input_feed)

    _install_mock_ort(monkeypatch, lambda *a, **kw: _ClockAdvancingSession())
    cfg = _make_config(data_dir, output_dir, model_path, wall_clock_budget_sec=10.0)
    summary = EdgeSentinelPipeline(cfg, clock_fn=lambda: now["sec"]).run()

    assert summary["budget_exhausted"] is True
    assert summary["aborted_weight_corruption"] is False
    assert summary["frames_inferred"] == 1
    assert summary["wall_clock_elapsed_sec"] == pytest.approx(15.0)
    telemetry = json.loads(
        (output_dir / "telemetry_summary.json").read_text(encoding="utf-8")
    )
    assert telemetry["budget_exhausted"] is True
    assert telemetry["frames_inferred"] == 1


def test_e2e_weight_corruption_fail_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Tampering with .onnx before inference fails stop immediately and logs error."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    model_path = tmp_path / "flood.onnx"
    model_path.write_bytes(b"clean-orbital-weights")
    expected_sha = compute_file_sha256(model_path)
    data_dir.mkdir(parents=True)

    for idx in range(3):
        p = data_dir / f"flood_{idx:02d}.npy"
        np.save(p, _make_flood_frame())
        _write_sidecar(p)

    sessions = _install_mock_ort(
        monkeypatch, lambda *a, **kw: _PhysicalWaterMockSession()
    )
    cfg = _make_config(data_dir, output_dir, model_path, expected_sha256=expected_sha)
    pipeline = EdgeSentinelPipeline(cfg)

    # Simulate radiation corruption / tampering on disk right before inference runs.
    model_path.write_bytes(b"corrupted-orbital-weights")
    with caplog.at_level(logging.ERROR):
        summary = pipeline.run()

    assert summary["aborted_weight_corruption"] is True
    assert summary["frames_watchdog_failed"] == 1
    assert summary["frames_inferred"] == 1
    assert summary["alerts_emitted"] == 0
    assert len(sessions[0].tile_calls) == 4  # stopped after frame 0 without rerun
    assert "model_checksum_mismatch" in caplog.text
    assert not list((output_dir / "alerts").glob("*.geojson")) if (output_dir / "alerts").exists() else True


def test_orbitlab_output_dir_resolution_and_cli_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies OrbitLab ILC_OUTPUT_DIR precedence and python3 -m src.main CLI."""
    data_dir = tmp_path / "data"
    cfg_output = tmp_path / "cfg_results"
    env_output = tmp_path / "ilc_env_results"
    loader_output = tmp_path / "loader_results"
    model_path = tmp_path / "flood.onnx"
    model_path.write_bytes(b"cli-test-onnx")
    data_dir.mkdir(parents=True)
    np.save(data_dir / "clean_01.npy", _make_clean_nonflood_frame())

    _install_mock_ort(monkeypatch, lambda *a, **kw: _PhysicalWaterMockSession())

    # 1) OrbitLab mode respects ILC_OUTPUT_DIR over loader and config.
    monkeypatch.setenv("ILC_OUTPUT_DIR", str(env_output))
    dummy_adapter = SimpleNamespace(
        _loader=SimpleNamespace(output_dir=str(loader_output)),
        stream_frames=lambda: iter(()),
    )
    orbitlab_cfg = _make_config(data_dir, cfg_output, model_path, mode="orbitlab")
    assert EdgeSentinelPipeline(orbitlab_cfg, adapter=dummy_adapter).output_dir == env_output

    # 2) Without ILC_OUTPUT_DIR, OrbitLab uses loader.output_dir before config fallback.
    monkeypatch.delenv("ILC_OUTPUT_DIR", raising=False)
    assert EdgeSentinelPipeline(orbitlab_cfg, adapter=dummy_adapter).output_dir == loader_output
    no_loader_adapter = SimpleNamespace(stream_frames=lambda: iter(()))
    assert EdgeSentinelPipeline(orbitlab_cfg, adapter=no_loader_adapter).output_dir == cfg_output

    # 3) CLI main() returns 0 on clean pass and 1 on weight corruption abort.
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "runtime:",
                '  mode: "local"',
                "  wall_clock_budget_sec: 120",
                "  tile_size: 256",
                "  max_memory_mb: 512",
                "input:",
                '  required_bands: ["blue", "green", "red", "nir"]',
                f'  local_data_dir: "{data_dir}"',
                f'  output_dir: "{cfg_output}"',
                "gatekeeper:",
                "  min_sharpness_laplacian: 25.0",
                "  max_cloud_fraction: 0.85",
                "  max_bright_pixel_fraction: 0.85",
                "inference:",
                f'  model_path: "{model_path}"',
                f'  expected_sha256: "{compute_file_sha256(model_path)}"',
                "  use_gpu: false",
                "  flood_prob_threshold: 0.5",
                "  alert_area_fraction_threshold: 0.05",
                "watchdog:",
                "  enable_double_check_on_alert: true",
                "  max_double_check_diff: 0.02",
            ]
        ),
        encoding="utf-8",
    )
    assert cli_main(["--config", str(yaml_path)]) == 0

    model_path.write_bytes(b"corrupted-for-cli-exit-code")
    np.save(data_dir / "clean_02.npy", _make_clean_nonflood_frame())
    assert cli_main(["--config", str(yaml_path)]) == 1

    proc = subprocess.run(
        [sys.executable, "-m", "src.main", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--config" in proc.stdout
