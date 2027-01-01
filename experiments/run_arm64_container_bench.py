"""Task 11 unmocked linux/arm64 container benchmark across real + chaos frames."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "sen1floods11_4band"
MODELS_DIR = REPO_ROOT / "models"
CONFIG_PATH = REPO_ROOT / "config" / "pipeline.yaml"
REPORT_PATH = REPO_ROOT / "experiments" / "arm64_container_bench.json"
SAMPLE_ALERT_PATH = REPO_ROOT / "experiments" / "sample_real_alert.geojson"
IMAGE_TAG = "orbitlab-edge-sentinel:dev"
RAW_4BAND_UINT16_BYTES = 4 * 512 * 512 * 2


def _select_split_flood_chips(
    entries: list[dict[str, Any]], split_name: str, count: int = 2
) -> list[dict[str, Any]]:
    """Select real non-zero high-water flood chips with valid surrounding land."""
    candidates: list[tuple[float, dict[str, Any]]] = []
    for entry in entries:
        with np.load(DATA_DIR / entry["file"], allow_pickle=False) as payload:
            img = payload["image"]
            lbl = payload["label"]
        if int(np.ptp(img)) <= 0:
            continue
        valid = lbl >= 0
        valid_frac = float(np.mean(valid))
        if valid_frac < 0.50:
            continue
        water_frac = float(np.sum((lbl == 1) & valid) / max(1, int(np.sum(valid))))
        if 0.15 <= water_frac <= 0.80:
            candidates.append((water_frac * valid_frac, entry))
    candidates.sort(key=lambda item: -item[0])
    if len(candidates) < count:
        raise RuntimeError(f"Insufficient flood candidates in split '{split_name}'")
    return [item[1] for item in candidates[:count]]


def _select_real_chips(
    manifest: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    """Select Mekong + India test chips and top 2 bolivia holdout chips."""
    test_entries = manifest["splits"]["test"]
    mekong = _select_split_flood_chips(
        [e for e in test_entries if e["chip_id"].startswith("Mekong_")], "test", 1
    )
    india = _select_split_flood_chips(
        [e for e in test_entries if e["chip_id"].startswith("India_")], "test", 1
    )
    bolivia = _select_split_flood_chips(manifest["splits"]["bolivia"], "bolivia", 2)
    return [
        ("test", mekong[0]),
        ("test", india[0]),
        ("bolivia", bolivia[0]),
        ("bolivia", bolivia[1]),
    ]


def _export_real_chips(
    manifest: dict[str, Any], pass_dir: Path
) -> list[dict[str, Any]]:
    """Export 2 test (Mekong + India) and 2 bolivia real chips as .npy + .json sidecars."""
    exported: list[dict[str, Any]] = []
    for split_name, entry in _select_real_chips(manifest):
        with np.load(DATA_DIR / entry["file"], allow_pickle=False) as payload:
            raw_chw = payload["image"]
        stem = entry["chip_id"]
        npy_path = pass_dir / f"{stem}.npy"
        np.save(npy_path, raw_chw, allow_pickle=False)
        sidecar = {
            "aoi_name": f"{split_name}_{stem}",
            "bbox": entry["bbox"],
            "capture_time_utc": "2027-01-01T12:00:00Z",
        }
        (pass_dir / f"{stem}.json").write_text(
            json.dumps(sidecar), encoding="utf-8"
        )
        exported.append(
            {
                "chip_id": stem,
                "split": split_name,
                "bbox": entry["bbox"],
                "npy_bytes": int(npy_path.stat().st_size),
                "raw_payload_bytes": int(raw_chw.nbytes),
            }
        )
    return exported


def _write_chaos_frames(pass_dir: Path) -> list[dict[str, str]]:
    """Create cloudy, motion-blurred flat, and 0-byte corrupt chaos inputs."""
    rng = np.random.default_rng(42)
    cloudy = rng.integers(9500, 10500, size=(4, 512, 512), dtype=np.uint16)
    np.save(pass_dir / "chaos_01_cloudy.npy", cloudy, allow_pickle=False)
    (pass_dir / "chaos_01_cloudy.json").write_text(
        json.dumps({"aoi_name": "chaos_cloudy", "cloud_meta_pct": 94.0}),
        encoding="utf-8",
    )

    ramp = np.broadcast_to(
        (400 + np.arange(512, dtype=np.uint16))[None, None, :], (4, 512, 512)
    ).copy()
    np.save(pass_dir / "chaos_02_blurred_flat.npy", ramp, allow_pickle=False)
    (pass_dir / "chaos_02_blurred_flat.json").write_text(
        json.dumps({"aoi_name": "chaos_blurred_flat"}), encoding="utf-8"
    )

    (pass_dir / "chaos_03_corrupt_zero_byte.npy").write_bytes(b"")
    return [
        {"file": "chaos_01_cloudy.npy", "expected": "rejected_gatekeeper_cloud"},
        {"file": "chaos_02_blurred_flat.npy", "expected": "rejected_gatekeeper_blur"},
        {"file": "chaos_03_corrupt_zero_byte.npy", "expected": "skipped_layer1_corrupt"},
    ]


def _write_bench_config(cfg_path: Path, pinned_sha256: str) -> None:
    """Create temporary container config YAML using real thresholds from pipeline.yaml."""
    raw_cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw_cfg["runtime"]["mode"] = "local"
    raw_cfg["input"]["local_data_dir"] = "/tmp/pass_in"
    raw_cfg["input"]["output_dir"] = "/tmp/pass_out"
    raw_cfg["inference"]["use_gpu"] = False
    raw_cfg["inference"]["model_path"] = "/workspace/models/flood_unet_mobilenet.onnx"
    raw_cfg["inference"]["expected_sha256"] = pinned_sha256
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")


def _verify_container_uname_aarch64() -> str:
    """Run uname -m inside orbitlab-edge-sentinel:dev and assert aarch64."""
    proc = subprocess.run(
        ["docker", "run", "--rm", IMAGE_TAG, "uname", "-m"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if "aarch64" not in lines:
        raise RuntimeError(f"Expected aarch64 in uname -m output, got {lines}")
    return "aarch64"


def _grant_host_read_access(out_dir: Path) -> None:
    """Make container-written 0600 atomic JSON files readable by host verifier."""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:/tmp/pass_out",
            IMAGE_TAG,
            "chmod",
            "-R",
            "a+rX",
            "/tmp/pass_out",
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def _run_container_pass(
    pass_dir: Path, out_dir: Path, cfg_path: Path
) -> dict[str, Any]:
    """Execute unmocked python3 -m src.main inside orbitlab-edge-sentinel:dev."""
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{MODELS_DIR}:/workspace/models:ro",
        "-v", f"{pass_dir}:/tmp/pass_in:ro",
        "-v", f"{out_dir}:/tmp/pass_out",
        "-v", f"{cfg_path}:/tmp/bench_config.yaml:ro",
        IMAGE_TAG,
        "python3", "-m", "src.main", "--config", "/tmp/bench_config.yaml",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_sec = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Container pass failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return {
        "returncode": proc.returncode,
        "host_wall_sec": elapsed_sec,
        "stderr_tail": proc.stderr.strip().splitlines()[-10:],
    }


def _verify_single_alert(alert_path: Path, pinned_sha256: str) -> dict[str, Any]:
    """Independently verify payload_sha256, byte compression, and spectral enrichment."""
    raw_bytes = alert_path.read_bytes()
    alert_size = len(raw_bytes)
    payload = json.loads(raw_bytes.decode("utf-8"))
    props = payload["properties"]
    actual_sig = props["payload_sha256"]

    unsigned = deepcopy(payload)
    unsigned["properties"].pop("payload_sha256")
    canonical = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    expected_sig = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert actual_sig == expected_sig, f"payload_sha256 mismatch on {alert_path.name}"
    assert props["model_sha256"] == pinned_sha256
    assert props["double_check_ran"] is True

    enrich = props["spectral_enrichment"]
    assert enrich["enabled"] is True and enrich["radiometric_reconstructed"] is True
    indices = enrich["indices"]
    assert indices["ndwi"]["status"] == "ok"
    assert indices["ndvi"]["status"] == "ok"
    assert indices["turbidity_red_green"]["status"] == "ok"
    assert indices["mndwi"]["status"] == "skipped_missing_bands"

    return {
        "filename": alert_path.name,
        "frame_id": props["frame_id"],
        "aoi_name": props["aoi_name"],
        "flood_fraction": props["flood_fraction"],
        "alert_bytes": alert_size,
        "raw_4band_uint16_bytes": RAW_4BAND_UINT16_BYTES,
        "compression_ratio_vs_uint16": round(RAW_4BAND_UINT16_BYTES / alert_size, 2),
        "bandwidth_reduction_pct": round(
            (1.0 - alert_size / RAW_4BAND_UINT16_BYTES) * 100.0, 4
        ),
        "payload_sha256_verified": True,
        "payload_sha256": actual_sig,
        "feature_count": len(payload["features"]),
        "spectral_enrichment": enrich,
    }


def _read_checkpoint_entries(checkpoint_path: Path) -> list[dict[str, Any]]:
    """Read all JSONL entries from checkpoint.jsonl."""
    return [
        json.loads(line)
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _verify_outputs_and_copy_sample(
    out_dir: Path, pinned_sha256: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read Run 1 outputs, verify all alerts, and copy one real alert to experiments/."""
    telemetry = json.loads((out_dir / "telemetry_summary.json").read_text(encoding="utf-8"))
    checkpoints = _read_checkpoint_entries(out_dir / "checkpoint.jsonl")
    alert_paths = sorted((out_dir / "alerts").glob("*.geojson"))
    alerts_meta = [_verify_single_alert(path, pinned_sha256) for path in alert_paths]
    if not alert_paths:
        raise RuntimeError("Expected at least one generated GeoJSON alert")

    best_idx = max(range(len(alerts_meta)), key=lambda idx: alerts_meta[idx]["flood_fraction"])
    shutil.copy2(alert_paths[best_idx], SAMPLE_ALERT_PATH)
    return telemetry, checkpoints, alerts_meta


def _build_bench_report(
    uname_machine: str,
    pinned_sha256: str,
    exported_chips: list[dict[str, Any]],
    chaos_frames: list[dict[str, str]],
    run1_exec: dict[str, Any],
    run1_telemetry: dict[str, Any],
    run1_ckpt: list[dict[str, Any]],
    alerts_meta: list[dict[str, Any]],
    run2_exec: dict[str, Any],
    run2_telemetry: dict[str, Any],
    run2_ckpt: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble verified Run 1 and Run 2 arm64 container benchmark report."""
    total_alert_bytes = sum(item["alert_bytes"] for item in alerts_meta)
    total_raw_uint16 = len(alerts_meta) * RAW_4BAND_UINT16_BYTES
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "container_image": IMAGE_TAG,
        "container_uname_m": uname_machine,
        "pinned_model_sha256": pinned_sha256,
        "real_chips": exported_chips,
        "chaos_frames": chaos_frames,
        "run1_cold_pass": {
            "exec": run1_exec,
            "telemetry_summary": run1_telemetry,
            "checkpoint_entries": run1_ckpt,
            "alerts": alerts_meta,
            "aggregate_compression_vs_4band_uint16": {
                "alert_count": len(alerts_meta),
                "total_raw_uint16_bytes": total_raw_uint16,
                "total_alert_bytes": total_alert_bytes,
                "compression_ratio": round(total_raw_uint16 / total_alert_bytes, 2),
                "bandwidth_reduction_pct": round(
                    (1.0 - total_alert_bytes / total_raw_uint16) * 100.0, 4
                ),
            },
        },
        "run2_checkpoint_resume": {
            "exec": run2_exec,
            "telemetry_summary": run2_telemetry,
            "checkpoint_line_count": len(run2_ckpt),
        },
        "sample_alert_copied_to": str(SAMPLE_ALERT_PATH.relative_to(REPO_ROOT)),
    }


def _assert_pass_invariants(
    run1_telemetry: dict[str, Any],
    run1_ckpt: list[dict[str, Any]],
    run2_telemetry: dict[str, Any],
    run2_ckpt: list[dict[str, Any]],
) -> None:
    """Verify Run 1 execution counts and Run 2 checkpoint-resume counts."""
    assert run1_telemetry["frames_seen"] == 6
    assert run1_telemetry["frames_rejected_gatekeeper"] == 2
    assert run1_telemetry["frames_inferred"] == 4
    assert run2_telemetry["frames_seen"] == 6
    assert run2_telemetry["frames_skipped_checkpoint"] == 6
    assert run2_telemetry["frames_inferred"] == 0
    assert run2_telemetry["alerts_emitted"] == 0
    assert len(run2_ckpt) == len(run1_ckpt)


def main() -> None:
    """Run unmocked Run 1 + Run 2 inside linux/arm64 container and write benchmark JSON."""
    model_manifest = json.loads(
        (MODELS_DIR / "model_manifest.json").read_text(encoding="utf-8")
    )
    dataset_manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    pinned_sha256 = model_manifest["sha256"]
    uname_machine = _verify_container_uname_aarch64()

    with tempfile.TemporaryDirectory(prefix="arm64_bench_") as tmp_dir:
        root = Path(tmp_dir)
        pass_dir, out_dir = root / "pass_in", root / "pass_out"
        pass_dir.mkdir()
        (out_dir / "alerts").mkdir(parents=True)
        cfg_path = root / "bench_config.yaml"

        exported_chips = _export_real_chips(dataset_manifest, pass_dir)
        chaos_frames = _write_chaos_frames(pass_dir)
        _write_bench_config(cfg_path, pinned_sha256)

        run1_exec = _run_container_pass(pass_dir, out_dir, cfg_path)
        _grant_host_read_access(out_dir)
        run1_telemetry, run1_ckpt, alerts_meta = _verify_outputs_and_copy_sample(
            out_dir, pinned_sha256
        )
        run2_exec = _run_container_pass(pass_dir, out_dir, cfg_path)
        _grant_host_read_access(out_dir)
        run2_telemetry = json.loads(
            (out_dir / "telemetry_summary.json").read_text(encoding="utf-8")
        )
        run2_ckpt = _read_checkpoint_entries(out_dir / "checkpoint.jsonl")

    _assert_pass_invariants(run1_telemetry, run1_ckpt, run2_telemetry, run2_ckpt)
    report = _build_bench_report(
        uname_machine,
        pinned_sha256,
        exported_chips,
        chaos_frames,
        run1_exec,
        run1_telemetry,
        run1_ckpt,
        alerts_meta,
        run2_exec,
        run2_telemetry,
        run2_ckpt,
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
