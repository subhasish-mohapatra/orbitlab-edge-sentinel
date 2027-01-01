"""Fast end-to-end smoke test for Sen1Floods11 fetcher, training, ONNX, and Layers 3-4."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.normalizer import normalize_frame_chw_with_bounds
from src.inference.onnx_engine import OnnxFloodEngine
from src.schemas import (
    FramePacket,
    InferenceConfig,
    PipelineConfig,
    load_config,
)
from src.watchdog.integrity_guard import IntegrityWatchdog
from training.fetch_sen1floods11 import fetch_dataset
from training.train_flood_model import train_and_export

logger = logging.getLogger(__name__)


def _verify_fetched_dataset(data_dir: Path, expected_per_split: int) -> None:
    """Validate manifest, 4-band uint16 chips, int8 labels, bboxes, and zero leftover TIFFs."""
    leftover_tifs = list(data_dir.rglob("*.tif")) + list(data_dir.rglob("*.tiff"))
    if leftover_tifs:
        raise AssertionError(f"Found leftover raw GeoTIFFs: {leftover_tifs}")

    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise AssertionError(f"Missing manifest.json at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for split_name in ("train", "val", "test", "bolivia"):
        items = manifest["splits"].get(split_name, [])
        if len(items) != expected_per_split:
            raise AssertionError(
                f"Split '{split_name}' count {len(items)} != {expected_per_split}"
            )
        for item in items:
            bbox = item["bbox"]
            if len(bbox) != 4 or not all(np.isfinite(bbox)):
                raise AssertionError(f"Invalid bbox in {item}: {bbox}")
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                raise AssertionError(f"Malformed bbox ordering in {item}: {bbox}")
            npz_path = data_dir / item["file"]
            with np.load(npz_path, allow_pickle=False) as chip:
                img, lbl = chip["image"], chip["label"]
                if img.shape != (4, 512, 512) or img.dtype != np.uint16:
                    raise AssertionError(f"Unexpected image array in {npz_path}: {img.shape} {img.dtype}")
                if lbl.shape != (512, 512) or lbl.dtype != np.int8:
                    raise AssertionError(f"Unexpected label array in {npz_path}: {lbl.shape} {lbl.dtype}")
                if not set(np.unique(lbl).tolist()).issubset({-1, 0, 1}):
                    raise AssertionError(f"Unexpected label values in {npz_path}")


def _make_smoke_frame(flight_cfg: PipelineConfig) -> FramePacket:
    """Create a normalized (4, 682, 682) FramePacket matching Layer 1 output."""
    rng = np.random.default_rng(7)
    raw_682 = rng.integers(200, 4500, size=(4, 682, 682), dtype=np.uint16)
    norm_chw, bounds = normalize_frame_chw_with_bounds(raw_682)
    return FramePacket(
        frame_id="smoke_682",
        aoi_name="smoke_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=norm_chw,
        band_names=flight_cfg.input.required_bands,
        bbox=(-1.15, 9.42, -1.10, 9.47),
        raw_bytes=int(raw_682.nbytes),
        cloud_meta_pct=5.0,
        band_scale_bounds=bounds,
    )


def _verify_flight_engine_and_watchdog(
    base_cfg: PipelineConfig, onnx_path: Path, expected_sha256: str
) -> dict[str, object]:
    """Run exported ONNX inside real OnnxFloodEngine (4x682x682) and IntegrityWatchdog."""
    flight_cfg = PipelineConfig(
        runtime=base_cfg.runtime,
        input=base_cfg.input,
        gatekeeper=base_cfg.gatekeeper,
        inference=InferenceConfig(
            model_path=str(onnx_path),
            expected_sha256=expected_sha256,
            use_gpu=False,
            flood_prob_threshold=base_cfg.inference.flood_prob_threshold,
            alert_area_fraction_threshold=0.0,
        ),
        watchdog=base_cfg.watchdog,
        enrichment=base_cfg.enrichment,
    )
    frame = _make_smoke_frame(flight_cfg)
    engine = OnnxFloodEngine(flight_cfg)
    result = engine.predict(frame)
    if result.prob_map_hw.shape != (682, 682) or result.prob_map_hw.dtype != np.float32:
        raise AssertionError(f"Unexpected OnnxFloodEngine output: {result.prob_map_hw.shape}")
    if not np.all(np.isfinite(result.prob_map_hw)):
        raise AssertionError("OnnxFloodEngine output has NaN/Inf")

    verdict = IntegrityWatchdog(flight_cfg).verify(
        frame, result, engine.model_path, rerun_fn=engine.predict
    )
    if not (verdict.passed and verdict.weight_checksum_ok and verdict.output_sanity_ok):
        raise AssertionError(f"IntegrityWatchdog rejected smoke ONNX: {verdict}")

    return {
        "provider": engine.execution_provider,
        "latency_ms": round(result.latency_ms, 2),
        "prob_min": round(float(result.prob_map_hw.min()), 4),
        "prob_max": round(float(result.prob_map_hw.max()), 4),
        "watchdog_double_check_ran": verdict.double_check_ran,
        "watchdog_max_diff": verdict.double_check_max_diff,
    }


def _smoke_train_and_verify(cfg: PipelineConfig, data_dir: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Run 1-epoch smoke train + ONNX export to temp dir and validate Layers 3-4."""
    with tempfile.TemporaryDirectory(prefix="smoke_train_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        onnx_path = tmp_root / "smoke_flood_unet.onnx"
        train_summary = train_and_export(
            cfg,
            data_dir=data_dir,
            onnx_output_path=onnx_path,
            metrics_path=tmp_root / "smoke_metrics.json",
            model_manifest_path=tmp_root / "smoke_manifest.json",
            epochs=1,
            batch_size=2,
            num_workers=0,
        )
        leftover_pts = list(tmp_root.rglob("*.pt")) + list(tmp_root.rglob("*.pth"))
        if leftover_pts:
            raise AssertionError(f"Found leftover checkpoint files: {leftover_pts}")
        export_info = train_summary["export"]
        if export_info["size_mb"] >= 10.0:
            raise AssertionError(f"ONNX size {export_info['size_mb']} MB >= 10 MB")
        flight_info = _verify_flight_engine_and_watchdog(
            cfg, onnx_path, export_info["sha256"]
        )
    return export_info, flight_info


def run_smoke_test() -> None:
    """Execute full smoke pipeline: real GCS fetch -> 1-epoch train -> Layer 3 & 4 check."""
    started = time.perf_counter()
    cfg = load_config("config/pipeline.yaml")
    data_dir = Path("data/sen1floods11_4band")

    fetch_summary = fetch_dataset(
        output_dir=data_dir,
        splits=("train", "val", "test", "bolivia"),
        max_per_split=2,
    )
    _verify_fetched_dataset(data_dir, expected_per_split=2)
    export_info, flight_info = _smoke_train_and_verify(cfg, data_dir)
    elapsed = round(time.perf_counter() - started, 2)
    print(
        json.dumps(
            {
                "status": "PASS",
                "elapsed_sec": elapsed,
                "fetch": fetch_summary,
                "export": export_info,
                "flight_verification": flight_info,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run_smoke_test()
