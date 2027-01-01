"""Task 11 Benchmark A & B: CubeSat sensor degradation stress suite and SEU verification."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.normalizer import normalize_frame_chw_with_bounds
from src.gatekeeper.quality_filter import FrameGatekeeper
from src.inference.onnx_engine import OnnxFloodEngine, compute_file_sha256
from src.output.spectral_enrichment import compute_spectral_enrichment
from src.pipeline import EdgeSentinelPipeline
from src.schemas import FramePacket, InferenceResult, PipelineConfig, load_config

SEED = 42
MODEL_MANIFEST_PATH = REPO_ROOT / "models" / "model_manifest.json"
DATA_DIR = REPO_ROOT / "data" / "sen1floods11_4band"
CONFIG_PATH = REPO_ROOT / "config" / "pipeline.yaml"
OUTPUT_JSON_PATH = REPO_ROOT / "experiments" / "stress_suite_results.json"


def _bilinear_upsample_2x(low_chw: np.ndarray) -> np.ndarray:
    """Upsample a (C, H, W) float32 array 2x with half-pixel bilinear weights."""
    padded = np.pad(low_chw, ((0, 0), (1, 1), (1, 1)), mode="edge")
    tl = padded[:, :-1, :-1]
    tr = padded[:, :-1, 1:]
    bl = padded[:, 1:, :-1]
    br = padded[:, 1:, 1:]
    _, h, w = low_chw.shape
    out = np.empty((low_chw.shape[0], h * 2, w * 2), dtype=np.float32)
    out[:, 0::2, 0::2] = (9 * tl[:, :h, :w] + 3 * tr[:, :h, :w] + 3 * bl[:, :h, :w] + br[:, :h, :w]) / 16.0
    out[:, 0::2, 1::2] = (3 * tl[:, :h, 1:] + 9 * tr[:, :h, 1:] + bl[:, :h, 1:] + 3 * br[:, :h, 1:]) / 16.0
    out[:, 1::2, 0::2] = (3 * tl[:, 1:, :w] + tr[:, 1:, :w] + 9 * bl[:, 1:, :w] + 3 * br[:, 1:, :w]) / 16.0
    out[:, 1::2, 1::2] = (tl[:, 1:, 1:] + 3 * tr[:, 1:, 1:] + 3 * bl[:, 1:, 1:] + 9 * br[:, 1:, 1:]) / 16.0
    return out


def _apply_mtf_softening_2x(img_chw: np.ndarray, alpha: float) -> np.ndarray:
    """Blend original image with 2x bilinear down/upsampled optical softening."""
    down = 0.25 * (
        img_chw[:, 0::2, 0::2]
        + img_chw[:, 0::2, 1::2]
        + img_chw[:, 1::2, 0::2]
        + img_chw[:, 1::2, 1::2]
    )
    up = _bilinear_upsample_2x(down.astype(np.float32))
    return (1.0 - alpha) * img_chw + alpha * up


def _apply_motion_blur_1d(img_chw: np.ndarray, kernel_px: int = 5) -> np.ndarray:
    """Apply directional 1D along-track box motion blur with edge padding."""
    pad = kernel_px // 2
    padded = np.pad(img_chw, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    acc = np.zeros_like(img_chw, dtype=np.float32)
    height = img_chw.shape[1]
    for offset in range(kernel_px):
        acc += padded[:, offset : offset + height, :]
    return acc / float(kernel_px)


def _apply_shot_and_read_noise(
    img_chw: np.ndarray,
    rng: np.random.Generator,
    *,
    photon_scale: float,
    read_noise_std: float,
) -> np.ndarray:
    """Inject Poisson photon shot noise and Gaussian read noise in DN units."""
    lam = np.clip(img_chw, 0.0, None) * np.float32(photon_scale)
    shot = rng.poisson(lam).astype(np.float32) / np.float32(photon_scale)
    read = rng.normal(0.0, read_noise_std, size=img_chw.shape).astype(np.float32)
    return np.clip(shot + read, 0.0, 65535.0).astype(np.float32)


def _degrade_moderate_cubesat(
    raw_chw: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Apply unseen moderate CubeSat degradations before Layer 1 normalization."""
    img = _apply_mtf_softening_2x(raw_chw.astype(np.float32), alpha=0.35)
    drift = rng.uniform(0.85, 1.15, size=(img.shape[0], 1, 1)).astype(np.float32)
    stripe = (
        1.0 + rng.uniform(-0.025, 0.025, size=(img.shape[0], 1, img.shape[2]))
    ).astype(np.float32)
    img = img * drift * stripe
    return _apply_shot_and_read_noise(
        img, rng, photon_scale=0.25, read_noise_std=30.0
    )


def _degrade_severe_cubesat(
    raw_chw: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Apply unseen severe CubeSat degradations before Layer 1 normalization."""
    img = _apply_motion_blur_1d(raw_chw.astype(np.float32), kernel_px=5)
    drift = rng.uniform(0.70, 1.30, size=(img.shape[0], 1, 1)).astype(np.float32)
    stripe = (
        1.0 + rng.uniform(-0.06, 0.06, size=(img.shape[0], 1, img.shape[2]))
    ).astype(np.float32)
    img = img * drift * stripe
    img = _apply_shot_and_read_noise(
        img, rng, photon_scale=0.05, read_noise_std=80.0
    )
    dead_col, hot_col = rng.choice(img.shape[2], size=2, replace=False)
    img[:, :, int(dead_col)] = 0.0
    img[:, :, int(hot_col)] = 65535.0
    return img


def _load_manifest_and_verify_zero_overlap() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load dataset + model manifests and verify zero train/eval chip overlap."""
    model_manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    dataset_manifest = json.loads(
        (DATA_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    splits = dataset_manifest["splits"]
    train_ids = {entry["chip_id"] for entry in splits["train"]}
    test_ids = {entry["chip_id"] for entry in splits["test"]}
    bolivia_ids = {entry["chip_id"] for entry in splits["bolivia"]}
    if train_ids & test_ids or train_ids & bolivia_ids:
        raise RuntimeError("Train/eval overlap detected in manifest splits")
    if model_manifest.get("synthetic_corruptions_in_training") is not False:
        raise RuntimeError("Expected synthetic_corruptions_in_training == False")
    live_sha = compute_file_sha256(REPO_ROOT / model_manifest["onnx_path"])
    if live_sha != model_manifest["sha256"]:
        raise RuntimeError("Frozen ONNX SHA-256 mismatch vs model_manifest.json")
    return model_manifest, dataset_manifest


def _build_pinned_config(expected_sha256: str, use_gpu: bool = False) -> PipelineConfig:
    """Load baseline config with pinned expected_sha256 and CPU/GPU flag."""
    base = load_config(CONFIG_PATH)
    return replace(
        base,
        inference=replace(
            base.inference,
            model_path=str((REPO_ROOT / base.inference.model_path).resolve()),
            expected_sha256=expected_sha256,
            use_gpu=use_gpu,
        ),
    )


def _prepare_chip_packet(
    entry: dict[str, Any],
    split_name: str,
    tier_name: str,
    rng: np.random.Generator,
    cfg: PipelineConfig,
) -> tuple[FramePacket, np.ndarray]:
    """Load raw chip, apply tier degradation, run Layer 1, and return packet + label."""
    with np.load(DATA_DIR / entry["file"], allow_pickle=False) as payload:
        raw_chw = payload["image"]
        label_hw = payload["label"]

    if tier_name == "clean_s2":
        input_chw = raw_chw
    elif tier_name == "moderate_unseen_cubesat":
        input_chw = _degrade_moderate_cubesat(raw_chw, rng)
    elif tier_name == "severe_unseen_cubesat":
        input_chw = _degrade_severe_cubesat(raw_chw, rng)
    else:
        raise ValueError(f"Unknown tier: {tier_name}")

    norm_chw, bounds = normalize_frame_chw_with_bounds(input_chw)
    packet = FramePacket(
        frame_id=entry["chip_id"],
        aoi_name=split_name,
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=norm_chw,
        band_names=cfg.input.required_bands,
        bbox=tuple(entry["bbox"]),
        raw_bytes=int(raw_chw.nbytes),
        cloud_meta_pct=None,
        band_scale_bounds=bounds,
    )
    return packet, label_hw


def _accumulate_confusion(
    prob_map_hw: np.ndarray,
    label_hw: np.ndarray,
    threshold: float,
    counts: dict[str, int],
) -> None:
    """Update tp/fp/fn/tn counts strictly ignoring label == -1 pixels."""
    valid = label_hw >= 0
    preds = prob_map_hw >= threshold
    truth = label_hw == 1
    counts["tp"] += int(np.sum(preds & truth & valid))
    counts["fp"] += int(np.sum(preds & (~truth) & valid))
    counts["fn"] += int(np.sum((~preds) & truth & valid))
    counts["tn"] += int(np.sum((~preds) & (~truth) & valid))


def _evaluate_split_tier(
    entries: list[dict[str, Any]],
    split_name: str,
    tier_name: str,
    cfg: PipelineConfig,
    gatekeeper: FrameGatekeeper,
    engine: OnnxFloodEngine,
) -> dict[str, Any]:
    """Evaluate all chips in one split under one degradation tier."""
    rng = np.random.default_rng(SEED)
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    latencies: list[float] = []
    reject_reasons: dict[str, int] = {}
    ndwi_alert_vals: list[float] = []
    alert_chip_count = 0

    for entry in entries:
        packet, label_hw = _prepare_chip_packet(entry, split_name, tier_name, rng, cfg)
        gate = gatekeeper.evaluate(packet)
        if not gate.passed:
            reason = str(gate.reject_reason or "unknown")
            reject_reasons[reason] = reject_reasons.get(reason, 0) + 1

        inf = engine.predict(packet)
        latencies.append(inf.latency_ms)
        _accumulate_confusion(
            inf.prob_map_hw, label_hw, cfg.inference.flood_prob_threshold, counts
        )
        if inf.flood_fraction >= cfg.inference.alert_area_fraction_threshold:
            alert_chip_count += 1
            enrich = compute_spectral_enrichment(
                packet,
                inf.prob_map_hw,
                cfg.inference.flood_prob_threshold,
                cfg.enrichment.enabled_indices,
            )
            val = enrich["indices"]["ndwi"].get("positive_water_agreement_fraction")
            if val is not None:
                ndwi_alert_vals.append(float(val))

    return _finalize_tier_metrics(
        counts, latencies, reject_reasons, ndwi_alert_vals, len(entries), alert_chip_count
    )


def _finalize_tier_metrics(
    counts: dict[str, int],
    latencies: list[float],
    reject_reasons: dict[str, int],
    ndwi_alert_vals: list[float],
    chip_count: int,
    alert_chip_count: int,
) -> dict[str, Any]:
    """Compute final IoU, F1, precision, recall, latency, and NDWI statistics."""
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    iou_den = tp + fp + fn
    f1_den = 2 * tp + fp + fn
    return {
        "chip_count": chip_count,
        "water_iou": float(tp / iou_den) if iou_den > 0 else 0.0,
        "water_f1": float((2 * tp) / f1_den) if f1_den > 0 else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "gatekeeper_rejected_count": sum(reject_reasons.values()),
        "gatekeeper_reject_reasons": reject_reasons,
        "predicted_flood_alert_chip_count": alert_chip_count,
        "mean_ndwi_positive_water_agreement_fraction": (
            float(np.mean(ndwi_alert_vals)) if ndwi_alert_vals else None
        ),
        "valid_pixels": tp + fp + fn + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _select_real_flood_alert_chips(
    dataset_manifest: dict[str, Any],
    cfg: PipelineConfig,
    gatekeeper: FrameGatekeeper,
    engine: OnnxFloodEngine,
    limit: int = 10,
) -> list[tuple[str, dict[str, Any]]]:
    """Find real chips that pass Layer 2 and trigger flood alerts (>= 0.05)."""
    selected: list[tuple[str, dict[str, Any]]] = []
    for split_name in ("test", "bolivia"):
        for entry in dataset_manifest["splits"][split_name]:
            packet, _ = _prepare_chip_packet(
                entry, split_name, "clean_s2", np.random.default_rng(SEED), cfg
            )
            if not gatekeeper.evaluate(packet).passed:
                continue
            inf = engine.predict(packet)
            if inf.flood_fraction >= cfg.inference.alert_area_fraction_threshold:
                selected.append((split_name, entry))
                if len(selected) >= limit:
                    return selected
    if len(selected) < limit:
        raise RuntimeError(f"Expected at least {limit} flood alert chips, got {len(selected)}")
    return selected


def _export_chip_npy(entry: dict[str, Any], split_name: str, dest_dir: Path) -> None:
    """Export one real Sen1Floods11 chip as .npy + .json sidecar for pipeline runs."""
    with np.load(DATA_DIR / entry["file"], allow_pickle=False) as payload:
        raw_chw = payload["image"]
    stem = entry["chip_id"]
    np.save(dest_dir / f"{stem}.npy", raw_chw, allow_pickle=False)
    sidecar = {
        "aoi_name": split_name,
        "bbox": entry["bbox"],
        "capture_time_utc": "2027-01-01T12:00:00Z",
    }
    (dest_dir / f"{stem}.json").write_text(json.dumps(sidecar), encoding="utf-8")


def _run_b1_disk_bitflip(
    pinned_sha256: str,
    flood_chips: list[tuple[str, dict[str, Any]]],
    base_cfg: PipelineConfig,
) -> dict[str, Any]:
    """Flip exactly 1 bit in middle of frozen ONNX copy and verify pipeline abort."""
    src_onnx = REPO_ROOT / "models" / "flood_unet_mobilenet.onnx"
    with tempfile.TemporaryDirectory(prefix="seu_b1_") as tmp_dir:
        root = Path(tmp_dir)
        pass_in, pass_out = root / "in", root / "out"
        pass_in.mkdir()
        corrupted_onnx = root / "corrupted_1bit.onnx"
        raw = bytearray(src_onnx.read_bytes())
        flip_offset = len(raw) // 2
        raw[flip_offset] ^= 0x01
        corrupted_onnx.write_bytes(bytes(raw))
        corrupted_sha = compute_file_sha256(corrupted_onnx)
        for split_name, entry in flood_chips[:2]:
            _export_chip_npy(entry, split_name, pass_in)

        cfg = replace(
            base_cfg,
            runtime=replace(base_cfg.runtime, mode="local"),
            input=replace(
                base_cfg.input, local_data_dir=str(pass_in), output_dir=str(pass_out)
            ),
            inference=replace(
                base_cfg.inference,
                model_path=str(corrupted_onnx),
                expected_sha256=pinned_sha256,
                use_gpu=False,
            ),
        )
        summary = EdgeSentinelPipeline(cfg).run()
        alert_files = list((pass_out / "alerts").glob("*.geojson")) if (pass_out / "alerts").exists() else []
        assert summary["aborted_weight_corruption"] is True
        assert summary["alerts_emitted"] == 0
        assert len(alert_files) == 0
        return {
            "bit_flip_byte_offset": flip_offset,
            "bit_mask": "0x01",
            "expected_sha256": pinned_sha256,
            "corrupted_sha256": corrupted_sha,
            "aborted_weight_corruption": bool(summary["aborted_weight_corruption"]),
            "frames_inferred": int(summary["frames_inferred"]),
            "frames_watchdog_failed": int(summary["frames_watchdog_failed"]),
            "alerts_emitted": int(summary["alerts_emitted"]),
            "alert_files_on_disk": len(alert_files),
        }


def _find_in_range_patch(prob_map: np.ndarray, patch_size: int = 16) -> tuple[int, int]:
    """Find top-left coords of a 16x16 patch where max(prob) <= 0.84."""
    height, width = prob_map.shape
    best_rc = (0, 0)
    best_max = float("inf")
    for row in range(0, height - patch_size + 1, patch_size):
        for col in range(0, width - patch_size + 1, patch_size):
            val = float(np.max(prob_map[row : row + patch_size, col : col + patch_size]))
            if val <= 0.84:
                return row, col
            if val < best_max:
                best_max = val
                best_rc = (row, col)
    return best_rc


class _TransientSEUEngine:
    """Wraps real OnnxFloodEngine to inject pass-1 mid-GPU transient faults."""

    def __init__(
        self,
        real_engine: OnnxFloodEngine,
        fault_class: str,
        prob_threshold: float,
        trial_idx: int,
    ) -> None:
        self._real = real_engine
        self._fault_class = fault_class
        self._prob_threshold = prob_threshold
        self._trial_idx = trial_idx
        self._calls = 0

    @property
    def model_path(self) -> Path:
        return self._real.model_path

    @property
    def model_sha256(self) -> str:
        return self._real.model_sha256

    @property
    def execution_provider(self) -> str:
        return self._real.execution_provider

    def predict(self, frame: FramePacket) -> InferenceResult:
        self._calls += 1
        real_res = self._real.predict(frame)
        if self._calls > 1:
            return real_res
        corrupted = real_res.prob_map_hw.copy()
        row = 64 + (self._trial_idx * 37) % (corrupted.shape[0] - 128)
        col = 64 + (self._trial_idx * 53) % (corrupted.shape[1] - 128)
        if self._fault_class == "nan_pixel":
            corrupted[row, col] = np.float32(np.nan)
        elif self._fault_class == "out_of_range_spike":
            corrupted[row, col] = np.float32(1.85)
        elif self._fault_class == "silent_in_range_patch_flip":
            r0, c0 = _find_in_range_patch(corrupted, 16)
            corrupted[r0 : r0 + 16, c0 : c0 + 16] = np.clip(
                corrupted[r0 : r0 + 16, c0 : c0 + 16] + np.float32(0.15), 0.0, 1.0
            )
        else:
            raise ValueError(f"Unsupported fault class: {self._fault_class}")

        return InferenceResult(
            frame_id=real_res.frame_id,
            prob_map_hw=corrupted,
            flood_fraction=float(np.mean(corrupted >= self._prob_threshold)),
            latency_ms=real_res.latency_ms,
            execution_provider=real_res.execution_provider,
            model_sha256=real_res.model_sha256,
        )


def _run_single_b2_trial(
    split_name: str,
    entry: dict[str, Any],
    fault_class: str,
    trial_idx: int,
    base_cfg: PipelineConfig,
    real_engine: OnnxFloodEngine,
) -> tuple[bool, int]:
    """Run one SEU injection trial through EdgeSentinelPipeline and verify containment."""
    with tempfile.TemporaryDirectory(prefix="seu_b2_") as tmp_dir:
        root = Path(tmp_dir)
        pass_in, pass_out = root / "in", root / "out"
        pass_in.mkdir()
        _export_chip_npy(entry, split_name, pass_in)
        cfg = replace(
            base_cfg,
            runtime=replace(base_cfg.runtime, mode="local"),
            input=replace(
                base_cfg.input, local_data_dir=str(pass_in), output_dir=str(pass_out)
            ),
        )
        fault_engine = _TransientSEUEngine(
            real_engine, fault_class, cfg.inference.flood_prob_threshold, trial_idx
        )
        summary = EdgeSentinelPipeline(cfg, engine=fault_engine).run()
        alerts_dir = pass_out / "alerts"
        alert_count = len(list(alerts_dir.glob("*.geojson"))) if alerts_dir.exists() else 0
        caught = (
            summary["frames_inferred"] == 1
            and summary["frames_watchdog_failed"] == 1
            and summary["alerts_emitted"] == 0
            and alert_count == 0
        )
        return caught, int(summary["alerts_emitted"]) + alert_count


def _run_b2_transient_seu(
    flood_chips: list[tuple[str, dict[str, Any]]],
    base_cfg: PipelineConfig,
    real_engine: OnnxFloodEngine,
) -> dict[str, Any]:
    """Run 30 transient GPU SEU injection trials across 3 fault classes."""
    fault_classes = ("nan_pixel", "out_of_range_spike", "silent_in_range_patch_flip")
    per_class: dict[str, dict[str, Any]] = {}
    total_injected = 0
    total_caught = 0
    total_corrupted_alerts = 0

    for fault_class in fault_classes:
        class_caught = 0
        class_alerts = 0
        for idx, (split_name, entry) in enumerate(flood_chips):
            caught, leaked = _run_single_b2_trial(
                split_name, entry, fault_class, idx, base_cfg, real_engine
            )
            total_injected += 1
            if caught:
                class_caught += 1
                total_caught += 1
            class_alerts += leaked
            total_corrupted_alerts += leaked
        per_class[fault_class] = {
            "trials": len(flood_chips),
            "caught": class_caught,
            "corrupted_alerts_emitted": class_alerts,
            "catch_rate_pct": round(100.0 * class_caught / len(flood_chips), 2),
        }

    assert total_caught == total_injected == 30
    assert total_corrupted_alerts == 0
    return {
        "faults_injected": total_injected,
        "faults_caught": total_caught,
        "corrupted_alerts_emitted": total_corrupted_alerts,
        "catch_rate_pct": round(100.0 * total_caught / total_injected, 2),
        "per_fault_class": per_class,
    }


def _run_benchmark_a(
    dataset_manifest: dict[str, Any],
    cfg: PipelineConfig,
    gatekeeper: FrameGatekeeper,
    engine: OnnxFloodEngine,
) -> dict[str, Any]:
    """Run Benchmark A across test (90) and bolivia (15) splits and all 3 tiers."""
    tiers = ("clean_s2", "moderate_unseen_cubesat", "severe_unseen_cubesat")
    splits_out: dict[str, dict[str, Any]] = {}
    for split_name in ("test", "bolivia"):
        entries = dataset_manifest["splits"][split_name]
        splits_out[split_name] = {
            tier: _evaluate_split_tier(
                entries, split_name, tier, cfg, gatekeeper, engine
            )
            for tier in tiers
        }
    return {
        "seed": SEED,
        "synthetic_corruptions_in_training": False,
        "zero_train_eval_overlap_verified": True,
        "tier_definitions": {
            "clean_s2": "Raw 4-band Sentinel-2 chips -> Layer 1 -> Layer 2 -> Layer 3",
            "moderate_unseen_cubesat": (
                "Before Layer 1: 2x bilinear MTF softening (alpha=0.35), band drift [0.85, 1.15], "
                "pushbroom column striping +/-2.5%, Poisson shot (scale=0.25 e-/DN) + Gaussian read noise (std=30 DN)"
            ),
            "severe_unseen_cubesat": (
                "Before Layer 1: 1D 5px motion blur, band drift [0.70, 1.30], "
                "pushbroom striping +/-6% + 2 dead/hot sensor columns, Poisson shot (scale=0.05 e-/DN) + read noise (std=80 DN)"
            ),
        },
        "splits": splits_out,
    }


def main() -> None:
    """Execute Task 11 stress suite and save JSON results."""
    model_manifest, dataset_manifest = _load_manifest_and_verify_zero_overlap()
    cfg = _build_pinned_config(model_manifest["sha256"], use_gpu=False)
    gatekeeper = FrameGatekeeper(cfg)
    engine = OnnxFloodEngine(cfg)

    benchmark_a = _run_benchmark_a(dataset_manifest, cfg, gatekeeper, engine)
    flood_chips = _select_real_flood_alert_chips(
        dataset_manifest, cfg, gatekeeper, engine, limit=10
    )
    benchmark_b = {
        "b1_disk_weight_1bit_flip": _run_b1_disk_bitflip(
            model_manifest["sha256"], flood_chips, cfg
        ),
        "b2_mid_gpu_transient_seu": _run_b2_transient_seu(
            flood_chips, cfg, engine
        ),
    }
    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "model_name": model_manifest["model_name"],
            "onnx_path": model_manifest["onnx_path"],
            "size_bytes": model_manifest["size_bytes"],
            "size_mb": model_manifest["size_mb"],
            "sha256": model_manifest["sha256"],
            "synthetic_corruptions_in_training": model_manifest[
                "synthetic_corruptions_in_training"
            ],
            "execution_provider": engine.execution_provider,
        },
        "benchmark_a_sensor_vulnerability": benchmark_a,
        "benchmark_b_radiation_seu_defense": benchmark_b,
    }
    OUTPUT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
