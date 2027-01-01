"""Unit and integration tests for pluggable Layer 5 spectral enrichment."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.local_loader import LocalFrameAdapter
from src.adapters.normalizer import (
    normalize_frame_chw,
    normalize_frame_chw_with_bounds,
)
from src.adapters.orbitlab_loader import OrbitLabFrameAdapter
from src.output.insight_packer import InsightPacker
from src.output.spectral_enrichment import (
    SPECTRAL_INDEX_REGISTRY,
    SpectralIndexSpec,
    compute_spectral_enrichment,
    register_spectral_index,
)
from src.schemas import (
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
    load_config,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "pipeline.yaml"


def _make_config(
    output_dir: Path,
    *,
    data_dir: Path | None = None,
    enrichment: EnrichmentConfig | None = None,
) -> PipelineConfig:
    """Create a valid PipelineConfig with optional EnrichmentConfig override."""
    return PipelineConfig(
        runtime=RuntimeConfig("local", 1080.0, 256, 2048),
        input=InputConfig(
            ("blue", "green", "red", "nir"),
            str(data_dir or (output_dir / "data")),
            str(output_dir),
        ),
        gatekeeper=GatekeeperConfig(25.0, 0.85, 0.85),
        inference=InferenceConfig("models/flood.onnx", "", False, 0.5, 0.05),
        watchdog=WatchdogConfig(True, 0.02),
        enrichment=enrichment if enrichment is not None else EnrichmentConfig(),
    )


def _make_synthetic_raw_scene(height: int = 32, width: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Create realistic 4-band uint16 scene (top half flooded, bottom vegetated land)."""
    yy, xx = np.indices((height, width))
    flood_region = yy < (height // 2)
    grad = ((xx + yy) % 8).astype(np.float32) * 15.0

    blue = np.where(flood_region, 950.0 + grad, 400.0 + grad)
    green = np.where(flood_region, 1800.0 + grad, 600.0 + grad)
    red = np.where(flood_region, 900.0 + grad, 350.0 + grad)
    nir = np.where(flood_region, 300.0 + grad, 2800.0 + grad)

    raw = np.stack([blue, green, red, nir], axis=0).astype(np.uint16)
    prob = np.where(flood_region, 0.90, 0.10).astype(np.float32)
    return raw, prob


def _make_frame_packet(
    arr: np.ndarray,
    *,
    band_names: tuple[str, ...] = ("blue", "green", "red", "nir"),
    band_scale_bounds: tuple[tuple[float, float], ...] | None = None,
    frame_id: str = "scene_01",
    bbox: tuple[float, float, float, float] | None = (89.0, 24.0, 89.5, 24.5),
) -> FramePacket:
    """Wrap image_chw and optional radiometric bounds in a FramePacket."""
    return FramePacket(
        frame_id=frame_id,
        aoi_name="delta_aoi",
        capture_time_utc="2027-01-01T00:00:00Z",
        image_chw=arr,
        band_names=band_names,
        bbox=bbox,
        raw_bytes=int(arr.nbytes),
        cloud_meta_pct=5.0,
        band_scale_bounds=band_scale_bounds,
    )


def test_normalizer_with_bounds_matches_legacy_and_adapter_populates_bounds(
    tmp_path: Path,
) -> None:
    """normalize_frame_chw_with_bounds preserves legacy output and populates FramePacket."""
    raw, _ = _make_synthetic_raw_scene(24, 24)
    norm_only = normalize_frame_chw(raw)
    norm_with, bounds = normalize_frame_chw_with_bounds(raw)

    assert np.array_equal(norm_only, norm_with)
    assert len(bounds) == 4
    for idx, (low, high) in enumerate(bounds):
        p2, p98 = np.percentile(raw[idx], (2.0, 98.0))
        assert low == pytest.approx(float(p2))
        assert high == pytest.approx(float(p98))
        assert high >= low

    frame_path = tmp_path / "frame_001.npy"
    np.save(frame_path, raw)
    packets = list(LocalFrameAdapter(_make_config(tmp_path, data_dir=tmp_path)).stream_frames())
    assert len(packets) == 1
    assert packets[0].band_scale_bounds == bounds


def test_radiometric_roundtrip_accuracy_vs_raw_unnormalized_ratios() -> None:
    """64-byte (p2, p98) bounds accurately reconstruct NDWI, NDVI, and turbidity."""
    raw, prob = _make_synthetic_raw_scene(40, 40)
    flood_mask = prob >= 0.5
    land_mask = ~flood_mask

    raw_f32 = raw.astype(np.float32)
    _, green, red, nir = raw_f32[0], raw_f32[1], raw_f32[2], raw_f32[3]
    expected_ndwi = (green[flood_mask] - nir[flood_mask]) / (
        green[flood_mask] + nir[flood_mask]
    )
    expected_ndvi = (nir[land_mask] - red[land_mask]) / (
        nir[land_mask] + red[land_mask]
    )
    expected_turbidity = red[flood_mask] / green[flood_mask]

    norm, bounds = normalize_frame_chw_with_bounds(raw)
    pkt_with_bounds = _make_frame_packet(norm, band_scale_bounds=bounds)
    result = compute_spectral_enrichment(
        pkt_with_bounds,
        prob,
        0.5,
        ("ndwi", "ndvi", "turbidity_red_green", "mndwi"),
    )

    assert result["enabled"] is True
    assert result["radiometric_reconstructed"] is True
    indices = result["indices"]

    assert indices["ndwi"]["status"] == "ok"
    assert indices["ndwi"]["mean_in_flood"] == pytest.approx(
        float(np.mean(expected_ndwi)), abs=2e-3
    )
    assert indices["ndwi"]["positive_water_agreement_fraction"] == pytest.approx(
        float(np.mean(expected_ndwi > 0.0)), abs=1e-6
    )

    assert indices["ndvi"]["status"] == "ok"
    assert indices["ndvi"]["mean_surrounding_land"] == pytest.approx(
        float(np.mean(expected_ndvi)), abs=2e-3
    )
    assert indices["ndvi"]["vegetated_adjacent_fraction"] == pytest.approx(
        float(np.mean(expected_ndvi >= 0.25)), abs=1e-6
    )

    assert indices["turbidity_red_green"]["status"] == "ok"
    assert indices["turbidity_red_green"]["mean_in_flood"] == pytest.approx(
        float(np.mean(expected_turbidity)), abs=2e-3
    )

    assert indices["mndwi"] == {
        "status": "skipped_missing_bands",
        "missing_bands": ["swir"],
    }

    # Without bounds, fallback runs cleanly and records radiometric_reconstructed=False.
    pkt_no_bounds = _make_frame_packet(norm, band_scale_bounds=None)
    fallback = compute_spectral_enrichment(pkt_no_bounds, prob, 0.5, ("ndwi",))
    assert fallback["radiometric_reconstructed"] is False
    assert fallback["indices"]["ndwi"]["status"] == "ok"


def test_constant_band_radiometric_reconstruction() -> None:
    """Constant green band preserves true reflectance instead of collapsing to 0.0."""
    raw = np.zeros((4, 16, 16), dtype=np.float32)
    raw[0] = 200.0
    raw[1] = 800.0  # constant green band -> normalized to 0.0, bounds=(800, 800)
    raw[2] = np.linspace(300.0, 500.0, 256, dtype=np.float32).reshape(16, 16)
    raw[3] = 200.0
    prob = np.full((16, 16), 0.9, dtype=np.float32)

    norm, bounds = normalize_frame_chw_with_bounds(raw)
    assert np.all(norm[1] == 0.0)
    pkt = _make_frame_packet(norm, band_scale_bounds=bounds)
    result = compute_spectral_enrichment(pkt, prob, 0.5, ("turbidity_red_green",))
    assert result["indices"]["turbidity_red_green"]["mean_in_flood"] == pytest.approx(
        float(np.mean(raw[2] / 800.0)), abs=1e-3
    )


def test_zero_denominator_and_empty_mask_produce_none_not_fake_zero() -> None:
    """Zero-denominator pixels become NaN (excluded) or None, never fake 0.0."""
    # All-zero flood and land pixels -> all denominators are 0 -> every metric is None.
    zeros = np.zeros((4, 8, 8), dtype=np.float32)
    prob = np.zeros((8, 8), dtype=np.float32)
    prob[:4, :] = 0.9
    pkt_zeros = _make_frame_packet(zeros, band_scale_bounds=None)
    res_zeros = compute_spectral_enrichment(
        pkt_zeros, prob, 0.5, ("ndwi", "ndvi", "turbidity_red_green")
    )
    assert res_zeros["indices"]["ndwi"] == {
        "status": "ok",
        "mean_in_flood": None,
        "positive_water_agreement_fraction": None,
    }
    assert res_zeros["indices"]["ndvi"] == {
        "status": "ok",
        "mean_surrounding_land": None,
        "vegetated_adjacent_fraction": None,
    }
    assert res_zeros["indices"]["turbidity_red_green"] == {
        "status": "ok",
        "mean_in_flood": None,
    }

    # Mixed valid + zero-denominator pixels: zero-denom pixels are excluded as NaN,
    # NOT replaced with 0.0 (which would dilute mean_in_flood from 0.6 to 0.3).
    mixed = np.zeros((4, 4, 4), dtype=np.float32)
    mixed[1, 0, :] = 0.8  # green in row 0
    mixed[3, 0, :] = 0.2  # nir in row 0 -> NDWI = 0.6 / 1.0 = 0.6
    # row 1 has green = 0, nir = 0 -> denominator = 0 -> NaN (excluded)
    mixed[1, 2:, :] = 1e-7  # green <= 1e-6 on flood/land boundary test
    mixed[2, 0, :] = 0.4  # red in row 0 -> turbidity = 0.4 / 0.8 = 0.5
    mixed[2, 1, :] = 0.9  # red in row 1 -> green=0, excluded from turbidity
    prob_mixed = np.zeros((4, 4), dtype=np.float32)
    prob_mixed[:2, :] = 0.9  # rows 0 and 1 are flood

    pkt_mixed = _make_frame_packet(mixed, band_scale_bounds=None)
    res_mixed = compute_spectral_enrichment(
        pkt_mixed, prob_mixed, 0.5, ("ndwi", "turbidity_red_green")
    )
    assert res_mixed["indices"]["ndwi"]["mean_in_flood"] == pytest.approx(0.6, abs=1e-5)
    assert res_mixed["indices"]["ndwi"][
        "positive_water_agreement_fraction"
    ] == pytest.approx(1.0)
    assert res_mixed["indices"]["turbidity_red_green"]["mean_in_flood"] == pytest.approx(
        0.5, abs=1e-5
    )


def test_five_band_future_satellite_activates_mndwi_automatically() -> None:
    """Adding a 5th 'swir' band activates mndwi automatically with zero code changes."""
    yy, xx = np.indices((20, 20))
    flood_mask = yy < 10
    grad = ((xx + yy) % 5).astype(np.float32) * 20.0

    blue = np.full((20, 20), 300.0, dtype=np.float32) + grad
    green = np.where(flood_mask, 1600.0 + grad, 700.0 + grad)
    red = np.where(flood_mask, 800.0 + grad, 400.0 + grad)
    nir = np.where(flood_mask, 400.0 + grad, 2600.0 + grad)
    swir = np.where(flood_mask, 200.0 + grad, 1900.0 + grad)
    raw5 = np.stack([blue, green, red, nir, swir], axis=0).astype(np.float32)
    prob = np.where(flood_mask, 0.95, 0.05).astype(np.float32)

    norm5, bounds5 = normalize_frame_chw_with_bounds(raw5)
    pkt5 = _make_frame_packet(
        norm5,
        band_names=("blue", "green", "red", "nir", "swir"),
        band_scale_bounds=bounds5,
    )
    res = compute_spectral_enrichment(
        pkt5, prob, 0.5, ("ndwi", "ndvi", "turbidity_red_green", "mndwi")
    )

    expected_mndwi = (green[flood_mask] - swir[flood_mask]) / (
        green[flood_mask] + swir[flood_mask]
    )
    assert res["indices"]["mndwi"]["status"] == "ok"
    assert res["indices"]["mndwi"]["mean_in_flood"] == pytest.approx(
        float(np.mean(expected_mndwi)), abs=2e-3
    )
    assert res["indices"]["mndwi"]["positive_water_agreement_fraction"] == pytest.approx(
        float(np.mean(expected_mndwi > 0.0)), abs=1e-6
    )


def test_custom_plugin_registration_and_fault_containment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Custom plugins register cleanly and failing plugins never crash alerts."""
    monkeypatch.setitem(
        SPECTRAL_INDEX_REGISTRY,
        "custom_green_blue_diff",
        SpectralIndexSpec("custom_green_blue_diff", ("green", "blue"), lambda b, m: {"mean": 0.1}),
    )
    # Remove via monkeypatch and verify register_spectral_index API directly.
    monkeypatch.delitem(SPECTRAL_INDEX_REGISTRY, "custom_green_blue_diff")

    def _custom_eval(bands: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
        diff = bands["green"][mask] - bands["blue"][mask]
        return {"mean_diff": float(np.mean(diff))}

    def _crashing_eval(bands: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
        raise RuntimeError("simulated plugin crash")

    def _nan_eval(bands: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
        return {"bad_metric": float("nan")}

    try:
        register_spectral_index(
            SpectralIndexSpec("custom_green_blue_diff", ("green", "blue"), _custom_eval)
        )
        register_spectral_index(
            SpectralIndexSpec("faulty_crasher", ("green",), _crashing_eval)
        )
        register_spectral_index(
            SpectralIndexSpec("faulty_nan", ("green",), _nan_eval)
        )

        raw, prob = _make_synthetic_raw_scene(24, 24)
        norm, bounds = normalize_frame_chw_with_bounds(raw)
        pkt = _make_frame_packet(norm, band_scale_bounds=bounds)

        with caplog.at_level(logging.ERROR):
            res = compute_spectral_enrichment(
                pkt,
                prob,
                0.5,
                ("ndwi", "custom_green_blue_diff", "faulty_crasher", "faulty_nan"),
            )

        assert res["indices"]["ndwi"]["status"] == "ok"
        assert res["indices"]["custom_green_blue_diff"]["status"] == "ok"
        assert res["indices"]["custom_green_blue_diff"]["mean_diff"] == pytest.approx(
            850.0, abs=2.0
        )
        assert res["indices"]["faulty_crasher"]["status"] == "error"
        assert "RuntimeError" in res["indices"]["faulty_crasher"]["error"]
        assert res["indices"]["faulty_nan"]["status"] == "error"
        assert "faulty_crasher" in caplog.text

        cfg = _make_config(
            tmp_path,
            enrichment=EnrichmentConfig(
                enabled=True,
                enabled_indices=("ndwi", "faulty_crasher", "custom_green_blue_diff"),
            ),
        )
        inf = InferenceResult("scene_01", prob, 0.5, 10.0, "CPUExecutionProvider", "a" * 64)
        verdict = WatchdogVerdict("scene_01", True, True, True, True, 0.0, None)
        alert_path, _ = InsightPacker(cfg).write_flood_alert(pkt, inf, verdict)
        doc = json.loads(alert_path.read_text(encoding="utf-8"))
        assert doc["properties"]["spectral_enrichment"]["indices"]["faulty_crasher"][
            "status"
        ] == "error"
        assert doc["properties"]["spectral_enrichment"]["indices"]["ndwi"]["status"] == "ok"
    finally:
        for name in ("custom_green_blue_diff", "faulty_crasher", "faulty_nan"):
            SPECTRAL_INDEX_REGISTRY.pop(name, None)


def test_insight_packer_682x682_enrichment_sha256_size_and_disable_flag(
    tmp_path: Path,
) -> None:
    """InsightPacker embeds enrichment before payload_sha256, stays <10KB, honors enabled=False."""
    raw, prob = _make_synthetic_raw_scene(682, 682)
    norm, bounds = normalize_frame_chw_with_bounds(raw)
    pkt = _make_frame_packet(norm, band_scale_bounds=bounds, frame_id="large_682")
    inf = InferenceResult(
        "large_682",
        prob,
        float(np.mean(prob >= 0.5)),
        22.0,
        "CPUExecutionProvider",
        "b" * 64,
    )
    verdict = WatchdogVerdict("large_682", True, True, True, True, 0.001, None)

    enabled_dir = tmp_path / "enabled"
    packer_on = InsightPacker(_make_config(enabled_dir))
    alert_path, written_bytes = packer_on.write_flood_alert(pkt, inf, verdict)
    assert written_bytes < 10_240
    assert alert_path.stat().st_size == written_bytes

    doc = json.loads(alert_path.read_text(encoding="utf-8"))
    enrichment = doc["properties"]["spectral_enrichment"]
    assert enrichment["enabled"] is True
    assert enrichment["radiometric_reconstructed"] is True
    assert enrichment["indices"]["ndwi"]["status"] == "ok"
    assert enrichment["indices"]["ndvi"]["status"] == "ok"
    assert enrichment["indices"]["turbidity_red_green"]["status"] == "ok"
    assert enrichment["indices"]["mndwi"]["status"] == "skipped_missing_bands"

    recorded_sha = doc["properties"].pop("payload_sha256")
    recomputed_sha = hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    assert recorded_sha == recomputed_sha

    disabled_dir = tmp_path / "disabled"
    packer_off = InsightPacker(
        _make_config(disabled_dir, enrichment=EnrichmentConfig(enabled=False))
    )
    off_path, _ = packer_off.write_flood_alert(pkt, inf, verdict)
    off_doc = json.loads(off_path.read_text(encoding="utf-8"))
    assert off_doc["properties"]["spectral_enrichment"] == {"enabled": False}
    off_sha = off_doc["properties"].pop("payload_sha256")
    assert off_sha == hashlib.sha256(
        json.dumps(
            off_doc, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def test_schema_enrichment_config_and_band_scale_bounds_validation(
    tmp_path: Path,
) -> None:
    """Validates enrichment YAML loading (present and omitted) and band_scale_bounds."""
    default_cfg = load_config(DEFAULT_CONFIG_PATH)
    assert default_cfg.enrichment.enabled is True
    assert default_cfg.enrichment.enabled_indices == (
        "ndwi",
        "ndvi",
        "turbidity_red_green",
        "mndwi",
    )

    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    del data["enrichment"]
    omitted_path = tmp_path / "no_enrichment.yaml"
    omitted_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    fallback_cfg = load_config(omitted_path)
    assert fallback_cfg.enrichment == EnrichmentConfig()

    bad_yaml = tmp_path / "bad_enrichment.yaml"
    data["enrichment"] = {"enabled": "yes", "enabled_indices": ["ndwi"]}
    bad_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="enrichment.enabled"):
        load_config(bad_yaml)

    arr = np.ones((4, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="band_scale_bounds"):
        _make_frame_packet(arr, band_scale_bounds=((0.0, 1.0),))
    with pytest.raises(ValueError, match="high >= low"):
        _make_frame_packet(
            arr,
            band_scale_bounds=((0.0, 1.0), (10.0, 5.0), (0.0, 1.0), (0.0, 1.0)),
        )
    with pytest.raises(ValueError, match="finite"):
        _make_frame_packet(
            arr,
            band_scale_bounds=((0.0, 1.0), (0.0, float("nan")), (0.0, 1.0), (0.0, 1.0)),
        )


def test_orbitlab_adapter_shuffled_bounds_empty_flood_and_unknown_index(
    tmp_path: Path,
) -> None:
    """OrbitLabFrameAdapter aligns band_scale_bounds after band reordering."""
    raw, _ = _make_synthetic_raw_scene(16, 16)
    # Shuffle storage order to [nir-2, red, blue, green] -> config requires [blue, green, red, nir].
    shuffled = np.stack([raw[3], raw[2], raw[0], raw[1]], axis=0)
    record = type(
        "_Rec",
        (),
        {
            "path": str(tmp_path / "img_0.tif"),
            "name": "img_0",
            "aoi_name": "aoi",
            "metadata": {"capture_date": "2027-01-01T00:00:00Z"},
            "data": shuffled,
        },
    )()
    loader = type(
        "_Loader",
        (),
        {
            "selected_bands": ["nir-2", "red", "blue", "green"],
            "require_bands": lambda self, req: None,
            "iter_images": lambda self, load=True: iter([record]),
        },
    )()

    packets = list(OrbitLabFrameAdapter(_make_config(tmp_path), loader=loader).stream_frames())
    assert len(packets) == 1
    pkt = packets[0]
    assert pkt.band_scale_bounds is not None
    expected_bounds = normalize_frame_chw_with_bounds(raw)[1]
    assert pkt.band_scale_bounds == expected_bounds

    # Empty flood mask (< threshold everywhere) and unknown index are handled cleanly.
    empty_prob = np.zeros((16, 16), dtype=np.float32)
    res = compute_spectral_enrichment(
        pkt, empty_prob, 0.5, ("ndwi", "ndvi", "nonexistent_index")
    )
    assert res["indices"]["ndwi"] == {
        "status": "ok",
        "mean_in_flood": None,
        "positive_water_agreement_fraction": None,
    }
    assert res["indices"]["ndvi"]["status"] == "ok"
    assert res["indices"]["nonexistent_index"]["status"] == "error"
