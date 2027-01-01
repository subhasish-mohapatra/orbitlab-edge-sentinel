# Earth Observation Mission Customization Manual

[← Back to OrbitLab Edge Sentinel README](../README.md)

Every operational threshold, band list, model path, and spectral enrichment index in **OrbitLab Edge Sentinel** lives outside Python logic in [`config/pipeline.yaml`](../config/pipeline.yaml) and declarative registries. Follow the recipes below to adapt the pipeline to a new satellite bus, sensor payload, or ground system without breaking safety invariants.

---

### Quick Index

- [Scenario A: Adapting to Your Satellite Camera and Band Order](#scenario-a-adapting-to-your-satellite-camera-and-band-order)
- [Scenario B: Adding a New Spectral Band and Scientific Index](#scenario-b-adding-a-new-spectral-band-and-scientific-index)
- [Scenario C: Swapping In Your Own ONNX Model or OTA Fine-Tuning](#scenario-c-swapping-in-your-own-onnx-model-or-ota-fine-tuning)
- [Scenario D: Tuning Gatekeeper, Watchdog, and Compute Budgets](#scenario-d-tuning-gatekeeper-watchdog-and-compute-budgets)
- [Scenario E: Connecting a Custom Data Source or Satellite Bus](#scenario-e-connecting-a-custom-data-source-or-satellite-bus)
- [Scenario F: Ground-Station Integration and GeoJSON Verification](#scenario-f-ground-station-integration-and-geojson-verification)

---

## Scenario A: Adapting to Your Satellite Camera and Band Order

Because Layer 1 normalizes per frame using `float64` `p2`–`p98` percentiles, any bit depth (`uint8`, `Mono10p`, `Mono12p`, `uint16`, `float32`) works without changing Python code:

1. **Reference OrbitLab payloads (`mode: "orbitlab"`):** If your camera writes channels in a non-standard order (for example, `["nir-2", "red", "green", "blue"]` or Sentinel-2 names `["B02", "B03", "B04", "B08"]`), ensure the sidecar metadata populates `bands_saved` or `player.config` declares `bands`. [`OrbitLabFrameAdapter`](../src/adapters/orbitlab_loader.py) automatically maps aliases and reorders channels to match `input.required_bands`.
2. **Local test directories (`mode: "local"`):** [`LocalFrameAdapter`](../src/adapters/local_loader.py) expects `(C, H, W)` `.npy` or `.tif`/`.tiff` arrays whose channel axis already matches the order and length of `input.required_bands`.
3. **Match your tile geometry and band names in [`config/pipeline.yaml`](../config/pipeline.yaml):**

```yaml
runtime:
  tile_size: 256      # Must match your exported ONNX H, W input dimensions

input:
  required_bands:
    - "blue"
    - "green"
    - "red"
    - "nir"
```

---

## Scenario B: Adding a New Spectral Band and Scientific Index

On current 4-band (`blue`, `green`, `red`, `nir`) payloads, Layer 5 computes `ndwi`, `ndvi`, and `turbidity_red_green` in `float64` using reconstructed `(p2, p98)` `band_scale_bounds` and cleanly marks `mndwi` as `{"status": "skipped_missing_bands", "missing_bands": ["swir"]}`.

1. **Activate `mndwi` on a 5-band SWIR satellite (zero new Python code):**
   Add `"swir"` (or supported aliases `"b11"`, `"b12"`, `"swir-1"`, `"swir1"`, `"swir-2"`, `"swir2"`) to `input.required_bands` in [`config/pipeline.yaml`](../config/pipeline.yaml) alongside a 5-channel `.onnx` model accepting `(1, 5, tile, tile)`. Layer 5 automatically detects `"swir"` and activates `mndwi` (`green`, `swir`).
2. **Register a brand-new spectral index plugin (e.g., `ndbi` or `bai`):**
   Declare a `SpectralIndexSpec` and register it via `register_spectral_index()` inside [`src/output/spectral_enrichment.py`](../src/output/spectral_enrichment.py), reusing `_safe_normalized_diff` so negative offsets and zero denominators remain safe:

```python
from src.output.spectral_enrichment import (
    SpectralIndexSpec,
    _safe_normalized_diff,
    register_spectral_index,
)

def _eval_savi_adjacent(bands: dict[str, np.ndarray], flood_mask: np.ndarray) -> dict[str, float | None]:
    land = ~flood_mask
    nir = bands["nir"][land].astype(np.float64, copy=False)
    red = bands["red"][land].astype(np.float64, copy=False)
    diff = _safe_normalized_diff(nir, red)
    finite = diff[np.isfinite(diff)]
    return {"mean_surrounding_land": None if finite.size == 0 else round(float(np.mean(finite)), 6)}

register_spectral_index(
    SpectralIndexSpec(name="custom_land_diff", required_bands=("nir", "red"), evaluator=_eval_savi_adjacent)
)
```

3. **Enable the plugin key under `enrichment.enabled_indices` in [`config/pipeline.yaml`](../config/pipeline.yaml):**

```yaml
enrichment:
  enabled: true
  enabled_indices:
    - "ndwi"
    - "ndvi"
    - "turbidity_red_green"
    - "mndwi"
    - "custom_land_diff"
```

Every plugin runs inside a `try/except` fault-containment wrapper (`_run_plugin`) with strict finite JSON validation (`allow_nan=False`), so a buggy custom formula logs an error status for that index without crashing alert generation.

---

## Scenario C: Swapping In Your Own ONNX Model or OTA Fine-Tuning

[`OnnxFloodEngine`](../src/inference/onnx_engine.py) enforces a strict pickle-free contract so models can be swapped over an orbital link (`< 15 MB`) without rebuilding the container:

- **Format & Size:** Single self-contained `.onnx` file (no `.pt`/`.pkl`, no external `.data` tensor files), IR version `<= 10` (`ir_version: 8`, `opset_version: 17` verified on `onnxruntime==1.19.2`), recommended `< 15 MB`.
- **Input Tensor:** `float32` shape `(1, C, tile_size, tile_size)` normalized per band into `[0.0, 1.0]` (`C == len(input.required_bands)`).
- **Output Tensor:** `float32` shape `(1, 1, tile_size, tile_size)` (or `(1, 2, tile_size, tile_size)` channel `1`, or `(1, tile_size, tile_size)`) containing post-sigmoid probabilities strictly in `[0.0, 1.0]`.

Compute the exact SHA-256 digest and pin it in [`config/pipeline.yaml`](../config/pipeline.yaml) (the frozen production `v2` model digest in [`models/model_manifest.json`](../models/model_manifest.json) is `64d25705cbff3053e8600a9ed7194f049e8afa8e752da7b42fee67fa58923dc2`):

```bash
.venv/bin/python -c "from src.inference.onnx_engine import compute_file_sha256; print(compute_file_sha256('models/your_model.onnx'))"
```

```yaml
inference:
  model_path: "models/your_model.onnx"
  expected_sha256: "<paste-64-hex-sha256-here>"
  use_gpu: true
```

---

## Scenario D: Tuning Gatekeeper, Watchdog, and Compute Budgets

Every field in [`config/pipeline.yaml`](../config/pipeline.yaml) is strictly validated by [`src/schemas.py`](../src/schemas.py) at startup:

| Config Key | Default | What Happens If You Raise It | What Happens If You Lower It |
|---|---|---|---|
| `runtime.mode` | `"orbitlab"` | — | Set `"local"` to read `.npy`/`.tif` from `input.local_data_dir` |
| `runtime.wall_clock_budget_sec` | `1080` | Allows longer downlink/inference passes | Stops loop earlier with `budget_exhausted: true` |
| `runtime.tile_size` | `256` | Fewer tiles per frame; higher peak GPU/RAM | Smaller memory tiles; must match ONNX input H, W |
| `runtime.max_memory_mb` | `2048` | Larger ORT `gpu_mem_limit` CUDA arena | Tighter CUDA arena cap before CPU fallback |
| `gatekeeper.min_sharpness_laplacian` | `25.0` | Rejects slightly soft scenes more aggressively | Lets softer/hazier scenes reach ONNX inference |
| `gatekeeper.max_cloud_fraction` | `0.85` | Tolerates heavier upstream `cloud_meta_pct` | Rejects partly cloudy scenes earlier on CPU |
| `gatekeeper.max_bright_pixel_fraction` | `0.85` | Tolerates brighter snow/glint scenes | Rejects scenes with smaller bright cloud decks |
| `inference.flood_prob_threshold` | `0.5` | Higher precision, fewer flood pixels | Higher recall, larger predicted water masks |
| `inference.alert_area_fraction_threshold` | `0.05` | Emits GeoJSON only for larger floods | Emits GeoJSON (and triggers double-check) on smaller water bodies |
| `watchdog.enable_double_check_on_alert` | `true` | — | Set `false` to skip 2x SEU re-run (not recommended for flight) |
| `watchdog.max_double_check_diff` | `0.02` | Tolerates slightly more floating-point drift | Stricter pixelwise parity gate between pass 1 and pass 2 |
| `enrichment.enabled` | `true` | — | Set `false` to omit spectral enrichment from alerts |

---

## Scenario E: Connecting a Custom Data Source or Satellite Bus

To ingest imagery from a custom spacecraft bus, stream protocol, or file format without modifying Layers 2–5, write a small adapter class exposing `stream_frames() -> Iterator[FramePacket]` and pass it into `EdgeSentinelPipeline(config, adapter=YourAdapter(config))`:

1. Read strictly one image at a time inside the generator loop (`yield`), never caching the pass in RAM.
2. Reorder bands to match `config.input.required_bands` and normalize with `normalize_frame_chw_with_bounds(raw_chw)` so `band_scale_bounds` stays populated for Layer 5.
3. Use `deduplicate_frame_id()`, `coerce_wgs84_bbox()`, and `validate_cloud_pct()` from [`src/schemas.py`](../src/schemas.py) so every yielded `FramePacket` satisfies downstream invariants.

---

## Scenario F: Ground-Station Integration and GeoJSON Verification

Every alert downlinked to ground is a standard RFC 7946 `FeatureCollection` signed with `payload_sha256` using `canonical_json` (`sort_keys=True, separators=(",", ":"), allow_nan=False`) before `payload_sha256` is inserted (see [`experiments/sample_real_alert.geojson`](../experiments/sample_real_alert.geojson)):

```python
import hashlib, json
from pathlib import Path

alert = json.loads(Path("Mekong_1443339_57029578_alert.geojson").read_text(encoding="utf-8"))
props = alert["properties"]
expected_sig = props.pop("payload_sha256")
canonical = json.dumps(alert, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

assert hashlib.sha256(canonical).hexdigest() == expected_sig
assert props["double_check_ran"] is True
```

Once verified, load the `.geojson` directly in QGIS or `geopandas` and subtract a static water reference mask (such as JRC Global Surface Water) to separate newly inundated floodplains from permanent river channels.

---

Licensed under the **[Apache License 2.0](../LICENSE)** (`Copyright 2027 Subhasish Mohapatra`; see **[NOTICE](../NOTICE)** for third-party attribution notices).
