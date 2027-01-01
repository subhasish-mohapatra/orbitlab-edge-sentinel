<div align="center">

# OrbitLab Edge Sentinel

**Open, fault-tolerant 5-layer edge inference runtime for orbital Earth Observation (EO) flood mapping—built for satellite developers, disaster-response engineers, and researchers to run or adapt freely for personal and commercial missions.**

![License](https://img.shields.io/badge/License-Apache--2.0-0F172A?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-linux%2Farm64-0284C7?style=flat-square)
![Model](https://img.shields.io/badge/Model-7.56%20MB%20ONNX-0284C7?style=flat-square)
![Test IoU](https://img.shields.io/badge/Test%20IoU-71.64%25-059669?style=flat-square)
![Compression](https://img.shields.io/badge/Compression-398.74x-059669?style=flat-square)
![SEU Defense](https://img.shields.io/badge/SEU%20Defense-100%25-059669?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-136%20%2F%20136-059669?style=flat-square)

</div>

An Earth-observation satellite passing over a flooded river basin faces four hard physical constraints at once: raw multi-band optical images weigh several megabytes per frame, orbital S/X-band radio passes last only minutes, cloud decks or camera motion blur ruin optical pixels before inference begins, and cosmic radiation can silently flip bits in storage or GPU memory. **OrbitLab Edge Sentinel** addresses this onboard (with `tm2space/aicube-base:latest` on `linux/arm64` and `OrbitLabFrameAdapter` as the verified reference runtime/container): it streams one raw frame at a time, rejects blurry or cloud-covered frames on CPU at zero inference cost, runs a compact `7.56 MB` (`7,924,117` bytes) pickle-free ONNX model across `256x256` tiles, halts or re-runs suspicious frames against radiation bit flips, and packs verified flood boundaries plus radiometric spectral indicators (`NDWI`, `NDVI`, `turbidity_red_green`) into `1,572`–`6,556` byte RFC 7946 GeoJSON alerts ready for downlink.

| Alert Compression (`aarch64`) | Peak `aarch64` RAM | Radiation SEU Defense | Test Accuracy (`90` chips) |
| :---: | :---: | :---: | :---: |
| **`398.74x`** | **`247.55 MB`** | **`100.0%`** | **`71.64%` IoU** |
| `99.83%` pass downlink reduction | `1.07s` reboot resume (`6/6` skipped) | `30 / 30` GPU faults + 1-bit abort | `89.33%` CPU ORT precision |

<details>
<summary><strong>Full Verified Telemetry & Provenance Table</strong> (all figures verbatim from JSON artifacts)</summary>

| Metric | Verified Value | Source Artifact |
|---|---|---|
| Verified Reference Container | `tm2space/aicube-base:latest` (`linux/arm64`, Python `3.10.12`, `numpy 2.2.6`, `onnxruntime==1.19.2`) | [`Dockerfile`](Dockerfile), [`requirements.txt`](requirements.txt) |
| Production Model (`v2`) | `MobileNetV2FloodUNet` (`1,985,217` params, IR `8`, Opset `17`, pickle-free `.onnx`) | [`models/model_manifest.json`](models/model_manifest.json) |
| Model Artifact Size | `7.557 MB` (`7,924,117` bytes, `< 15 MB` orbital OTA cap) | [`models/model_manifest.json`](models/model_manifest.json) |
| Pinned Model SHA-256 | `64d25705cbff3053e8600a9ed7194f049e8afa8e752da7b42fee67fa58923dc2` | [`models/model_manifest.json`](models/model_manifest.json) |
| Test Accuracy (PyTorch CUDA eval, `90` chips) | `71.64%` Water IoU / `83.48%` F1 / `89.29%` Precision / `78.37%` Recall | [`models/model_manifest.json`](models/model_manifest.json) |
| Test Accuracy (ORT CPU `clean_s2`, `90` chips) | `71.63%` Water IoU / `83.47%` F1 / `89.33%` Precision / `78.33%` Recall | [`experiments/stress_suite_results.json`](experiments/stress_suite_results.json) |
| Live `aarch64` Alert Compression (4 alerts) | `398.74x` (`8,388,608` B raw `uint16` -> `21,038` B GeoJSON; `99.75%` / `99.7492%` reduction) | [`experiments/arm64_container_bench.json`](experiments/arm64_container_bench.json) |
| Live `aarch64` Pass Downlink Reduction (6 frames) | `99.83%` (`99.8328%`; `12,583,680` B raw input -> `21,038` B output) | [`experiments/arm64_container_bench.json`](experiments/arm64_container_bench.json) |
| Peak Process RAM (`ru_maxrss`, `aarch64`) | `247.55 MB` (`247.55078125 MB`) cold pass; `176.56 MB` (`176.55859375 MB`) resume pass | [`experiments/arm64_container_bench.json`](experiments/arm64_container_bench.json) |
| Radiation SEU Defense | `100.0%` (`30 / 30` mid-GPU faults caught, `0` leaked) + pre-load 1-bit disk abort | [`experiments/stress_suite_results.json`](experiments/stress_suite_results.json) |
| Verification Test Suite | `136 / 136` `pytest` tests passing (unit + E2E + Round 1 & Round 2 adversarial) | [`tests/`](tests/) |

</details>

---

## Real Orbital Flood Inference (Raw Optical -> Verified GeoJSON)

![Real Orbital Flood Inference: Raw Optical to Verified GeoJSON](docs/assets/05_real_flood_inference.png)

Onboard `linux/arm64`, real `Sen1Floods11` frame `Mekong_1443339` (`2,097,152` B raw `uint16` / `2.10 MB`) is segmented at `73.10%` flood (`93.36%` `NDWI` water agreement) and downlinked as a `1,572 B` GeoJSON alert (`1,334.07x` compression across `2` features). On the unseen `bolivia` holdout `Bolivia_129334`, `39.79%` inundation (`96.40%` `NDWI` agreement) compresses to `6,539 B` across `16` features (`320.71x`).

---

## 5-Layer Flight Architecture

![5-Layer Flight Architecture](docs/assets/01_architecture_pipeline.png)

All configuration lives in [`config/pipeline.yaml`](config/pipeline.yaml), all inter-layer payloads are immutable `@dataclass(frozen=True)` contracts in [`src/schemas.py`](src/schemas.py), and [`src/main.py`](src/main.py) is a `47`-line thin CLI conductor driving [`EdgeSentinelPipeline`](src/pipeline.py).

| Layer | Module | Role & Fault Isolation | Running Example: `Mekong_1443339` (`512x512`) |
|---|---|---|---|
| **1. Ingestion & Normalization** | [`src/adapters/`](src/adapters/) | Streams 1 frame at a time (`O(1)` memory); reorders `bands_saved`; `p2`–`p98` `float64` stretch -> `float32` `[0, 1]` | Reads `Mekong_1443339.npy` (`2,097,152` B `uint16` / `2,097,280` B on disk); saves `(p2, p98)` `band_scale_bounds` |
| **2. Quality Gatekeeper** | [`src/gatekeeper/`](src/gatekeeper/quality_filter.py) | `3x3` median -> Gaussian -> `4.0 *` Laplacian variance; rejects clouds (`> 0.85`) & blur (`< 25.0`) on CPU | Crisp, cloud-free -> passes to Layer 3 (`chaos_01_cloudy`, `chaos_02_blurred_flat` rejected at `0.0 ms`) |
| **3. ONNX Inference Engine** | [`src/inference/`](src/inference/onnx_engine.py) | Single-open `os.open` + `fstat(S_ISREG)`; verifies `expected_sha256` on RAM bytes before `ort.InferenceSession` | Streams four `256x256` edge-padded tiles (`batch=1`, `CUDA -> CPU` fallback) -> `73.10%` flood map |
| **4. Integrity Watchdog** | [`src/watchdog/`](src/watchdog/integrity_guard.py) | Re-hashes unresolved `.onnx` path per frame; checks finite `[0, 1]` bounds; reruns alerts (`>= 0.05`, `diff <= 0.02`) | Verifies `64d25705cbff3053...`, triggers 1 rerun (`double_check_max_diff: 0.0 <= 0.02`) |
| **5. Alert Packer & Checkpointer** | [`src/output/`](src/output/) | `<= 64x64` BFS regions -> WGS84 GeoJSON + `float64` spectral enrichment + `O_NOFOLLOW` `fsync` JSONL | Emits `Mekong_1443339_57029578_alert.geojson` (`1,572` B, **`1,334.07x`**) + `NDWI 0.224112` + `checkpoint.jsonl` |

### Why Each Layer Is Engineered This Way

- **Layer 1 (Constant `O(1)` Memory & Sensor Agnosticism):** Jetson Orin NX shares `16 GB` unified CPU/GPU RAM across OS and payload tasks, so [`LocalFrameAdapter`](src/adapters/local_loader.py) and [`OrbitLabFrameAdapter`](src/adapters/orbitlab_loader.py) never buffer sibling frames. They reorder `bands_saved` / `selected_bands`, isolate malformed sidecars or metadata getters per frame, clamp `wait_for_next_image` polling to remaining `wall_clock_budget_sec` (`1080s` default, draining immediately when `total_guidance_targets == 0`), deduplicate colliding `frame_id`s (`__2`, `__3`), block symlink escapes via `resolve(strict=True).is_relative_to(...)`, reject `NaN`/`Inf`/`np.complexfloating`, and compute `p2`–`p98` in `float64` with `0.5x` overflow protection inside [`normalize_frame_chw_with_bounds`](src/adapters/normalizer.py).
- **Layer 2 (Median-Preconditioned Sharpness & Alias-Aware Clouds):** Filtering `3x3 median -> [1,2,1; 2,4,2; 1,2,1]/16 Gaussian` before `4.0 * Laplacian variance` (`_LOG_SCALE_CALIBRATION`) strips hot pixels and shot noise without shifting the `min_sharpness_laplacian: 25.0` threshold, while checking `cloud_meta_pct` / `max_cloud_coverage > 0.85` plus visible-band (`blue`, `green`, `red`, `b02`/`b03`/`b04`/`b2`/`b3`/`b4`) saturation (`>= 0.80` fraction `> 0.85`).
- **Layer 3 (Zero-TOCTOU Pickle-Free Execution):** Passing a path string to ONNX Runtime after hashing allows a TOCTOU swap; opening `os.open` + `os.fstat(S_ISREG)` once, checking `expected_sha256` against the exact `7,924,117` RAM bytes, and loading `ort.InferenceSession(model_bytes)` directly (with `.onnx`-only enforcement, `gpu_mem_limit` via `max_memory_mb: 2048`, and `CUDAExecutionProvider` -> `CPUExecutionProvider` fallback) eliminates load-time races and `.pt`/`.pkl` deserialization risks.
- **Layer 4 (Cosmic Radiation Fail-Stop & SEU Redundancy):** Keeping the unresolved `self._model_path` catches runtime symlink swaps (`aborted_weight_corruption: true`), while re-running any frame with `enable_double_check_on_alert: true` and `flood_fraction >= 0.05` (`alert_area_fraction_threshold`) verifies pixelwise agreement (`max_diff <= 0.02`, `max_double_check_diff`) and isolates transient rerun exceptions as Watchdog rejections.
- **Layer 5 (Crash-Safe Persistence & Physical Ratios):** [`AtomicCheckpointer`](src/output/checkpointer.py) checks the trailing `\n` byte before appending to `checkpoint.jsonl` under `os.O_NOFOLLOW` + `S_ISREG` + `os.fsync` + `_fsync_dir`, reads in binary mode to survive non-UTF-8/NUL bytes, and excludes `weight_corruption_abort` from resume. [`InsightPacker`](src/output/insight_packer.py) extracts `<= 16` BFS regions on a `<= 64x64` mask, signs canonical JSON with `payload_sha256`, writes via `NamedTemporaryFile` + `fsync` + `os.replace`, and invokes [`spectral_enrichment.py`](src/output/spectral_enrichment.py) to reconstruct `NDWI`, `NDVI`, `turbidity_red_green`, and `mndwi` in `float64` (rejecting negative reflectance offsets).

---

## Adapt to Your Satellite Mission

Every sensor mapping, band list, spectral plugin, model digest, and runtime budget is documented in the standalone **[Earth Observation Mission Customization Manual](docs/customization_manual.md)**.

| Scenario | Mission Goal | Primary Files Touched | Manual Section |
|---|---|---|---|
| **A** | Adapt camera bit-depth (`uint8`/`Mono10p`/`Mono12p`/`uint16`/`float32`), `bands_saved`, & `tile_size` | [`config/pipeline.yaml`](config/pipeline.yaml) | [Camera & Band Order](docs/customization_manual.md#scenario-a-adapting-to-your-satellite-camera-and-band-order) |
| **B** | Enable `MNDWI` (SWIR) or register a custom `SpectralIndexSpec` plugin | [`config/pipeline.yaml`](config/pipeline.yaml), [`src/output/spectral_enrichment.py`](src/output/spectral_enrichment.py) | [Spectral Bands & Indices](docs/customization_manual.md#scenario-b-adding-a-new-spectral-band-and-scientific-index) |
| **C** | Swap in a `< 15 MB` single-file `.onnx` model (`IR <= 10`) & pin SHA-256 | [`config/pipeline.yaml`](config/pipeline.yaml), `models/` | [ONNX Swap & OTA](docs/customization_manual.md#scenario-c-swapping-in-your-own-onnx-model-or-ota-fine-tuning) |
| **D** | Tune all `12` Gatekeeper, Watchdog, Inference, & Budget YAML thresholds | [`config/pipeline.yaml`](config/pipeline.yaml) | [12-Row Budget Tuning Table](docs/customization_manual.md#scenario-d-tuning-gatekeeper-watchdog-and-compute-budgets) |
| **E** | Connect a custom spacecraft bus or stream adapter via `stream_frames()` | Custom adapter + [`src/schemas.py`](src/schemas.py) | [Custom Layer 1 Adapter](docs/customization_manual.md#scenario-e-connecting-a-custom-data-source-or-satellite-bus) |
| **F** | Verify `payload_sha256` on ground & subtract static JRC surface water | Ground ingest script | [Ground-Station Verification](docs/customization_manual.md#scenario-f-ground-station-integration-and-geojson-verification) |

> [!TIP]
> Adding `"swir"` (or aliases `"b11"`, `"b12"`, `"swir-1"`, `"swir1"`, `"swir-2"`, `"swir2"`) to `input.required_bands` in [`config/pipeline.yaml`](config/pipeline.yaml) alongside a 5-channel `.onnx` model automatically activates `MNDWI` (`green`, `swir`) in Layer 5 with **zero Python edits**.

---

## Verified Benchmarks (Unmocked Experiments)

### 1. Live `linux/arm64` Downlink Compression & Crash-Resume

![Live ARM64 Downlink Compression and Memory](docs/assets/02_downlink_and_memory.png)

Executed inside `orbitlab-edge-sentinel:dev` (`uname -m = aarch64`, `CPUExecutionProvider` under Docker QEMU emulation on `amd64`, pinned `expected_sha256: 64d25705cbff3053e8600a9ed7194f049e8afa8e752da7b42fee67fa58923dc2`) across `4` real `Sen1Floods11` chips + `3` chaos frames (`chaos_01_cloudy.npy`, `chaos_02_blurred_flat.npy`, `chaos_03_corrupt_zero_byte.npy`). Across the 4 flood alerts, downlink volume shrinks **`398.74x`** (`8,388,608` B raw `uint16` -> `21,038` B GeoJSON; `99.8328%` 6-frame pass reduction) with `247.55 MB` peak RAM and **`1.07s`** reboot resume (`6 / 6` frames skipped, `176.56 MB` RAM).

<details>
<summary><strong>Full 7-Frame Breakdown, Cold vs. Resume Telemetry & Verified GeoJSON Payload</strong></summary>

#### Per-Frame Execution Breakdown (`run1_cold_pass`)

| Input Frame | Split / Type | Status | Flood Frac | Raw `uint16` Bytes | Alert Bytes | Compression (vs. `uint16`) | Latency (QEMU CPU) | Spectral Summary (`NDWI` / `NDVI` / `Turbidity`) |
|---|---|---|---|---|---|---|---|---|
| `Bolivia_129334` | `bolivia` | `alert` (`16` features) | `39.79%` | `2,097,152` (`2,097,280` `.npy`) | `6,539` | `320.71x` (`99.6882%`) | `12,489.45 ms` | `0.350338` (`96.40%` agree) / `0.253907` / `0.644898` |
| `Bolivia_314919` | `bolivia` | `alert` (`16` features) | `17.51%` | `2,097,152` (`2,097,280` `.npy`) | `6,556` | `319.88x` (`99.6874%`) | `12,308.89 ms` | `0.267170` (`71.84%` agree) / `0.267185` / `0.748806` |
| `India_399883` | `test` | `alert` (`16` features) | `50.64%` | `2,097,152` (`2,097,280` `.npy`) | `6,371` | `329.17x` (`99.6962%`) | `12,840.55 ms` | `0.184514` (`99.00%` agree) / `0.279602` / `0.940671` |
| `Mekong_1443339` | `test` | `alert` (`2` features) | `73.10%` | `2,097,152` (`2,097,280` `.npy`) | `1,572` | **`1,334.07x` (`99.925%`)** | `12,620.77 ms` | `0.224112` (`93.36%` agree) / `0.442343` / `1.048926` |
| `chaos_01_cloudy` | chaos (`94.0%` cloud meta) | `rejected_gatekeeper` | — | `2,097,280` (`.npy`) | `0` | — | `0.0 ms` | Skipped inference |
| `chaos_02_blurred_flat` | chaos (linear ramp) | `rejected_gatekeeper` | — | `2,097,280` (`.npy`) | `0` | — | `0.0 ms` | Skipped inference |
| `chaos_03_corrupt_zero_byte` | chaos (`0`-byte file) | skipped Layer 1 | — | `0` | `0` | — | — | Logged warning, pass survived |

#### Cold Pass vs. Crash-Resume Comparison

| Telemetry Field | Run 1 (`run1_cold_pass`) | Run 2 (`run2_checkpoint_resume`) |
|---|---|---|
| `frames_seen` | `6` | `6` |
| `frames_skipped_checkpoint` | `0` | `6` (`100%` resumed) |
| `frames_rejected_gatekeeper` | `2` | `0` |
| `frames_inferred` | `4` | `0` |
| `alerts_emitted` | `4` (`payload_sha256` verified) | `0` |
| `frames_errored` / `frames_watchdog_failed` | `0` / `0` | `0` / `0` |
| `total_raw_bytes` -> `total_output_bytes` | `12,583,680` B -> `21,038` B | `0` B -> `0` B |
| `downlink_reduction_pct` (6-frame pass) | `99.8328%` | `0.0%` (resumed) |
| Aggregate Alert Compression (4 alerts vs `8,388,608` B `uint16`) | `398.74x` (`99.7492%` reduction) | — |
| `peak_ram_mb` (`ru_maxrss`) | `247.55 MB` (`247.55078125 MB`) | `176.56 MB` (`176.55859375 MB`) |
| `total_inference_ms` | `50,259.66 ms` (QEMU `aarch64` CPU) | `0.0 ms` |
| `wall_clock_elapsed_sec` (`host_wall_sec`) | `105.86s` (`110.751s`) | **`1.07s`** (`6.149s` incl. container spin-up) |

#### Verified Sample GeoJSON (`Mekong_1443339_57029578_alert.geojson`, `1,572` B)

```json
{
  "type": "FeatureCollection",
  "properties": {
    "frame_id": "Mekong_1443339",
    "aoi_name": "test_Mekong_1443339",
    "capture_time_utc": "2027-01-01T12:00:00Z",
    "flood_fraction": 0.73101806640625,
    "model_sha256": "64d25705cbff3053e8600a9ed7194f049e8afa8e752da7b42fee67fa58923dc2",
    "payload_sha256": "dd07f933e66a017fcd532edaba7cbaf09b98fc9f8a7d77faee15bb2b11201cc7",
    "double_check_ran": true,
    "double_check_max_diff": 0.0,
    "execution_provider": "CPUExecutionProvider",
    "raw_bytes": 2097280,
    "spectral_enrichment": {
      "enabled": true,
      "radiometric_reconstructed": true,
      "indices": {
        "ndwi": {"mean_in_flood": 0.224112, "positive_water_agreement_fraction": 0.933565, "status": "ok"},
        "ndvi": {"mean_surrounding_land": 0.442343, "vegetated_adjacent_fraction": 0.82047, "status": "ok"},
        "turbidity_red_green": {"mean_in_flood": 1.048926, "status": "ok"},
        "mndwi": {"missing_bands": ["swir"], "status": "skipped_missing_bands"}
      }
    }
  },
  "features": [
    {"type": "Feature", "properties": {"region_id": 0, "area_fraction": 0.73093, "pixel_bbox": [0, 0, 512, 512]}},
    {"type": "Feature", "properties": {"region_id": 1, "area_fraction": 8.8e-05, "pixel_bbox": [504, 120, 512, 136]}}
  ]
}
```

*Sources: [`experiments/arm64_container_bench.json`](experiments/arm64_container_bench.json), [`experiments/sample_real_alert.geojson`](experiments/sample_real_alert.geojson).*

</details>

---

### 2. Model Provenance (`v1` vs `v2`) & Unseen CubeSat Sensor Shift

![Model Upgrade and Unseen CubeSat Sensor Shift](docs/assets/03_model_and_sensor_shift.png)

Trained strictly on commercial-compatible **Sen1Floods11 v1.1 Hand-Labeled** (`CC-BY-4.0`, explicitly avoiding `WorldFloodsv2` `CC-BY-NC-4.0`) across `4` Sentinel-2 L1C bands (`B2` Blue, `B3` Green, `B4` Red, `B8` NIR; `uint16` `(4, 512, 512)` chips + `int8` `-1`/`0`/`1` masks: `252` train, `89` val, `90` test, `15` out-of-region `bolivia` holdout = `446` chips). Upgrading from scratch `v1` `CompactFloodUNet` to ImageNet-pretrained `v2` `MobileNetV2FloodUNet` (`0.5 * BCEWithLogits + 0.5 * Dice`, AdamW + CosineAnnealingLR, `batch_size: 8`, `0.25x` encoder `features[:18]` / `1.0x` decoder, BGR+NIR first conv) raises Test Water IoU by **`+7.45 pp`** (`64.18%` -> **`71.64%`**) inside a `7.557 MB` single-file `.onnx`. Benchmark A (`synthetic_corruptions_in_training: false`, `zero_train_eval_overlap_verified: true`) reveals true out-of-distribution CubeSat sensitivity—addressable post-launch via `< 15 MB` OTA fine-tuning on target-mission CubeSat frames without container rebuilds.

<details>
<summary><strong>Full v1 vs. v2 Split Table, Scientific Integrity Controls & Benchmark A Sensor Shift Matrix</strong></summary>

#### Architecture Comparison (`v1` Scratch vs. `v2` Frozen)

| Metric / Split | `v1` `CompactFloodUNet` (Scratch) | `v2` `MobileNetV2FloodUNet` (Frozen) | Delta (`v2 - v1`) |
|---|---|---|---|
| Parameters | `1,281,217` | `1,985,217` | `+704,000` |
| Exported `.onnx` Size | `4.8852 MB` (`5,122,533` B) | `7.557 MB` (`7,924,117` B) | `+2.67 MB` (still `< 15 MB`) |
| ONNX Parity `max_abs_diff` | `1.788e-06` | `9.477e-06` (`9.47713851928711e-06`) | `< 1e-4` gate |
| Best Epoch (Val IoU Selection) | `28 / 40` | `37 / 50` | — |
| **Val (`89` chips, `20,294,725` px)** | `63.62%` IoU / `77.77%` F1 / `80.50%` P / `75.21%` R / `95.26%` Acc | **`70.90%` IoU / `82.97%` F1 / `86.39%` P / `79.82%` R / `96.39%` Acc** | **`+7.28 pp` IoU** |
| **Test (`90` chips, `20,517,367` px)** | `64.18%` IoU / `78.19%` F1 / `84.14%` P / `73.02%` R / `94.90%` Acc | **`71.64%` IoU / `83.48%` F1 / `89.29%` P / `78.37%` R / `96.12%` Acc** | **`+7.45 pp` IoU** |
| **Bolivia (`15` chips, `2,867,815` px)** | `53.67%` IoU / `69.85%` F1 / `89.72%` P / `57.19%` R / `92.17%` Acc | **`55.84%` IoU / `71.66%` F1 / `89.96%` P / `59.54%` R / `92.53%` Acc** | **`+2.16 pp` IoU** |

#### Scientific Integrity & Reproducibility Controls

- **Val-Only Model Selection:** Checkpoints were selected strictly on `val` Water IoU (`best_epoch: 37`), never on `test` or `bolivia`.
- **Train/Eval Normalization Parity (`full_frame_before_crop`):** `Sen1Floods4BandDataset` runs `normalize_frame_chw` across the entire `512x512` raw frame *before* `256x256` cropping, matching Layer 1 runtime preprocessing exactly.
- **Zero Synthetic Corruption Leakage (`synthetic_corruptions_in_training: false`):** Training used only mild `[0.90, 1.10]` per-band illumination gain (`p=0.5`) and flips/90-degree rotations—zero synthetic CubeSat blur, MTF softening, striping, or read/shot noise was injected during training.
- **Single-File Pickle-Free Export:** [`training/train_flood_model.py`](training/train_flood_model.py) embeds `torch.sigmoid` in the exported graph, clamps IR version `<= 10` (`ir_version: 8`, `opset_version: 17`) for `onnxruntime==1.19.2`, strips external `.data` sidecars, and verifies numerical parity against PyTorch (`9.47713851928711e-06 < 1e-4`).
- **Git Exclusion:** Binary weights (`models/*.onnx`) and raw dataset chips (`data/`) stay out of Git via [`.gitignore`](.gitignore). Training scripts (`training/`) and `.pt`/`.pkl` files are excluded from the flight container via [`.dockerignore`](.dockerignore).

#### Benchmark A: Unseen CubeSat Sensor Vulnerability (`seed: 42`, `CPUExecutionProvider`)

- **`moderate_unseen_cubesat`:** Pre-Layer-1 `2x` bilinear MTF softening (`alpha=0.35`), band gain drift `[0.85, 1.15]`, pushbroom column striping `+/-2.5%`, Poisson shot noise (`scale=0.25 e-/DN`), and Gaussian read noise (`std=30 DN`).
- **`severe_unseen_cubesat`:** Pre-Layer-1 `1D` `5px` motion blur, band drift `[0.70, 1.30]`, pushbroom striping `+/-6%` + `2` dead/hot columns, Poisson shot noise (`scale=0.05 e-/DN`), and read noise (`std=80 DN`).

| Split | Tier | Water IoU | Water F1 | Precision | Recall | Mean Latency | Gatekeeper Rejects | Alert Chips | Mean NDWI Agreement |
|---|---|---|---|---|---|---|---|---|---|
| **`test`** (`90` chips, `20,517,367` px) | `clean_s2` | `71.63%` | `83.47%` | `89.33%` | `78.33%` | `62.38 ms` | `4 / 90` (`motion_blur_or_flat_frame`) | `43` | `52.65%` |
| **`test`** (`90` chips) | `moderate_unseen_cubesat` | `34.49%` | `51.29%` | `82.67%` | `37.17%` | `89.78 ms` | `5 / 90` (`motion_blur_or_flat_frame`) | `28` | `62.49%` |
| **`test`** (`90` chips) | `severe_unseen_cubesat` | `20.98%` | `34.68%` | `69.97%` | `23.05%` | `65.81 ms` | `2 / 90` (`motion_blur_or_flat_frame`) | `20` | `58.18%` |
| **`bolivia`** (`15` chips, `2,867,815` px) | `clean_s2` | `55.82%` | `71.65%` | `90.03%` | `59.50%` | `60.56 ms` | `0 / 15` | `10` | `53.69%` |
| **`bolivia`** (`15` chips) | `moderate_unseen_cubesat` | `62.19%` | `76.68%` | `80.36%` | `73.33%` | `57.57 ms` | `0 / 15` | `11` | `55.98%` |
| **`bolivia`** (`15` chips) | `severe_unseen_cubesat` | `55.81%` | `71.64%` | `81.06%` | `64.18%` | `60.73 ms` | `0 / 15` | `10` | `59.30%` |

- On `test`, uncalibrated CubeSat optical softening, pushbroom striping, and noise cause conservative recall collapse (`78.33%` -> `37.17%` -> `23.05%`) while maintaining `82.67%` / `69.97%` precision; on sediment-heavy `bolivia`, noise/drift shifts operating point toward higher recall (`59.50%` -> `73.33%` / `64.18%`) at lower precision (`90.03%` -> `80.36%` / `81.06%`).
- Fine-tuning on downlinked target-mission CubeSat frames closes this cross-sensor domain gap via an OTA `< 15 MB` (`7.56 MB`) weight swap + SHA-256 manifest update without redeploying the container image.

*Sources: [`experiments/training_metrics_v1_scratch.json`](experiments/training_metrics_v1_scratch.json), [`experiments/model_manifest_v1_scratch.json`](experiments/model_manifest_v1_scratch.json), [`experiments/training_metrics.json`](experiments/training_metrics.json), [`models/model_manifest.json`](models/model_manifest.json), [`experiments/stress_suite_results.json`](experiments/stress_suite_results.json).*

</details>

---

### 3. Radiation Defense & Adversarial Hardening

![Radiation SEU Defense and Adversarial Hardening](docs/assets/04_seu_and_hardening.png)

On Benchmark B, Watchdog intercepted **`30 / 30` (`100.0%`)** mid-GPU transient faults (`nan_pixel`, `out_of_range_spike`, `silent_in_range_patch_flip`) with `0` corrupted alerts leaked, and halted pre-load (`aborted_weight_corruption: true`, `0` inferred) on a 1-bit `.onnx` disk flip. Across Rounds 1 & 2 **Break -> Flag -> Fix** red-teaming, **`26` real faults** (`8` Round 1 + `18` Round 2 + `Static #2`) were resolved and locked into `136 / 136` passing `pytest` tests. See [`docs/redteam_hardening_log.md`](docs/redteam_hardening_log.md) and [`docs/friction_log.md`](docs/friction_log.md) for full phase evidence and `tm2space/aicube-base:latest` container findings.

<details>
<summary><strong>Benchmark B Matrix, Round 1 & Round 2 Hardening Details & Container Friction Log</strong></summary>

#### Benchmark B: Radiation SEU Defense Verification

| Sub-Benchmark | Fault Vector | Trials / Setup | Outcome | Alerts Emitted / Leaked |
|---|---|---|---|---|
| **B1: Pre-Load Disk 1-Bit Flip** | Byte offset `3,962,058` XOR `0x01` (`sha256` -> `3634449b763cbedf701169f5d05eef3c47fd005442fc19ca30b21bd388ea10dd`) | Single corrupted `.onnx` copy vs. pinned SHA-256 | **`aborted_weight_corruption: true`**, `frames_inferred: 0`, `frames_watchdog_failed: 0` | `0` alerts, `0` files on disk |
| **B2: Mid-GPU Transient SEU (Total)** | All 3 injected pass-1 fault classes | `30` injected faults | **`30 / 30` (`100.0%` catch rate)** | `0` corrupted alerts |
| └─ `nan_pixel` | `NaN` injected into `prob_map_hw` | `10` trials | `10 / 10` (`100.0%`) caught | `0` |
| └─ `out_of_range_spike` | `1.85` spike injected into `prob_map_hw` | `10` trials | `10 / 10` (`100.0%`) caught | `0` |
| └─ `silent_in_range_patch_flip` | `16x16` patch perturbed `+0.15` within `[0.0, 1.0]` | `10` trials | `10 / 10` (`100.0%`) caught | `0` |

#### Adversarial Hardening Progression (`103` -> `119` -> `136 / 136`)

- **Progression:** Baseline (`103` unit & E2E tests) -> Round 1 (`+8` real bugs fixed; `119` tests in [`tests/test_adversarial_redteam.py`](tests/test_adversarial_redteam.py)) -> Defensive Code Minimization (`-21.5%` `src/` lines while preserving `<= 50` lines/function) -> Round 2 (`+18` findings resolved plus `Static #2`; `136 / 136` passing `pytest` tests in [`tests/test_adversarial_redteam_r2.py`](tests/test_adversarial_redteam_r2.py)).
- **Round 1 (`8` real bugs fixed, `6` defenses held; `16` tests):** Eliminated stream crashes on 0-byte/corrupt/`.nan` `.npy` files, malformed/`NaN` sidecars, inverted/out-of-range WGS84 bboxes, transient Watchdog rerun exceptions, binary/non-UTF-8/NUL `checkpoint.jsonl` corruption, negative-reflectance sign inversions in `NDWI`/`turbidity_red_green`, and uncaught per-frame pipeline faults.
- **Round 2 (`18` findings resolved `RT2-01`..`RT2-19` excl. unshipped `RT2-06`, plus `Static #2`; `17` tests):**
  - **Zero-TOCTOU Load (`RT2-04`, `RT2-01`, `RT2-13`):** Single-open `os.open` + `os.fstat(S_ISREG)` buffers `.onnx` bytes and validates `expected_sha256` before `ort.InferenceSession(model_bytes)` creation, preserving unresolved `Path` for runtime symlink swap checks.
  - **POSIX Crash & Symlink Hardening (`RT2-02`, `RT2-03`, `RT2-12`, `RT2-14`):** Enforces `os.O_NOFOLLOW`, `S_ISREG`, EOF newline checking before appending `checkpoint.jsonl`, `os.fsync(fd)` + directory `_fsync_dir`, and excludes `weight_corruption_abort` entries from `load_completed_frame_ids()`. Enforces `resolve(strict=True).is_relative_to` on local frames/sidecars and refuses symlink overwrites in `atomic_write_json`.
  - **Median-Preconditioned LoG Gatekeeper (`RT2-05`):** `3x3 median -> Gaussian -> 4.0 * Laplacian variance` stops `sigma=0.008` Gaussian noise on 5px-blurred imagery (`4.55 < 25.0`) and 5px-blurred imagery with 2 dead/hot columns (`3.74 < 25.0`), rejecting `4 / 90` degraded `Sen1Floods11` `test` chips (`Paraguay_34417`: `0.00`, `Sri-Lanka_849649`: `12.42`, `Sri-Lanka_450918`: `14.55`, `Sri-Lanka_1049830`: `17.34`) and `0 / 15` `bolivia` chips (`min = 45.64`, `median = 69.90`).
  - **Loader, `float64` & Schema Safety (`RT2-07`..`RT2-11`, `RT2-15`..`RT2-19`, `Static #2`):** Reorders channels via `bands_saved`, clamps `wait_for_next_image` to remaining budget, deduplicates colliding `frame_id`s (`__2`, `__3`), recognizes `B02`/`B03`/`B04` visible aliases, evaluates percentiles and spectral enrichment in `float64` without overflow, rejects `np.complexfloating` arrays, and rejects case/whitespace duplicate band names.

#### `tm2space/aicube-base:latest` Reference Container Friction

1. **Monolithic Base Image (`11.3 GB` compressed / `32.1 GB` unpacked):** Bundles PyTorch, TensorFlow, CUDA, OpenCV `4.12.0`, `rasterio` `1.4.4`, `numpy 2.2.6`, and `PyYAML` `6.0.3`, creating heavy workstation pull/unpack I/O even for ONNX-only payloads.
2. **Missing `onnxruntime`:** Not pre-installed in the base image; [`Dockerfile`](Dockerfile) installs [`requirements.txt`](requirements.txt) cleanly at build time.
3. **Python `3.10.12` + `numpy 2.2.6` Pinning:** `onnxruntime>=1.24` dropped Python `3.10`, while unpinned older installs risk NumPy `2.x` ABI breaks. [`requirements.txt`](requirements.txt) pins `onnxruntime==1.19.2`, and [`Dockerfile`](Dockerfile) runs a build-time `assert int(numpy.__version__.split('.')[0]) >= 2` check; all flight Python under [`src/`](src/) is AST-verified compatible with Python `3.10`.
4. **`linux/arm64` Emulation on `x86_64` Hosts:** Local developer builds/tests run via Docker QEMU emulation, explaining `12–13s` per-frame CPU latency under `aarch64` emulation vs. `~60–62 ms` native `x86_64` CPU execution in [`experiments/stress_suite_results.json`](experiments/stress_suite_results.json).

</details>

---

## Operational Boundaries

> [!IMPORTANT]
> **Physical & Deployment Limits:** Optical segmentation complements SAR radar, requires external static-water masking for net new floodwater, and requires upstream cloud metadata or calibrated TOA reflectance for uniform overcast screening.

1. **Optical Cloud Blindness During Active Cyclones/Monsoons:** Optical VNIR bands (`Blue`, `Green`, `Red`, `NIR`) cannot penetrate thick cyclone/monsoon cloud cover. Orbital optical edge mapping is **complementary to SAR radar**: SAR maps flood extent through cloud cover during peak storm passage, while optical edge inference delivers high-resolution post-peak flood boundary mapping, drainage/recedence tracking, sediment/turbidity estimation, and surrounding agricultural vegetation (`NDVI`) assessment once cloud cover clears below `0.85`.
2. **Uni-Temporal Surface Water vs. *New* Floodwater:** Single-date segmentation detects all open surface water (`water` vs. `non-water`), including permanent rivers, lakes, and reservoirs. Ground disaster-response systems should subtract a static permanent-water reference layer (such as JRC Global Surface Water) from the compact downlinked GeoJSON polygons to isolate anomalous inundation.
3. **Metadata-Free Overcast Cloud Boundary (`RT2-06`):** As verified in [`docs/redteam_hardening_log.md`](docs/redteam_hardening_log.md), a uniform `9200 +/- 300 DN` overcast deck (`max_rel_range = 0.1263`, `all_spread = 0.0003`) is mathematically scale-identical (`50 * 184 = 9200`) to a low-contrast pan-dark frame (`50 +/- 2 DN`, `max_rel_range = 0.1549`, `all_spread = 0.0041`) under sensor-agnostic `p2-p98` stretching. Without calibrated TOA reflectance metadata, DN-agnostic relative-contrast gating would falsely discard dark water/land scenes; reliable overcast rejection therefore relies on OrbitLab `cloud_meta_pct` / `max_cloud_coverage` sidecars or post-stretch visible saturation.
4. **Host / Container Cgroup RAM Enforcement (`Static Risk #1`):** In-process `RLIMIT_AS` virtual address caps can break CUDA/ORT JIT allocations on Jetson Orin NX `16 GB` unified memory. Memory safety relies on batch-1 `256x256` tiling, `gpu_mem_limit` (`max_memory_mb: 2048`), `ru_maxrss` telemetry (`247.55 MB` measured peak), and container-level cgroup limits (`docker run --memory=4g`).
5. **Production SHA-256 Pinning:** [`config/pipeline.yaml`](config/pipeline.yaml) leaves `expected_sha256: ""` as a valid unpinned sentinel for local smoke tests. Flight and operational deployments should pin `expected_sha256` to `64d25705cbff3053e8600a9ed7194f049e8afa8e752da7b42fee67fa58923dc2` (or the active manifest digest) to enable pre-load bit-rot abort.

---

## Quickstart & Repository Map

```bash
# 1. Run full local verification suite (136 passed)
.venv/bin/pytest -q

# 2. Build reference linux/arm64 container on tm2space/aicube-base:latest
docker build --platform linux/arm64 -t orbitlab-edge-sentinel:dev .

# 3. Run default OrbitLab adapter mode (requires /opt/ilc_player mounts)
docker run --rm --platform linux/arm64 --memory=4g \
  -v "$(pwd)/models:/workspace/models:ro" \
  orbitlab-edge-sentinel:dev

# 4. Run local directory pass inside the ARM64 container
docker run --rm --platform linux/arm64 --memory=4g \
  -v "$(pwd)/models:/workspace/models:ro" \
  -v "/path/to/pass_in:/tmp/pass_in:ro" \
  -v "/path/to/pass_out:/tmp/pass_out" \
  -v "/path/to/local_config.yaml:/tmp/config.yaml:ro" \
  orbitlab-edge-sentinel:dev \
  python3 -m src.main --config /tmp/config.yaml
```

<details>
<summary><strong>Sen1Floods11 Retrain, Benchmark Reproduction & Full Repository Tree</strong></summary>

### Fetch `Sen1Floods11` & Retrain / Export Verified `.onnx`

```bash
# 1. Fetch 4-band (B2, B3, B4, B8) Sen1Floods11 chips + labels (CC-BY-4.0)
.venv-train/bin/python -m training.fetch_sen1floods11 \
  --output-dir data/sen1floods11_4band \
  --splits train val test bolivia

# 2. Train MobileNetV2FloodUNet (v2) and export parity-verified ONNX + manifest
.venv-train/bin/python -m training.train_flood_model \
  --config config/pipeline.yaml \
  --arch mobilenetv2 \
  --data-dir data/sen1floods11_4band \
  --onnx-out models/flood_unet_mobilenet.onnx \
  --metrics-out experiments/training_metrics.json \
  --manifest-out models/model_manifest.json \
  --epochs 50 --batch-size 8 --lr 0.001 --seed 42
```

### Reproduce Unmocked Stress Suite, Container Benchmark & Visual Assets

```bash
# Benchmark A (unseen CubeSat degradation) + Benchmark B (SEU & 1-bit flip defense)
.venv/bin/python experiments/run_stress_suite.py

# Live linux/arm64 container cold pass + crash-resume benchmark
.venv/bin/python experiments/run_arm64_container_bench.py

# Regenerate all 5 high-DPI PNG assets (diagrams 01-04 + Visual #5) in docs/assets/
.venv/bin/python experiments/generate_readme_assets.py
```

### Repository Layout

```text
orbitlab-edge-sentinel/
├── LICENSE                               # Apache License 2.0 (free for personal & commercial use)
├── NOTICE                                # Third-party attribution notices (Apache-2.0 Section 4(d))
├── Dockerfile                            # Reference linux/arm64 container (tm2space/aicube-base:latest)
├── requirements.txt                      # Pinned runtime dependency (onnxruntime==1.19.2)
├── aicube_image_loader.py                # Upstream TakeMe2Space OrbitLab image interface (unmodified)
├── config/
│   └── pipeline.yaml                     # Centralized thresholds, bands, budgets, and enrichment flags
├── src/
│   ├── main.py                           # Thin CLI conductor (47 lines)
│   ├── pipeline.py                       # EdgeSentinelPipeline coordinating Layers 1-5
│   ├── schemas.py                        # Strict YAML validation & frozen inter-layer dataclasses
│   ├── adapters/                         # Layer 1: LocalFrameAdapter, OrbitLabFrameAdapter, p2-p98 normalizer
│   ├── gatekeeper/                       # Layer 2: Median-Gaussian-LoG blur & cloud quality filter
│   ├── inference/                        # Layer 3: Zero-TOCTOU SHA-256 + tiled OnnxFloodEngine
│   ├── watchdog/                         # Layer 4: IntegrityWatchdog (checksum, bounds, SEU rerun)
│   └── output/                           # Layer 5: AtomicCheckpointer, InsightPacker, spectral_enrichment
├── tests/                                # 136 unit, E2E, and Round 1/2 adversarial regression tests
│   ├── test_adapters.py                  # (11 tests)
│   ├── test_adversarial_redteam.py       # (16 tests, Round 1)
│   ├── test_adversarial_redteam_r2.py    # (17 tests, Round 2)
│   ├── test_gatekeeper.py                # (7 tests)
│   ├── test_inference.py                 # (9 tests)
│   ├── test_output.py                    # (5 tests)
│   ├── test_pipeline_e2e.py              # (4 tests)
│   ├── test_schemas.py                   # (47 tests)
│   ├── test_spectral_enrichment.py       # (9 tests)
│   └── test_watchdog.py                  # (11 tests)
├── training/                             # Excluded from flight Docker image via .dockerignore
│   ├── fetch_sen1floods11.py             # Sen1Floods11 4-band + LabelHand downloader
│   ├── model.py                          # CompactFloodUNet (v1) & MobileNetV2FloodUNet (v2)
│   ├── train_flood_model.py              # Training, val selection, and ORT parity ONNX export
│   └── smoke_test_training.py            # End-to-end training + Layer 3/4 smoke verification
├── models/
│   ├── model_manifest.json               # Frozen v2 ONNX SHA-256, parity diff, and split metrics
│   └── flood_unet_mobilenet.onnx         # (git-ignored) Exported 7.56 MB single-file ONNX artifact
├── experiments/
│   ├── arm64_container_bench.json        # Unmocked linux/arm64 cold pass & crash-resume metrics
│   ├── generate_readme_assets.py         # Asset generator producing 5 high-DPI PNGs in docs/assets/
│   ├── model_manifest_v1_scratch.json    # v1 CompactFloodUNet manifest
│   ├── run_arm64_container_bench.py      # Reproducible container benchmark runner
│   ├── run_stress_suite.py               # Reproducible Benchmark A & B runner
│   ├── sample_real_alert.geojson         # Downlinked Mekong_1443339 RFC 7946 GeoJSON sample (1,572 B)
│   ├── stress_suite_results.json         # Unseen CubeSat degradation + 100% SEU defense results
│   ├── training_metrics.json             # Full 50-epoch v2 training curve & split metrics
│   └── training_metrics_v1_scratch.json  # Full 40-epoch v1 scratch baseline metrics
└── docs/
    ├── assets/                           # High-DPI PNG diagrams & real orbital inference visual
    │   ├── 01_architecture_pipeline.png
    │   ├── 02_downlink_and_memory.png
    │   ├── 03_model_and_sensor_shift.png
    │   ├── 04_seu_and_hardening.png
    │   └── 05_real_flood_inference.png
    ├── customization_manual.md           # Standalone EO Mission Customization Manual (Scenarios A-F)
    ├── friction_log.md                   # tm2space/aicube-base:latest container & Python 3.10 findings
    └── redteam_hardening_log.md          # Round 1 & Round 2 Break -> Flag -> Fix verification log
```

</details>

---

## License

- **Original Source Code & Documentation:** Licensed under the **[Apache License 2.0](LICENSE)** (`Apache-2.0`, `Copyright 2027 Subhasish Mohapatra`) — free for personal, academic, and commercial use with attribution. See **[NOTICE](NOTICE)** for full third-party attribution notices under Apache-2.0 Section 4(d).
- **Upstream Interface Exclusion (`aicube_image_loader.py`):** [`aicube_image_loader.py`](aicube_image_loader.py) is an upstream satellite image discovery interface authored by TakeMe2Space (OrbitLab / `tm2space/aicube-base`), retained unmodified for reference container compatibility and integration testing; it is **excluded** from the author's Apache-2.0 copyright claim.
- **Dataset & Pretrained Weights Attribution:** Model weights (`models/flood_unet_mobilenet.onnx`) were initialized from `torchvision` `MobileNetV2` ImageNet weights (PyTorch contributors, `BSD-3-Clause`, adapted to 4-band BGR+NIR input) and trained on **Sen1Floods11 v1.1 Hand-Labeled** (Bonafilia et al. / Cloud to Street, `CC-BY-4.0`, commercial-compatible).
