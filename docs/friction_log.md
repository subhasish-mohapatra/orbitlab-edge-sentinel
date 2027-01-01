# OrbitLab Developer Friction Log

Concrete, verified platform observations captured while building and containerizing **OrbitLab Edge Sentinel** against `tm2space/aicube-base:latest` (`linux/arm64`).

## 1. Monolithic Base Image Size (`11.3 GB` Compressed / `32.1 GB` Unpacked)
- **Observation:** `tm2space/aicube-base:latest` bundles PyTorch, TensorFlow, CUDA, OpenCV (`4.12.0`), `rasterio` (`1.4.4`), `numpy` (`2.2.6`), and `PyYAML` (`6.0.3`) into a single `11.3 GB` compressed (`32.1 GB` unpacked) image.
- **Impact:** Pulling, unpacking, and iterating locally causes heavy disk pressure and I/O stalls on developer workstations, even for edge apps that execute inference solely via lightweight `.onnx` weights.
- **Proposal:** Publish a lean companion base image such as `tm2space/aicube-onnx-base` (Python + CUDA/ONNX Runtime + `rasterio` + `numpy` + `PyYAML`, without PyTorch/TensorFlow) for pure edge-inference workloads.

## 2. Missing `onnxruntime` in `tm2space/aicube-base:latest`
- **Observation:** `onnxruntime` is not pre-installed in `tm2space/aicube-base:latest`, even though the official `orbitlab-sample_app-crop-health` sample app requires `onnxruntime`.
- **Impact:** Containers running ONNX-only inference must install `onnxruntime` at image build time and verify wheel resolution against the base environment.
- **Proposal:** Pre-install an `onnxruntime` build matched to the container's Python, NumPy, and CUDA ABI in the base image (or in the suggested `aicube-onnx-base` variant).

## 3. Python `3.10.12` + `numpy 2.2.6` Wheel Pinning Constraint
- **Observation:** The container runs Python `3.10.12` paired with `numpy 2.2.6`. Newer `onnxruntime>=1.24` wheels dropped Python `3.10` support, while unpinned or older installations risk incompatible ABI/version drift against NumPy `2.x`.
- **Impact:** Flight builds must explicitly pin `onnxruntime==1.19.2` and assert at Docker build time that `numpy` remains `>= 2.0` (so `rasterio` / `cv2` / base packages stay compatible) and that Python code avoids Python `3.11+` stdlib/syntax features when developed on newer host `.venv` interpreters (e.g., `3.14.4`).
- **Proposal:** Document the exact supported Python, NumPy, and `onnxruntime` versions in OrbitLab's developer reference, and align base image Python versions or provide pinned constraints files inside `/opt/ilc_player/` or official app templates.

## 4. `linux/arm64` Image vs. `x86_64` Developer Hosts
- **Observation:** `tm2space/aicube-base:latest` is built for `linux/arm64` (matching Jetson Orin NX target flight hardware), whereas standard developer laptops are commonly `x86_64`.
- **Impact:** Building and running the container locally on `x86_64` machines relies on Docker Desktop QEMU emulation, which is slower than native execution and can surprise developers unfamiliar with cross-architecture container runs.
- **Proposal:** Call out `linux/arm64` + QEMU emulation expectations explicitly in OrbitLab onboarding docs, along with sample `docker build` / `docker run` commands and minimum free-disk requirements for unpacking the `32.1 GB` image.
