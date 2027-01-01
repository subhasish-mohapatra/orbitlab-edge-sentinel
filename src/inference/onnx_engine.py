"""Layer 3 pickle-free ONNX Runtime tiled segmentation inference engine."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import stat
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from src.schemas import FramePacket, InferenceResult, PipelineConfig, require_instance

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 65536
_MAX_UPLINK_MODEL_BYTES = 15 * 1024 * 1024


def _open_regular_readonly(file_path: Path) -> tuple[int, int]:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(file_path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Model path is not a regular file: {file_path}")
        return fd, int(st.st_size)
    except Exception:
        os.close(fd)
        raise


def compute_file_sha256(path: Path | str) -> str:
    """Compute lowercase hex SHA-256 of a regular file via single-open descriptor."""
    fd, _ = _open_regular_readonly(Path(path))
    digest = hashlib.sha256()
    try:
        while chunk := os.read(fd, _CHUNK_BYTES):
            digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest()


def _read_verified_model_bytes(raw_path: str | Path) -> tuple[Path, bytes, str]:
    model_path = Path(raw_path)
    if model_path.suffix.lower() != ".onnx":
        raise ValueError(f"Only pickle-free .onnx models are allowed, got '{model_path.name}'")
    fd, size_bytes = _open_regular_readonly(model_path)
    chunks: list[bytes] = []
    digest = hashlib.sha256()
    try:
        if size_bytes > _MAX_UPLINK_MODEL_BYTES:
            logger.warning(
                "ONNX model '%s' (%.2f MB) exceeds 15 MB orbital uplink budget",
                model_path.name,
                size_bytes / (1024 * 1024),
            )
        while chunk := os.read(fd, _CHUNK_BYTES):
            chunks.append(chunk)
            digest.update(chunk)
    finally:
        os.close(fd)
    return model_path, b"".join(chunks), digest.hexdigest()


def _create_ort_session(model_bytes: bytes, config: PipelineConfig) -> Any:
    options = ort.SessionOptions()
    options.enable_mem_pattern = True
    options.enable_cpu_mem_arena = True

    if config.inference.use_gpu:
        if "CUDAExecutionProvider" in ort.get_available_providers():
            gpu_limit = config.runtime.max_memory_mb * 1024 * 1024
            providers: list[Any] = [
                ("CUDAExecutionProvider", {"gpu_mem_limit": gpu_limit}),
                "CPUExecutionProvider",
            ]
            try:
                return ort.InferenceSession(model_bytes, sess_options=options, providers=providers)
            except Exception as exc:
                logger.warning("CUDA session init failed (%s); falling back to CPUExecutionProvider", exc)
        else:
            logger.info("CUDAExecutionProvider unavailable; using CPUExecutionProvider")

    return ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])


def _extract_prob_tile(outputs: Any, tile_size: int) -> np.ndarray:
    if not isinstance(outputs, (list, tuple)) or not outputs:
        raise ValueError("ONNX session.run returned empty outputs")
    arr = np.asarray(outputs[0], dtype=np.float32)

    if arr.ndim == 4:
        batch, channels, height, width = arr.shape
        if batch != 1 or channels < 1 or (height, width) != (tile_size, tile_size):
            raise ValueError(f"Unexpected 4D ONNX output shape {arr.shape} for tile_size={tile_size}")
        return arr[0, 0 if channels == 1 else 1]
    if arr.ndim == 3:
        if arr.shape != (1, tile_size, tile_size):
            raise ValueError(f"Unexpected 3D ONNX output shape {arr.shape} for tile_size={tile_size}")
        return arr[0]
    raise ValueError(f"Unexpected ONNX output shape {arr.shape} for tile_size={tile_size}")


class OnnxFloodEngine:
    """Tiled batch-1 ONNX segmentation runner with strict RAM limits."""

    def __init__(self, config: PipelineConfig, session: Any | None = None) -> None:
        self._config = require_instance(config, PipelineConfig, "config")
        self._model_path, model_bytes, self._model_sha256 = _read_verified_model_bytes(
            config.inference.model_path
        )
        self._integrity_error: str | None = None
        expected = config.inference.expected_sha256.strip().lower()
        if expected and self._model_sha256 != expected:
            self._integrity_error = "model_checksum_mismatch"
            self._session = None
            self._execution_provider = "unloaded_corrupt_weights"
            self._input_name = "input"
            self._output_names = None
            logger.error(
                "Pre-load ONNX integrity mismatch for '%s': actual=%s != expected=%s",
                self._model_path,
                self._model_sha256,
                expected,
            )
            return

        self._session = session if session is not None else _create_ort_session(model_bytes, config)

        providers = (
            self._session.get_providers()
            if hasattr(self._session, "get_providers")
            else ["CPUExecutionProvider"]
        )
        if not providers:
            raise ValueError("ONNX session reported no execution providers")
        self._execution_provider = str(providers[0])

        inputs = self._session.get_inputs() if hasattr(self._session, "get_inputs") else []
        outputs = self._session.get_outputs() if hasattr(self._session, "get_outputs") else []
        self._input_name = str(inputs[0].name) if inputs else "input"
        self._output_names = [str(outputs[0].name)] if outputs else None

    @property
    def model_path(self) -> Path:
        """Configured path to the validated .onnx model."""
        return self._model_path

    @property
    def integrity_error(self) -> str | None:
        """Non-None if pre-load expected_sha256 gate blocked session initialization."""
        return self._integrity_error

    @property
    def model_sha256(self) -> str:
        """Lowercase hex SHA-256 digest computed when loading the .onnx model."""
        return self._model_sha256

    @property
    def execution_provider(self) -> str:
        """Primary active ONNX Runtime execution provider name."""
        return self._execution_provider

    def _infer_single_tile(self, tile_chw: np.ndarray, tile_size: int) -> np.ndarray:
        _, tile_h, tile_w = tile_chw.shape
        if tile_h < tile_size or tile_w < tile_size:
            tile_chw = np.pad(
                tile_chw, ((0, 0), (0, tile_size - tile_h), (0, tile_size - tile_w)), mode="edge"
            )
        batch_nchw = np.ascontiguousarray(tile_chw, dtype=np.float32)[None, :, :, :]
        outputs = self._session.run(self._output_names, {self._input_name: batch_nchw})
        return _extract_prob_tile(outputs, tile_size)

    def predict(self, frame: FramePacket) -> InferenceResult:
        """Stream non-overlapping tiles through ONNX Runtime and stitch probabilities."""
        if self._integrity_error is not None or self._session is None:
            raise RuntimeError(
                f"Refusing inference with unverified model: {self._integrity_error or 'no_session'}"
            )
        require_instance(frame, FramePacket, "frame")
        if not np.all(np.isfinite(frame.image_chw)):
            raise ValueError(f"Frame '{frame.frame_id}' contains NaN or Inf pixels")

        started = time.perf_counter()
        _, height, width = frame.image_chw.shape
        tile_size = self._config.runtime.tile_size
        prob_map_hw = np.empty((height, width), dtype=np.float32)

        for top in range(0, height, tile_size):
            bottom = min(top + tile_size, height)
            for left in range(0, width, tile_size):
                right = min(left + tile_size, width)
                prob_tile = self._infer_single_tile(frame.image_chw[:, top:bottom, left:right], tile_size)
                prob_map_hw[top:bottom, left:right] = prob_tile[: bottom - top, : right - left]

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        flood_fraction = float(np.mean(prob_map_hw >= self._config.inference.flood_prob_threshold))
        return InferenceResult(
            frame_id=frame.frame_id,
            prob_map_hw=prob_map_hw,
            flood_fraction=flood_fraction,
            latency_ms=latency_ms,
            execution_provider=self._execution_provider,
            model_sha256=self._model_sha256,
        )
