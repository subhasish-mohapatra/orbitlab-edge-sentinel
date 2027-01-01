"""5-layer orchestration pipeline connecting adapters, gatekeeper, ONNX, watchdog, and output."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import resource
import time
from typing import Any

from src.adapters.local_loader import LocalFrameAdapter
from src.adapters.orbitlab_loader import OrbitLabFrameAdapter
from src.gatekeeper.quality_filter import FrameGatekeeper
from src.inference.onnx_engine import OnnxFloodEngine
from src.output.checkpointer import AtomicCheckpointer
from src.output.insight_packer import InsightPacker
from src.schemas import (
    CheckpointEntry,
    FramePacket,
    InferenceResult,
    PipelineConfig,
    WatchdogVerdict,
    require_instance,
)
from src.watchdog.integrity_guard import IntegrityWatchdog

logger = logging.getLogger(__name__)


@dataclass
class _RunCounters:
    frames_seen: int = 0
    frames_skipped_checkpoint: int = 0
    frames_rejected_gatekeeper: int = 0
    frames_inferred: int = 0
    frames_watchdog_failed: int = 0
    frames_errored: int = 0
    alerts_emitted: int = 0
    budget_exhausted: bool = False
    aborted_weight_corruption: bool = False
    total_raw_bytes: int = 0
    total_output_bytes: int = 0
    total_inference_ms: float = 0.0


def _resolve_output_dir(config: PipelineConfig, adapter: Any) -> Path:
    if config.runtime.mode == "orbitlab":
        candidates = (
            os.environ.get("ILC_OUTPUT_DIR"),
            getattr(adapter, "output_dir", None),
            getattr(getattr(adapter, "_loader", None), "output_dir", None),
        )
        for candidate in candidates:
            if isinstance(candidate, Path):
                return candidate
            if isinstance(candidate, str) and candidate.strip():
                return Path(candidate.strip())
    return Path(config.input.output_dir)


class EdgeSentinelPipeline:
    """Coordinates streaming frame execution across Layers 1 through 5."""

    def __init__(
        self,
        config: PipelineConfig,
        adapter: Any | None = None,
        gatekeeper: Any | None = None,
        engine: Any | None = None,
        watchdog: Any | None = None,
        checkpointer: Any | None = None,
        packer: Any | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        require_instance(config, PipelineConfig, "config")
        if not callable(clock_fn):
            raise ValueError("clock_fn must be callable")

        self._config = config
        self._clock_fn = clock_fn
        if adapter is None:
            adapter = (
                OrbitLabFrameAdapter(config)
                if config.runtime.mode == "orbitlab"
                else LocalFrameAdapter(config)
            )
        self._adapter = adapter
        self._output_dir = _resolve_output_dir(config, adapter)
        self._gatekeeper = gatekeeper if gatekeeper is not None else FrameGatekeeper(config)
        self._engine = engine if engine is not None else OnnxFloodEngine(config)
        self._watchdog = watchdog if watchdog is not None else IntegrityWatchdog(config)
        self._checkpointer = (
            checkpointer if checkpointer is not None else AtomicCheckpointer(self._output_dir)
        )
        self._packer = (
            packer if packer is not None else InsightPacker(config, output_dir=self._output_dir)
        )

    @property
    def output_dir(self) -> Path:
        """Resolved output root directory for alerts, checkpoints, and telemetry."""
        return self._output_dir

    def _record_checkpoint(
        self,
        frame_id: str,
        status: str,
        output_bytes: int,
        latency_ms: float,
        model_sha256: str,
        completed_ids: set[str],
    ) -> None:
        entry = CheckpointEntry(
            frame_id=frame_id,
            status=status,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            output_bytes=output_bytes,
            latency_ms=latency_ms,
            model_sha256=model_sha256,
        )
        self._checkpointer.append(entry)
        if status != "weight_corruption_abort":
            completed_ids.add(frame_id)

    def _emit_and_checkpoint(
        self,
        frame: FramePacket,
        inference: InferenceResult,
        verdict: WatchdogVerdict,
        counters: _RunCounters,
        completed_ids: set[str],
    ) -> None:
        alert_bytes = 0
        status = "clean"
        if inference.flood_fraction >= self._config.inference.alert_area_fraction_threshold:
            _, alert_bytes = self._packer.write_flood_alert(frame, inference, verdict)
            counters.alerts_emitted += 1
            counters.total_output_bytes += alert_bytes
            status = "alert"
        self._record_checkpoint(
            frame.frame_id, status, alert_bytes, inference.latency_ms, inference.model_sha256, completed_ids
        )

    def _process_frame_layers(
        self, frame: FramePacket, counters: _RunCounters, completed_ids: set[str]
    ) -> bool:
        gate = self._gatekeeper.evaluate(frame)
        if not gate.passed:
            counters.frames_rejected_gatekeeper += 1
            logger.info("Gatekeeper rejected '%s': %s", frame.frame_id, gate.reject_reason)
            self._record_checkpoint(frame.frame_id, "rejected_gatekeeper", 0, 0.0, "", completed_ids)
            return True

        inference = self._engine.predict(frame)
        counters.frames_inferred += 1
        counters.total_inference_ms += inference.latency_ms

        verdict = self._watchdog.verify(
            frame, inference, self._engine.model_path, rerun_fn=self._engine.predict
        )
        if not verdict.passed:
            counters.frames_watchdog_failed += 1
            logger.error("Watchdog rejected '%s': %s", frame.frame_id, verdict.failure_reason)
            status = "watchdog_failed" if verdict.weight_checksum_ok else "weight_corruption_abort"
            self._record_checkpoint(
                frame.frame_id,
                status,
                0,
                inference.latency_ms,
                inference.model_sha256,
                completed_ids,
            )
            if not verdict.weight_checksum_ok:
                counters.aborted_weight_corruption = True
                return False
            return True

        self._emit_and_checkpoint(frame, inference, verdict, counters, completed_ids)
        return True

    def _handle_frame(
        self, frame: FramePacket, counters: _RunCounters, completed_ids: set[str]
    ) -> bool:
        counters.total_raw_bytes += frame.raw_bytes
        try:
            return self._process_frame_layers(frame, counters, completed_ids)
        except OSError as exc:
            logger.error("Storage failure processing frame '%s': %s", frame.frame_id, exc)
            raise
        except Exception as exc:
            counters.frames_errored += 1
            logger.exception("Quarantining frame '%s' after transient fault: %s", frame.frame_id, exc)
            try:
                self._record_checkpoint(frame.frame_id, "frame_error", 0, 0.0, "", completed_ids)
            except OSError as storage_exc:
                logger.error(
                    "Storage failure recording error checkpoint for '%s': %s",
                    frame.frame_id,
                    storage_exc,
                )
                raise storage_exc from None
            return True

    def _build_summary(self, counters: _RunCounters, start_time: float) -> dict[str, Any]:
        return {
            **asdict(counters),
            "mode": self._config.runtime.mode,
            "total_inference_ms": float(counters.total_inference_ms),
            "wall_clock_elapsed_sec": max(0.0, float(self._clock_fn() - start_time)),
            "peak_ram_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0,
            "execution_provider": str(getattr(self._engine, "execution_provider", "unknown")),
        }

    def run(self) -> dict[str, Any]:
        """Stream all frames through Layers 1-5 with budget and crash recovery."""
        start_time = self._clock_fn()
        counters = _RunCounters()
        if getattr(self._engine, "integrity_error", None):
            logger.error(
                "Pre-load model integrity failure (%s); fail-stopping pass",
                self._engine.integrity_error,
            )
            counters.aborted_weight_corruption = True
            summary = self._build_summary(counters, start_time)
            self._packer.write_telemetry_summary(summary)
            return summary

        completed_ids = self._checkpointer.load_completed_frame_ids()
        budget_sec = self._config.runtime.wall_clock_budget_sec

        for frame in self._adapter.stream_frames():
            counters.frames_seen += 1
            if frame.frame_id in completed_ids:
                counters.frames_skipped_checkpoint += 1
                continue
            if (self._clock_fn() - start_time) >= budget_sec:
                logger.warning("Wall-clock budget %.2fs exceeded; stopping pass cleanly", budget_sec)
                counters.budget_exhausted = True
                break
            if not self._handle_frame(frame, counters, completed_ids):
                break

        summary = self._build_summary(counters, start_time)
        self._packer.write_telemetry_summary(summary)
        return summary
