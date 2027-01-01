"""Layer 4 Watchdog verifying model integrity, output sanity, and SEU redundancy."""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from pathlib import Path

import numpy as np

from src.inference.onnx_engine import compute_file_sha256
from src.schemas import (
    FramePacket,
    InferenceResult,
    PipelineConfig,
    WatchdogVerdict,
    require_instance,
)

logger = logging.getLogger(__name__)


def _check_weight_checksum(
    model_path: str | Path, inference: InferenceResult, expected_sha256: str
) -> tuple[bool, str | None]:
    resolved = Path(model_path)
    try:
        live_sha256 = compute_file_sha256(resolved)
    except (OSError, ValueError) as exc:
        logger.error("Watchdog could not read model '%s': %s", resolved, exc)
        return False, "model_file_unreadable"

    expected = expected_sha256.strip().lower()
    if live_sha256 != inference.model_sha256.strip().lower() or (
        expected and live_sha256 != expected
    ):
        logger.error(
            "Model checksum mismatch for frame '%s': live=%s, inference=%s, expected=%s",
            inference.frame_id,
            live_sha256,
            inference.model_sha256,
            expected or "<unset>",
        )
        return False, "model_checksum_mismatch"
    return True, None


def _check_output_sanity(frame: FramePacket, result: InferenceResult) -> tuple[bool, str | None]:
    prob = result.prob_map_hw
    if prob.shape != frame.image_chw.shape[1:]:
        return False, "output_shape_mismatch"
    if (
        not np.all(np.isfinite(prob))
        or float(np.min(prob)) < 0.0
        or float(np.max(prob)) > 1.0
        or not math.isfinite(result.flood_fraction)
        or not (0.0 <= result.flood_fraction <= 1.0)
    ):
        return False, "output_non_finite_or_out_of_range"
    return True, None


def _verdict(
    frame_id: str,
    passed: bool,
    checksum_ok: bool,
    sanity_ok: bool,
    *,
    double_check_ran: bool = False,
    max_diff: float | None = None,
    failure_reason: str | None = None,
) -> WatchdogVerdict:
    return WatchdogVerdict(
        frame_id, passed, checksum_ok, sanity_ok, double_check_ran, max_diff, failure_reason
    )


class IntegrityWatchdog:
    """Validates weight integrity, output bounds, and high-alert temporal redundancy."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = require_instance(config, PipelineConfig, "config")

    def _run_double_check(
        self,
        frame: FramePacket,
        inference: InferenceResult,
        rerun_fn: Callable[[FramePacket], InferenceResult],
    ) -> WatchdogVerdict:
        try:
            second = rerun_fn(frame)
        except Exception as exc:
            logger.error("Double-check inference raised for '%s': %s", frame.frame_id, exc)
            return _verdict(
                frame.frame_id, False, True, False,
                double_check_ran=True, failure_reason="double_check_execution_error",
            )
        require_instance(second, InferenceResult, "rerun_fn result")
        if second.frame_id != frame.frame_id:
            raise ValueError(
                f"Double-check frame_id mismatch: {second.frame_id!r} != {frame.frame_id!r}"
            )
        second_ok, second_err = _check_output_sanity(frame, second)
        if not second_ok:
            logger.error("Double-check output invalid for '%s': %s", frame.frame_id, second_err)
            return _verdict(
                frame.frame_id, False, True, False,
                double_check_ran=True, failure_reason="double_check_output_invalid",
            )

        max_diff = float(np.max(np.abs(inference.prob_map_hw - second.prob_map_hw)))
        limit = self._config.watchdog.max_double_check_diff
        if max_diff > limit:
            logger.error(
                "Double-check divergence for '%s': max_diff=%.6f > %.6f",
                frame.frame_id, max_diff, limit,
            )
            return _verdict(
                frame.frame_id, False, True, True,
                double_check_ran=True, max_diff=max_diff,
                failure_reason="double_check_divergence_exceeded",
            )
        return _verdict(
            frame.frame_id, True, True, True, double_check_ran=True, max_diff=max_diff
        )

    def verify(
        self,
        frame: FramePacket,
        inference: InferenceResult,
        model_path: str | Path,
        rerun_fn: Callable[[FramePacket], InferenceResult] | None = None,
    ) -> WatchdogVerdict:
        """Execute checksum verification, output sanity checks, and alert double-check."""
        require_instance(frame, FramePacket, "frame")
        require_instance(inference, InferenceResult, "inference")
        if frame.frame_id != inference.frame_id:
            raise ValueError(f"frame_id mismatch: {frame.frame_id!r} != {inference.frame_id!r}")

        checksum_ok, checksum_err = _check_weight_checksum(
            model_path, inference, self._config.inference.expected_sha256
        )
        if not checksum_ok:
            return _verdict(frame.frame_id, False, False, False, failure_reason=checksum_err)

        sanity_ok, sanity_err = _check_output_sanity(frame, inference)
        if not sanity_ok:
            logger.error("Output sanity failed for '%s': %s", frame.frame_id, sanity_err)
            return _verdict(frame.frame_id, False, True, False, failure_reason=sanity_err)

        is_alert = (
            self._config.watchdog.enable_double_check_on_alert
            and inference.flood_fraction >= self._config.inference.alert_area_fraction_threshold
        )
        if not is_alert:
            return _verdict(frame.frame_id, True, True, True)
        if rerun_fn is None or not callable(rerun_fn):
            raise ValueError(f"rerun_fn is required for double-check on '{frame.frame_id}'")
        return self._run_double_check(frame, inference, rerun_fn)
