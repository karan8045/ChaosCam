"""Per-frame and sequence tracking quality scoring and diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from chaoscam.contracts import FrameObservation, MarkerDetection, MarkerID, SampleStatus
from chaoscam.tracking.geometry_constraints import GeometryCheckResult

_EXPECTED_MARKERS = (MarkerID.P0, MarkerID.P1, MarkerID.P2)


@dataclass(frozen=True)
class FrameQualityReport:
    """Quality metrics for a single tracked frame."""

    quality_score: float  # [0, 1]
    measured_count: int
    estimated_count: int
    missing_count: int
    missing_ratio: float
    mean_confidence: float
    geometry_ok: bool
    blur_score: float | None = None


@dataclass(frozen=True)
class SequenceQualitySummary:
    """Aggregate quality diagnostics across a tracked sequence."""

    frame_count: int
    mean_quality: float
    min_quality: float
    missing_marker_ratio: float
    per_marker_missing_ratio: dict[str, float]
    measured_ratio: float
    estimated_ratio: float
    mean_confidence: float
    complete_frame_ratio: float


def evaluate_frame_quality(
    markers: Mapping[MarkerID, MarkerDetection],
    geometry_result: GeometryCheckResult | None = None,
    blur_score: float | None = None,
    *,
    blur_threshold: float = 80.0,
) -> FrameQualityReport:
    """Score a single frame in ``[0, 1]`` based on status, confidence, geometry, and blur."""
    measured = 0
    estimated = 0
    missing = 0
    conf_sum = 0.0
    weighted_sum = 0.0

    for mid in _EXPECTED_MARKERS:
        det = markers.get(mid)
        if det is None or det.status == SampleStatus.MISSING or not det.is_valid():
            missing += 1
            continue
        conf = max(0.0, min(1.0, float(det.confidence)))
        conf_sum += conf
        if det.status in (SampleStatus.MEASURED, SampleStatus.SYNTHETIC):
            measured += 1
            weighted_sum += conf
        else:
            # ESTIMATED / INTERPOLATED receive reduced provenance weight.
            estimated += 1
            weighted_sum += 0.65 * conf

    n_total = float(len(_EXPECTED_MARKERS))
    score = weighted_sum / n_total

    geometry_ok = True
    if geometry_result is not None and not geometry_result.is_valid:
        geometry_ok = False
        invalid_arms = int(not geometry_result.arm1_valid) + int(not geometry_result.arm2_valid)
        score *= max(0.3, 1.0 - 0.3 * invalid_arms)

    if blur_score is not None and blur_threshold > 0.0 and blur_score < blur_threshold:
        blur_factor = max(0.65, float(blur_score) / float(blur_threshold))
        score *= blur_factor

    valid_count = measured + estimated
    mean_conf = conf_sum / valid_count if valid_count > 0 else 0.0
    score = max(0.0, min(1.0, score))

    return FrameQualityReport(
        quality_score=score,
        measured_count=measured,
        estimated_count=estimated,
        missing_count=missing,
        missing_ratio=missing / n_total,
        mean_confidence=mean_conf,
        geometry_ok=geometry_ok,
        blur_score=blur_score,
    )


def summarize_sequence_quality(observations: Sequence[FrameObservation]) -> SequenceQualitySummary:
    """Summarize tracking quality, missing marker ratios, and confidence across frames."""
    n_frames = len(observations)
    if n_frames == 0:
        return SequenceQualitySummary(
            frame_count=0,
            mean_quality=0.0,
            min_quality=0.0,
            missing_marker_ratio=1.0,
            per_marker_missing_ratio={m.value: 1.0 for m in _EXPECTED_MARKERS},
            measured_ratio=0.0,
            estimated_ratio=0.0,
            mean_confidence=0.0,
            complete_frame_ratio=0.0,
        )

    qualities: list[float] = []
    missing_counts = {m: 0 for m in _EXPECTED_MARKERS}
    total_measured = 0
    total_estimated = 0
    total_missing = 0
    conf_sum = 0.0
    valid_samples = 0
    complete_frames = 0

    for obs in observations:
        qualities.append(float(obs.quality_score))
        if obs.has_all_markers:
            complete_frames += 1
        for mid in _EXPECTED_MARKERS:
            det = obs.get(mid)
            if det.status == SampleStatus.MISSING or not det.is_valid():
                missing_counts[mid] += 1
                total_missing += 1
            elif det.status in (SampleStatus.MEASURED, SampleStatus.SYNTHETIC):
                total_measured += 1
                valid_samples += 1
                conf_sum += float(det.confidence)
            else:
                total_estimated += 1
                valid_samples += 1
                conf_sum += float(det.confidence)

    total_slots = float(n_frames * len(_EXPECTED_MARKERS))
    return SequenceQualitySummary(
        frame_count=n_frames,
        mean_quality=sum(qualities) / n_frames,
        min_quality=min(qualities),
        missing_marker_ratio=total_missing / total_slots,
        per_marker_missing_ratio={m.value: missing_counts[m] / n_frames for m in _EXPECTED_MARKERS},
        measured_ratio=total_measured / total_slots,
        estimated_ratio=total_estimated / total_slots,
        mean_confidence=conf_sum / valid_samples if valid_samples > 0 else 0.0,
        complete_frame_ratio=complete_frames / n_frames,
    )
