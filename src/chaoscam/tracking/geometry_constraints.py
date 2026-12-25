"""Planar double-pendulum arm length geometry validation and outlier flagging."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from chaoscam.contracts import MarkerDetection, MarkerID


@dataclass
class GeometryCheckResult:
    """Result of arm-length consistency checks for a single frame."""

    arm1_px: float | None = None
    arm2_px: float | None = None
    arm1_error_px: float | None = None
    arm2_error_px: float | None = None
    arm1_rel_error: float | None = None
    arm2_rel_error: float | None = None
    arm1_valid: bool = True
    arm2_valid: bool = True
    outlier_markers: list[MarkerID] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.arm1_valid and self.arm2_valid and not self.outlier_markers


def _distance_px(a: MarkerDetection, b: MarkerDetection) -> float:
    return math.hypot(b.x_px - a.x_px, b.y_px - a.y_px)


def check_arm_lengths(
    markers: Mapping[MarkerID, MarkerDetection],
    *,
    expected_L1_px: float | None = None,
    expected_L2_px: float | None = None,
    tolerance_frac: float = 0.20,
    min_arm_px: float = 5.0,
) -> GeometryCheckResult:
    """Validate observed P0-P1 and P1-P2 arm lengths against expected pixel lengths.

    Flags outlier markers without mutating or replacing their positions.
    """
    p0 = markers.get(MarkerID.P0)
    p1 = markers.get(MarkerID.P1)
    p2 = markers.get(MarkerID.P2)

    p0_ok = p0 is not None and p0.is_valid()
    p1_ok = p1 is not None and p1.is_valid()
    p2_ok = p2 is not None and p2.is_valid()

    result = GeometryCheckResult()
    if p0_ok and p1_ok:
        assert p0 is not None and p1 is not None
        arm1 = _distance_px(p0, p1)
        result.arm1_px = arm1
        if arm1 < min_arm_px:
            result.arm1_valid = False
            result.warnings.append(
                f"Arm 1 length ({arm1:.1f} px) is below minimum threshold ({min_arm_px:.1f} px)."
            )
        elif expected_L1_px is not None and expected_L1_px > 0.0:
            err = arm1 - float(expected_L1_px)
            rel = abs(err) / float(expected_L1_px)
            result.arm1_error_px = err
            result.arm1_rel_error = rel
            if rel > tolerance_frac:
                result.arm1_valid = False
                result.warnings.append(
                    f"Arm 1 deviation: measured {arm1:.1f} px vs expected {expected_L1_px:.1f} px "
                    f"({rel * 100.0:.1f}% > {tolerance_frac * 100.0:.1f}%)."
                )

    if p1_ok and p2_ok:
        assert p1 is not None and p2 is not None
        arm2 = _distance_px(p1, p2)
        result.arm2_px = arm2
        if arm2 < min_arm_px:
            result.arm2_valid = False
            result.warnings.append(
                f"Arm 2 length ({arm2:.1f} px) is below minimum threshold ({min_arm_px:.1f} px)."
            )
        elif expected_L2_px is not None and expected_L2_px > 0.0:
            err = arm2 - float(expected_L2_px)
            rel = abs(err) / float(expected_L2_px)
            result.arm2_error_px = err
            result.arm2_rel_error = rel
            if rel > tolerance_frac:
                result.arm2_valid = False
                result.warnings.append(
                    f"Arm 2 deviation: measured {arm2:.1f} px vs expected {expected_L2_px:.1f} px "
                    f"({rel * 100.0:.1f}% > {tolerance_frac * 100.0:.1f}%)."
                )

    # Attribute likely outlier marker(s).
    if not result.arm1_valid and not result.arm2_valid:
        result.outlier_markers.append(MarkerID.P1)
    elif not result.arm1_valid and result.arm2_valid:
        # If arm 2 is valid (or absent), flag the lower-confidence endpoint of arm 1.
        if p0_ok and p1_ok and p2_ok:
            result.outlier_markers.append(MarkerID.P0)
        elif p0_ok and p1_ok:
            assert p0 is not None and p1 is not None
            result.outlier_markers.append(MarkerID.P0 if p0.confidence < p1.confidence else MarkerID.P1)
    elif result.arm1_valid and not result.arm2_valid:
        result.outlier_markers.append(MarkerID.P2)

    return result


class GeometryValidator:
    """Stateful arm-length validator supporting fixed or calibrated expectations."""

    def __init__(
        self,
        expected_L1_px: float | None = None,
        expected_L2_px: float | None = None,
        *,
        tolerance_frac: float = 0.20,
        min_arm_px: float = 5.0,
    ) -> None:
        self.expected_L1_px = float(expected_L1_px) if expected_L1_px is not None else None
        self.expected_L2_px = float(expected_L2_px) if expected_L2_px is not None else None
        self.tolerance_frac = float(tolerance_frac)
        self.min_arm_px = float(min_arm_px)
        self._l1_samples: list[float] = []
        self._l2_samples: list[float] = []

    def check(self, markers: Mapping[MarkerID, MarkerDetection]) -> GeometryCheckResult:
        """Check arm-length constraints on ``markers``."""
        return check_arm_lengths(
            markers,
            expected_L1_px=self.expected_L1_px,
            expected_L2_px=self.expected_L2_px,
            tolerance_frac=self.tolerance_frac,
            min_arm_px=self.min_arm_px,
        )

    def observe_calibration_sample(self, markers: Mapping[MarkerID, MarkerDetection]) -> None:
        """Accumulate valid arm-length samples for optional expectation updates."""
        p0 = markers.get(MarkerID.P0)
        p1 = markers.get(MarkerID.P1)
        p2 = markers.get(MarkerID.P2)
        if p0 is not None and p0.is_valid() and p1 is not None and p1.is_valid():
            d1 = _distance_px(p0, p1)
            if d1 >= self.min_arm_px:
                self._l1_samples.append(d1)
        if p1 is not None and p1.is_valid() and p2 is not None and p2.is_valid():
            d2 = _distance_px(p1, p2)
            if d2 >= self.min_arm_px:
                self._l2_samples.append(d2)

    def reset(self) -> None:
        self._l1_samples.clear()
        self._l2_samples.clear()
