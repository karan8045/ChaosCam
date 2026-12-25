"""Predictability Horizon estimator with empirical crossing and guarded theory.

Computes:
1. Empirical first-crossing time: earliest ``t - origin_time`` where error > tol.
2. Empirical sustained-crossing time: earliest ``t - origin_time`` where error
   remains continuously > tol for at least ``sustained_s`` seconds (or
   ``sustained_samples`` consecutive valid samples).
3. Unit conversion for tolerances (``m``, ``mm``, ``cm``, ``px``, ``rad``, ``deg``).
4. Conditional theoretical approximation:
       ``T_predict ≈ (1 / lambda) * ln(tol / err0)``
   strictly guarded so it is ONLY reported when ``lambda > 0``, ``err0 > 0``,
   and ``tol > err0``, and always labeled as a model-based approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

ToleranceUnit = Literal["m", "mm", "cm", "px", "rad", "deg"]


@dataclass(frozen=True)
class TheoreticalHorizonEstimate:
    """Result of the guarded theoretical Lyapunov predictability formula."""

    horizon_s: float | None
    lyapunov_exponent: float | None
    initial_error: float | None
    tolerance: float | None
    status: str  # "valid_approximation" or "invalid"
    is_model_based_approximation: bool
    label: str
    reason: str = ""


@dataclass(frozen=True)
class PredictabilityHorizonResult:
    """Complete empirical (and optional theoretical) predictability horizon report."""

    origin_time: float
    tolerance_input: float
    tolerance_unit: str
    tolerance_m_or_rad: float
    first_crossing_s: float | None
    sustained_crossing_s: float | None
    crossed: bool
    sustained_crossed: bool
    max_observed_lead_s: float
    missing_fraction: float
    sustained_s: float
    sustained_samples: int
    theoretical: TheoreticalHorizonEstimate | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def convert_tolerance(
    value: float,
    from_unit: ToleranceUnit,
    to_unit: ToleranceUnit,
    *,
    pixels_per_meter: float | None = None,
) -> float:
    """Convert tolerance between linear units (``m, mm, cm, px``) or angular (``rad, deg``)."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"Tolerance value must be finite and positive, got {value}")
    if from_unit == to_unit:
        return float(value)

    angular = {"rad", "deg"}
    linear = {"m", "mm", "cm", "px"}

    if from_unit in angular and to_unit in angular:
        if from_unit == "deg" and to_unit == "rad":
            return math.radians(value)
        return math.degrees(value)

    if from_unit in linear and to_unit in linear:
        # Convert to meters first
        if from_unit == "m":
            meters = float(value)
        elif from_unit == "mm":
            meters = float(value) * 1e-3
        elif from_unit == "cm":
            meters = float(value) * 1e-2
        elif from_unit == "px":
            if pixels_per_meter is None or not math.isfinite(pixels_per_meter) or pixels_per_meter <= 0.0:
                raise ValueError("Positive pixels_per_meter is required to convert 'px' tolerances")
            meters = float(value) / float(pixels_per_meter)
        else:
            raise ValueError(f"Unsupported unit: {from_unit!r}")

        if to_unit == "m":
            return meters
        if to_unit == "mm":
            return meters * 1e3
        if to_unit == "cm":
            return meters * 1e2
        if to_unit == "px":
            if pixels_per_meter is None or not math.isfinite(pixels_per_meter) or pixels_per_meter <= 0.0:
                raise ValueError("Positive pixels_per_meter is required to convert to 'px'")
            return meters * float(pixels_per_meter)

    raise ValueError(f"Cannot convert tolerance between incompatible units {from_unit!r} and {to_unit!r}")


def estimate_theoretical_horizon(
    lyapunov_exponent: float | None,
    initial_error: float | None,
    tolerance: float | None,
) -> TheoreticalHorizonEstimate:
    """Compute ``T_predict ≈ (1 / lambda) * ln(tol / err0)`` strictly when valid.

    Validity preconditions:
    - All inputs are finite real numbers.
    - ``lyapunov_exponent > 0``
    - ``initial_error > 0``
    - ``tolerance > initial_error``
    """
    label = "model-based approximation: T_predict ≈ (1 / lambda) * ln(tol / err0)"
    if (
        lyapunov_exponent is None
        or initial_error is None
        or tolerance is None
    ):
        return TheoreticalHorizonEstimate(
            horizon_s=None,
            lyapunov_exponent=lyapunov_exponent,
            initial_error=initial_error,
            tolerance=tolerance,
            status="invalid",
            is_model_based_approximation=True,
            label=label,
            reason="Missing required input (lyapunov_exponent, initial_error, or tolerance).",
        )

    lam = float(lyapunov_exponent)
    err0 = float(initial_error)
    tol = float(tolerance)

    if not (math.isfinite(lam) and math.isfinite(err0) and math.isfinite(tol)):
        return TheoreticalHorizonEstimate(
            horizon_s=None,
            lyapunov_exponent=lam,
            initial_error=err0,
            tolerance=tol,
            status="invalid",
            is_model_based_approximation=True,
            label=label,
            reason="Inputs must be finite.",
        )
    if lam <= 0.0:
        return TheoreticalHorizonEstimate(
            horizon_s=None,
            lyapunov_exponent=lam,
            initial_error=err0,
            tolerance=tol,
            status="invalid",
            is_model_based_approximation=True,
            label=label,
            reason=f"Requires positive Lyapunov exponent (got lambda={lam:.6g}).",
        )
    if err0 <= 0.0:
        return TheoreticalHorizonEstimate(
            horizon_s=None,
            lyapunov_exponent=lam,
            initial_error=err0,
            tolerance=tol,
            status="invalid",
            is_model_based_approximation=True,
            label=label,
            reason=f"Requires strictly positive initial error (got err0={err0:.6g}).",
        )
    if tol <= err0:
        return TheoreticalHorizonEstimate(
            horizon_s=None,
            lyapunov_exponent=lam,
            initial_error=err0,
            tolerance=tol,
            status="invalid",
            is_model_based_approximation=True,
            label=label,
            reason=f"Requires tolerance > initial error (got tol={tol:.6g}, err0={err0:.6g}).",
        )

    t_pred = (1.0 / lam) * math.log(tol / err0)
    return TheoreticalHorizonEstimate(
        horizon_s=float(t_pred),
        lyapunov_exponent=lam,
        initial_error=err0,
        tolerance=tol,
        status="valid_approximation",
        is_model_based_approximation=True,
        label=label,
        reason="",
    )


def estimate_predictability_horizon(
    timestamps: np.ndarray,
    error_series: np.ndarray,
    *,
    origin_time: float | None = None,
    tolerance: float = 0.05,
    unit: ToleranceUnit = "m",
    pixels_per_meter: float | None = None,
    sustained_s: float = 0.0,
    sustained_samples: int = 1,
    interpolate_crossing: bool = True,
    lyapunov_exponent: float | None = None,
    initial_error: float | None = None,
) -> PredictabilityHorizonResult:
    """Estimate empirical first-crossing and sustained-crossing predictability horizons.

    Missing (``NaN``) errors are skipped honestly rather than treated as zero.
    A sustained crossing breaks immediately if a valid sample drops back to or
    below tolerance, or if a missing sample interrupts continuity.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    err = np.asarray(error_series, dtype=np.float64)
    if t.ndim != 1 or err.ndim != 1 or t.size != err.size:
        raise ValueError("timestamps and error_series must be 1D arrays of equal length")
    if sustained_s < 0.0 or not math.isfinite(sustained_s):
        raise ValueError(f"sustained_s must be finite and non-negative, got {sustained_s}")
    if sustained_samples < 1:
        raise ValueError(f"sustained_samples must be >= 1, got {sustained_samples}")

    if unit in ("rad", "deg"):
        tol_base = convert_tolerance(tolerance, unit, "rad")
    else:
        tol_base = convert_tolerance(tolerance, unit, "m", pixels_per_meter=pixels_per_meter)

    t0 = float(t[0]) if (origin_time is None and t.size > 0) else float(origin_time or 0.0)
    lead = t - t0
    valid = np.isfinite(t) & np.isfinite(err) & (lead >= -1e-12)
    missing_fraction = 1.0 - float(np.mean(valid)) if t.size > 0 else 1.0
    max_lead = float(np.max(lead[valid])) if np.any(valid) else 0.0

    # First crossing
    first_cross: float | None = None
    prev_idx: int | None = None
    for i in range(t.size):
        if not valid[i]:
            prev_idx = None
            continue
        if err[i] > tol_base:
            if (
                interpolate_crossing
                and prev_idx is not None
                and err[prev_idx] <= tol_base
                and err[i] > err[prev_idx]
            ):
                frac = (tol_base - err[prev_idx]) / (err[i] - err[prev_idx])
                first_cross = float(lead[prev_idx] + frac * (lead[i] - lead[prev_idx]))
            else:
                first_cross = max(0.0, float(lead[i]))
            break
        prev_idx = i

    # Sustained crossing (continuous valid run strictly above tolerance)
    sustained_cross: float | None = None
    run_start_idx: int | None = None
    run_count = 0
    for i in range(t.size):
        if not valid[i] or err[i] <= tol_base:
            run_start_idx = None
            run_count = 0
            continue
        if run_start_idx is None:
            run_start_idx = i
            run_count = 1
        else:
            run_count += 1
        duration = float(lead[i] - lead[run_start_idx])
        if run_count >= sustained_samples and duration + 1e-12 >= sustained_s:
            sustained_cross = max(0.0, float(lead[run_start_idx]))
            break

    theoretical: TheoreticalHorizonEstimate | None = None
    if lyapunov_exponent is not None or initial_error is not None:
        theoretical = estimate_theoretical_horizon(
            lyapunov_exponent=lyapunov_exponent,
            initial_error=initial_error,
            tolerance=tol_base,
        )

    return PredictabilityHorizonResult(
        origin_time=t0,
        tolerance_input=float(tolerance),
        tolerance_unit=str(unit),
        tolerance_m_or_rad=float(tol_base),
        first_crossing_s=first_cross,
        sustained_crossing_s=sustained_cross,
        crossed=first_cross is not None,
        sustained_crossed=sustained_cross is not None,
        max_observed_lead_s=max_lead,
        missing_fraction=missing_fraction,
        sustained_s=float(sustained_s),
        sustained_samples=int(sustained_samples),
        theoretical=theoretical,
        metadata={
            "base_unit": "rad" if unit in ("rad", "deg") else "m",
            "censored": first_cross is None,
            "interpolate_crossing": bool(interpolate_crossing),
        },
    )
