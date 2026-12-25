"""Timestamp-aware angular velocity estimation on unwrapped angle sequences.

Provides three complementary estimators:
1. Causal backward finite differences (real-time safe, ``is_offline=False``).
2. Savitzky-Golay derivative filter (explicitly ``is_offline=True``; uses
   symmetric window over contiguous valid segments).
3. Weighted local polynomial regression (explicitly handles non-uniform ``dt``
   and dropped frames; supports both offline centered and causal modes).

Missing samples (``NaN`` or ``SampleStatus.MISSING``) are preserved explicitly
and never silently replaced with fabricated values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.signal import savgol_filter

from chaoscam.contracts.observation import SampleStatus

VelocityMethod = Literal["backward_diff", "savgol", "local_poly"]
KernelType = Literal["tricube", "gaussian", "uniform"]


@dataclass
class VelocityEstimate:
    """Estimated angular velocity series with explicit provenance metadata."""

    timestamps: np.ndarray  # (N,) float64
    velocity: np.ndarray  # (N,) float64 (rad/s), NaN where unavailable/missing
    status: list[SampleStatus]
    method: str
    is_offline: bool
    valid_mask: np.ndarray  # (N,) bool
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_inputs(
    timestamps: np.ndarray,
    angles: np.ndarray,
    status: Sequence[SampleStatus] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(timestamps, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    if t.ndim != 1 or a.ndim != 1:
        raise ValueError("timestamps and angles must be 1D arrays")
    if t.shape[0] != a.shape[0]:
        raise ValueError(
            f"timestamps and angles length mismatch: {t.shape[0]} vs {a.shape[0]}"
        )
    if t.size > 0 and not np.all(np.isfinite(t)):
        raise ValueError("timestamps must be finite")
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")

    valid = np.isfinite(a)
    if status is not None:
        if len(status) != t.shape[0]:
            raise ValueError(
                f"status length ({len(status)}) must match timestamps length ({t.shape[0]})"
            )
        for i, s in enumerate(status):
            if s == SampleStatus.MISSING:
                valid[i] = False
    return t, a, valid


def _build_output_status(
    valid_in: np.ndarray, valid_out: np.ndarray
) -> list[SampleStatus]:
    out: list[SampleStatus] = []
    for vin, vout in zip(valid_in, valid_out):
        if not vin or not vout:
            out.append(SampleStatus.MISSING)
        else:
            out.append(SampleStatus.ESTIMATED)
    return out


def estimate_velocity_backward_diff(
    timestamps: np.ndarray,
    angles: np.ndarray,
    *,
    order: int = 1,
    max_gap_s: float | None = None,
    status: Sequence[SampleStatus] | None = None,
) -> VelocityEstimate:
    """Estimate angular velocity via causal backward finite differences.

    Real-time safe (``is_offline=False``): sample ``i`` depends strictly on
    timestamps ``<= t[i]``. Non-uniform time steps (e.g., dropped frames) are
    handled exactly via true timestamp differences.

    Args:
        timestamps: Strictly increasing sample timestamps in seconds.
        angles: Unwrapped angles in radians (``NaN`` for missing samples).
        order: Difference order (``1`` for first-order, ``2`` for second-order
            non-uniform Lagrange backward difference).
        max_gap_s: Optional maximum allowed timestamp gap between consecutive
            valid samples used in the stencil. Exceeding gaps yield ``NaN``.
        status: Optional provenance statuses marking ``MISSING`` samples.
    """
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    if max_gap_s is not None and (not np.isfinite(max_gap_s) or max_gap_s <= 0.0):
        raise ValueError(f"max_gap_s must be positive and finite, got {max_gap_s}")

    t, a, valid = _validate_inputs(timestamps, angles, status)
    n = t.size
    vel = np.full(n, np.nan, dtype=np.float64)
    recent_valid: list[int] = []

    for i in range(n):
        if not valid[i]:
            continue
        if len(recent_valid) >= 1:
            j1 = recent_valid[-1]
            dt1 = t[i] - t[j1]
            if max_gap_s is not None and dt1 > max_gap_s:
                recent_valid = [i]
                continue
            if order == 2 and len(recent_valid) >= 2:
                j2 = recent_valid[-2]
                dt2 = t[i] - t[j2]
                gap_prev = t[j1] - t[j2]
                if max_gap_s is None or gap_prev <= max_gap_s:
                    # Exact derivative of quadratic Lagrange polynomial through
                    # (t[j2], a[j2]), (t[j1], a[j1]), (t[i], a[i]) evaluated at t[i]
                    d1 = t[i] - t[j1]
                    d2 = t[i] - t[j2]
                    d12 = t[j1] - t[j2]
                    vel[i] = (
                        a[j2] * d1 / (d2 * d12)
                        - a[j1] * d2 / (d1 * d12)
                        + a[i] * (d1 + d2) / (d1 * d2)
                    )
                else:
                    vel[i] = (a[i] - a[j1]) / dt1
            else:
                vel[i] = (a[i] - a[j1]) / dt1
        recent_valid.append(i)
        if len(recent_valid) > 2:
            recent_valid.pop(0)

    valid_out = np.isfinite(vel)
    return VelocityEstimate(
        timestamps=t.copy(),
        velocity=vel,
        status=_build_output_status(valid, valid_out),
        method=f"backward_diff_order{order}",
        is_offline=False,
        valid_mask=valid_out,
        metadata={
            "order": order,
            "max_gap_s": max_gap_s,
            "causal": True,
        },
    )


def estimate_velocity_savgol(
    timestamps: np.ndarray,
    angles: np.ndarray,
    *,
    window_length: int = 7,
    polyorder: int = 2,
    max_dt_cv: float = 0.05,
    status: Sequence[SampleStatus] | None = None,
) -> VelocityEstimate:
    """Estimate angular velocity with an offline Savitzky-Golay derivative filter.

    Explicitly labeled ``is_offline=True`` because the symmetric smoothing window
    uses future samples. Missing samples split the signal into contiguous valid
    segments; segments shorter than ``window_length`` remain ``NaN``.

    Note: Savitzky-Golay assumes approximately uniform sampling within each
    segment. For severely non-uniform timestamps or dropped frames, prefer
    :func:`estimate_velocity_local_poly`.
    """
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}")
    if polyorder < 1 or polyorder >= window_length:
        raise ValueError(
            f"polyorder must satisfy 1 <= polyorder < window_length ({window_length}), "
            f"got {polyorder}"
        )

    t, a, valid = _validate_inputs(timestamps, angles, status)
    n = t.size
    vel = np.full(n, np.nan, dtype=np.float64)
    warnings: list[str] = []
    non_uniform_segments = 0

    # Find contiguous valid runs
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        start = i
        while i < n and valid[i]:
            i += 1
        end = i
        seg_len = end - start
        if seg_len < window_length:
            continue
        t_seg = t[start:end]
        a_seg = a[start:end]
        dts = np.diff(t_seg)
        median_dt = float(np.median(dts))
        mean_dt = float(np.mean(dts))
        cv = float(np.std(dts) / mean_dt) if mean_dt > 0.0 else float("inf")
        if cv > max_dt_cv:
            non_uniform_segments += 1
        vel[start:end] = savgol_filter(
            a_seg,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=median_dt,
            mode="interp",
        )

    if non_uniform_segments > 0:
        warnings.append(
            f"{non_uniform_segments} segment(s) had non-uniform dt (CV > {max_dt_cv}); "
            "median dt was used. Consider local_poly for dropped-frame robustness."
        )

    valid_out = np.isfinite(vel)
    return VelocityEstimate(
        timestamps=t.copy(),
        velocity=vel,
        status=_build_output_status(valid, valid_out),
        method="savgol",
        is_offline=True,
        valid_mask=valid_out,
        metadata={
            "window_length": window_length,
            "polyorder": polyorder,
            "causal": False,
            "non_uniform_dt": non_uniform_segments > 0,
            "non_uniform_segments": non_uniform_segments,
            "warnings": warnings,
        },
    )


def _compute_kernel_weights(
    u: np.ndarray, bandwidth: float, kernel: KernelType
) -> np.ndarray:
    scaled = np.abs(u) / bandwidth
    if kernel == "tricube":
        inside = np.clip(1.0 - scaled**3, 0.0, 1.0)
        return inside**3
    if kernel == "gaussian":
        sigma = 0.5 * bandwidth
        return np.exp(-0.5 * (u / sigma) ** 2)
    if kernel == "uniform":
        return np.where(scaled <= 1.0, 1.0, 0.0)
    raise ValueError(f"Unsupported kernel: {kernel!r}")


def estimate_velocity_local_poly(
    timestamps: np.ndarray,
    angles: np.ndarray,
    *,
    window_s: float = 0.12,
    polyorder: int = 2,
    kernel: KernelType = "tricube",
    causal: bool = False,
    min_points: int | None = None,
    status: Sequence[SampleStatus] | None = None,
) -> VelocityEstimate:
    """Estimate angular velocity via weighted local polynomial regression.

    Naturally handles non-uniform timestamps, jitter, and dropped frames without
    interpolating or fabricating missing samples.

    Args:
        timestamps: Strictly increasing sample timestamps in seconds.
        angles: Unwrapped angles in radians (``NaN`` for missing samples).
        window_s: Half-window radius in seconds (or lookback window when
            ``causal=True``).
        polyorder: Local polynomial degree (1, 2, or 3).
        kernel: Weighting kernel (``"tricube"``, ``"gaussian"``, or ``"uniform"``).
        causal: If ``True``, use only samples with ``t[j] <= t[i]`` (real-time safe,
            ``is_offline=False``). If ``False``, use symmetric window (``is_offline=True``).
        min_points: Minimum number of valid samples with non-zero weight required
            per fit (defaults to ``polyorder + 1``).
        status: Optional provenance statuses marking ``MISSING`` samples.
    """
    if not np.isfinite(window_s) or window_s <= 0.0:
        raise ValueError(f"window_s must be finite and positive, got {window_s}")
    if polyorder < 1 or polyorder > 4:
        raise ValueError(f"polyorder must be between 1 and 4, got {polyorder}")
    req_points = polyorder + 1 if min_points is None else int(min_points)
    if req_points < polyorder + 1:
        raise ValueError(
            f"min_points ({req_points}) must be >= polyorder + 1 ({polyorder + 1})"
        )

    t, a, valid = _validate_inputs(timestamps, angles, status)
    n = t.size
    vel = np.full(n, np.nan, dtype=np.float64)
    valid_indices = np.flatnonzero(valid)
    t_valid = t[valid_indices]
    a_valid = a[valid_indices]
    deg = polyorder

    for i in range(n):
        if not valid[i]:
            continue
        ti = t[i]
        if causal:
            in_win = (t_valid >= ti - window_s) & (t_valid <= ti)
        else:
            in_win = (t_valid >= ti - window_s) & (t_valid <= ti + window_s)

        tw = t_valid[in_win]
        aw = a_valid[in_win]
        if tw.size < req_points:
            continue

        u = tw - ti
        # Slightly inflate bandwidth so boundary points still carry positive weight
        bw = window_s * 1.0001
        w = _compute_kernel_weights(u, bw, kernel)
        nonzero = w > 1e-12
        if int(np.sum(nonzero)) < req_points:
            continue

        u = u[nonzero]
        aw = aw[nonzero]
        w = w[nonzero]

        scale = float(np.max(np.abs(u)))
        if scale <= 0.0 or not np.isfinite(scale):
            continue
        s = u / scale

        # Weighted Vandermonde matrix: [1, s, s^2, ..., s^deg]
        vander = np.vander(s, N=deg + 1, increasing=True)
        sqrt_w = np.sqrt(w)
        lhs = vander * sqrt_w[:, np.newaxis]
        rhs = aw * sqrt_w

        # Require full rank / adequate conditioning for reliable derivative
        if np.linalg.matrix_rank(lhs) < deg + 1:
            continue
        try:
            coeffs, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        except np.linalg.LinAlgError:
            continue
        dtheta_dt = coeffs[1] / scale
        if np.isfinite(dtheta_dt):
            vel[i] = float(dtheta_dt)

    valid_out = np.isfinite(vel)
    return VelocityEstimate(
        timestamps=t.copy(),
        velocity=vel,
        status=_build_output_status(valid, valid_out),
        method="local_poly_causal" if causal else "local_poly",
        is_offline=not causal,
        valid_mask=valid_out,
        metadata={
            "window_s": window_s,
            "polyorder": polyorder,
            "kernel": kernel,
            "causal": causal,
            "min_points": req_points,
        },
    )


def estimate_angular_velocities(
    timestamps: np.ndarray,
    theta1: np.ndarray,
    theta2: np.ndarray,
    *,
    method: VelocityMethod = "backward_diff",
    status1: Sequence[SampleStatus] | None = None,
    status2: Sequence[SampleStatus] | None = None,
    **kwargs: Any,
) -> tuple[VelocityEstimate, VelocityEstimate]:
    """Convenience wrapper estimating ``(omega1, omega2)`` using a chosen method."""
    if method == "backward_diff":
        fn = estimate_velocity_backward_diff
    elif method == "savgol":
        fn = estimate_velocity_savgol
    elif method == "local_poly":
        fn = estimate_velocity_local_poly
    else:
        raise ValueError(f"Unsupported velocity estimation method: {method!r}")

    est1 = fn(timestamps, theta1, status=status1, **kwargs)
    est2 = fn(timestamps, theta2, status=status2, **kwargs)
    return est1, est2
