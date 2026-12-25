"""Delay-coordinate embedding (Takens' theorem) and parameter selection helpers.

Provides:
- Autocorrelation function and first-zero / ``1/e`` delay selection.
- Average mutual information (AMI) and first-local-minimum delay selection.
- Delay-coordinate embedding construction.
- False Nearest Neighbors (FNN; Kennel, Brown, & Abarbanel, 1992) embedding
  dimension estimation using ``scipy.spatial.cKDTree``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class DelaySelectionResult:
    """Result of time-delay estimation via autocorrelation or AMI."""

    delay_samples: int
    criterion: str
    curve: np.ndarray
    lags: np.ndarray
    found_clear_minimum: bool
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DelayEmbeddingResult:
    """Takens delay-coordinate embedding of a scalar time series."""

    embedded: np.ndarray  # shape (M, dimension)
    dimension: int
    delay_samples: int
    timestamps: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FNNResult:
    """False Nearest Neighbors embedding-dimension diagnostic."""

    dimensions: np.ndarray
    fnn_fraction: np.ndarray
    recommended_dim: int | None
    converged: bool
    delay_samples: int
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_1d_series(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size < 4:
        raise ValueError(f"Time series must have at least 4 samples, got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Time series contains non-finite values (NaN or Inf).")
    return arr


def autocorrelation(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Compute normalized sample autocorrelation ``ACF(0..max_lag)`` via FFT."""
    arr = _validate_1d_series(x)
    n = arr.size
    if max_lag is None:
        max_lag = min(n // 2, 500)
    max_lag = int(max(1, min(max_lag, n - 1)))

    centered = arr - np.mean(arr)
    var = float(np.dot(centered, centered))
    if var <= 0.0:
        out = np.zeros(max_lag + 1, dtype=np.float64)
        out[0] = 1.0
        return out

    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(centered, n=n_fft)
    acf_full = np.fft.irfft(spec * np.conjugate(spec), n=n_fft)[: max_lag + 1]
    acf_full /= acf_full[0]
    return np.asarray(acf_full, dtype=np.float64)


def estimate_delay_autocorrelation(
    x: np.ndarray,
    max_lag: int | None = None,
    *,
    method: str = "first_zero_or_e",
) -> DelaySelectionResult:
    """Estimate embedding delay ``tau`` (samples) from the autocorrelation function.

    Args:
        x: 1D scalar time series.
        max_lag: Maximum lag in samples to evaluate.
        method: ``"first_zero"``, ``"one_over_e"``, or ``"first_zero_or_e"``
            (prefers first crossing below ``1/e`` or zero as requested).
    """
    acf = autocorrelation(x, max_lag=max_lag)
    lags = np.arange(acf.size, dtype=np.int64)
    threshold = 1.0 / np.e

    if method not in ("first_zero", "one_over_e", "first_zero_or_e"):
        raise ValueError(f"Unknown autocorrelation delay method: {method!r}")

    zero_idx = np.flatnonzero(acf[1:] <= 0.0)
    e_idx = np.flatnonzero(acf[1:] <= threshold)

    if method == "first_zero" and zero_idx.size > 0:
        lag = int(zero_idx[0] + 1)
        return DelaySelectionResult(lag, "first_zero", acf, lags, True, "First zero crossing of ACF.")

    if method == "one_over_e" and e_idx.size > 0:
        lag = int(e_idx[0] + 1)
        return DelaySelectionResult(lag, "one_over_e", acf, lags, True, "First crossing below 1/e.")

    if method == "first_zero_or_e":
        if e_idx.size > 0:
            lag = int(e_idx[0] + 1)
            return DelaySelectionResult(
                lag, "one_over_e", acf, lags, True, "First ACF crossing below 1/e."
            )
        if zero_idx.size > 0:
            lag = int(zero_idx[0] + 1)
            return DelaySelectionResult(
                lag, "first_zero", acf, lags, True, "First zero crossing of ACF."
            )

    # Fallback: first local minimum, or argmin
    if acf.size >= 3:
        local_mins = np.flatnonzero((acf[1:-1] <= acf[:-2]) & (acf[1:-1] < acf[2:])) + 1
        if local_mins.size > 0:
            lag = int(local_mins[0])
            return DelaySelectionResult(
                lag, "first_local_min_fallback", acf, lags, False, "No zero/1/e crossing; used first local min."
            )

    lag = max(1, int(np.argmin(acf[1:]) + 1))
    return DelaySelectionResult(
        lag, "global_min_fallback", acf, lags, False, "ACF did not decay below threshold within max_lag."
    )


def average_mutual_information(
    x: np.ndarray,
    max_lag: int | None = None,
    *,
    n_bins: int = 32,
) -> np.ndarray:
    """Compute histogram-based Average Mutual Information ``I(x(t); x(t+tau))`` in nats."""
    arr = _validate_1d_series(x)
    n = arr.size
    if max_lag is None:
        max_lag = min(n // 4, 150)
    max_lag = int(max(1, min(max_lag, n - 4)))
    if n_bins < 4:
        raise ValueError(f"n_bins must be >= 4, got {n_bins}")

    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return np.zeros(max_lag + 1, dtype=np.float64)

    # Quantile edges provide well-populated bins even for skewed attractors
    edges = np.linspace(lo, hi, n_bins + 1)
    # Map values cleanly into [0, n_bins - 1]
    bins = np.clip(np.digitize(arr, edges[1:-1], right=False), 0, n_bins - 1).astype(np.int64)

    ami = np.zeros(max_lag + 1, dtype=np.float64)
    for lag in range(max_lag + 1):
        b1 = bins[: n - lag]
        b2 = bins[lag:]
        m = float(b1.size)
        joint_idx = b1 * n_bins + b2
        joint = np.bincount(joint_idx, minlength=n_bins * n_bins).reshape(n_bins, n_bins)
        p_xy = joint / m
        p_x = p_xy.sum(axis=1, keepdims=True)
        p_y = p_xy.sum(axis=0, keepdims=True)
        denom = p_x * p_y
        mask = (p_xy > 0.0) & (denom > 0.0)
        ami[lag] = float(np.sum(p_xy[mask] * np.log(p_xy[mask] / denom[mask])))
    return ami


def estimate_delay_ami(
    x: np.ndarray,
    max_lag: int | None = None,
    *,
    n_bins: int = 32,
) -> DelaySelectionResult:
    """Estimate embedding delay ``tau`` as the first local minimum of AMI."""
    ami = average_mutual_information(x, max_lag=max_lag, n_bins=n_bins)
    lags = np.arange(ami.size, dtype=np.int64)

    if ami.size >= 3:
        local_mins = np.flatnonzero((ami[1:-1] <= ami[:-2]) & (ami[1:-1] < ami[2:])) + 1
        if local_mins.size > 0:
            lag = int(local_mins[0])
            return DelaySelectionResult(
                delay_samples=lag,
                criterion="ami_first_local_min",
                curve=ami,
                lags=lags,
                found_clear_minimum=True,
                notes=f"First local minimum of AMI at lag={lag} samples.",
                metadata={"n_bins": n_bins},
            )

    lag = max(1, int(np.argmin(ami[1:]) + 1)) if ami.size > 1 else 1
    return DelaySelectionResult(
        delay_samples=lag,
        criterion="ami_global_min_fallback",
        curve=ami,
        lags=lags,
        found_clear_minimum=False,
        notes="AMI had no interior local minimum within max_lag; fell back to global minimum.",
        metadata={"n_bins": n_bins},
    )


def delay_embed(
    x: np.ndarray,
    dimension: int,
    delay_samples: int,
    *,
    timestamps: np.ndarray | None = None,
) -> DelayEmbeddingResult:
    """Construct Takens delay-coordinate matrix ``[x(t), x(t+tau), ..., x(t+(m-1)tau)]``."""
    arr = _validate_1d_series(x)
    m = int(dimension)
    tau = int(delay_samples)
    if m < 1:
        raise ValueError(f"Embedding dimension must be >= 1, got {m}")
    if tau < 1:
        raise ValueError(f"Delay in samples must be >= 1, got {tau}")

    n_vectors = arr.size - (m - 1) * tau
    if n_vectors <= 0:
        raise ValueError(
            f"Series length {arr.size} is too short for dimension={m}, delay_samples={tau}."
        )

    embedded = np.empty((n_vectors, m), dtype=np.float64)
    for col in range(m):
        start = col * tau
        embedded[:, col] = arr[start : start + n_vectors]

    emb_t: np.ndarray | None = None
    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.float64).ravel()
        if ts.size != arr.size:
            raise ValueError(f"timestamps length ({ts.size}) does not match series ({arr.size}).")
        emb_t = ts[:n_vectors].copy()

    return DelayEmbeddingResult(
        embedded=embedded,
        dimension=m,
        delay_samples=tau,
        timestamps=emb_t,
    )


def false_nearest_neighbors(
    x: np.ndarray,
    delay_samples: int,
    *,
    max_dim: int = 8,
    r_tol: float = 15.0,
    a_tol: float = 2.0,
    theiler_window: int | None = None,
    fnn_threshold: float = 0.05,
    max_points: int = 2000,
    seed: int = 0,
) -> FNNResult:
    """Estimate minimal embedding dimension using Kennel–Brown–Abarbanel (1992) FNN."""
    arr = _validate_1d_series(x)
    tau = int(delay_samples)
    if tau < 1:
        raise ValueError(f"delay_samples must be >= 1, got {tau}")
    if max_dim < 2:
        raise ValueError(f"max_dim must be >= 2, got {max_dim}")

    attractor_std = float(np.std(arr))
    if attractor_std <= 0.0:
        dims = np.arange(1, max_dim + 1, dtype=np.int64)
        return FNNResult(
            dimensions=dims,
            fnn_fraction=np.full(dims.size, np.nan),
            recommended_dim=None,
            converged=False,
            delay_samples=tau,
            notes="Constant time series has zero variance; FNN is undefined.",
        )

    w = tau if theiler_window is None else max(0, int(theiler_window))
    rng = np.random.default_rng(seed)

    # Cap max_dim so we have enough points to form (d+1)-dimensional vectors
    usable_max_dim = max_dim
    while usable_max_dim >= 1 and (arr.size - usable_max_dim * tau) < 25:
        usable_max_dim -= 1
    if usable_max_dim < 1:
        return FNNResult(
            dimensions=np.array([], dtype=np.int64),
            fnn_fraction=np.array([], dtype=np.float64),
            recommended_dim=None,
            converged=False,
            delay_samples=tau,
            notes="Time series too short for FNN embedding analysis.",
        )

    dims = np.arange(1, usable_max_dim + 1, dtype=np.int64)
    fractions = np.full(dims.size, np.nan, dtype=np.float64)

    for idx, d in enumerate(dims):
        n_vec = arr.size - d * tau
        emb_d = np.empty((n_vec, d), dtype=np.float64)
        for col in range(d):
            start = col * tau
            emb_d[:, col] = arr[start : start + n_vec]
        next_coord = arr[d * tau : d * tau + n_vec]

        tree = cKDTree(emb_d)
        query_indices = (
            np.arange(n_vec, dtype=np.int64)
            if n_vec <= max_points
            else np.sort(rng.choice(n_vec, size=max_points, replace=False))
        )

        # Query enough neighbors to jump past Theiler window
        k_query = min(n_vec, max(16, 2 * w + 10))
        dists, nbrs = tree.query(emb_d[query_indices], k=k_query)
        if k_query == 1:
            dists = dists[:, np.newaxis]
            nbrs = nbrs[:, np.newaxis]

        false_count = 0
        valid_count = 0
        for row_i, qi in enumerate(query_indices):
            d_row = dists[row_i]
            n_row = nbrs[row_i]
            # Pick closest neighbor outside Theiler window with non-zero distance
            chosen = -1
            chosen_dist = 0.0
            for j in range(d_row.size):
                cand = int(n_row[j])
                if abs(cand - int(qi)) > w and d_row[j] > 1e-12 * attractor_std:
                    chosen = cand
                    chosen_dist = float(d_row[j])
                    break
            if chosen < 0:
                continue

            extra = abs(float(next_coord[qi] - next_coord[chosen]))
            r_d1 = float(np.hypot(chosen_dist, extra))
            crit1 = (extra / chosen_dist) > r_tol
            crit2 = (r_d1 / attractor_std) > a_tol
            if crit1 or crit2:
                false_count += 1
            valid_count += 1

        if valid_count > 0:
            fractions[idx] = false_count / valid_count

    rec_dim: int | None = None
    converged = False
    for d, frac in zip(dims, fractions):
        if np.isfinite(frac) and frac <= fnn_threshold:
            rec_dim = int(d)
            converged = True
            break

    notes = (
        f"FNN dropped below {fnn_threshold:.2%} at m={rec_dim}."
        if converged
        else f"FNN did not drop below {fnn_threshold:.2%} up to m={usable_max_dim}."
    )
    return FNNResult(
        dimensions=dims,
        fnn_fraction=fractions,
        recommended_dim=rec_dim,
        converged=converged,
        delay_samples=tau,
        notes=notes,
        metadata={
            "r_tol": r_tol,
            "a_tol": a_tol,
            "theiler_window": w,
            "fnn_threshold": fnn_threshold,
        },
    )
