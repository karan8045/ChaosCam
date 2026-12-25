"""Recurrence plots and Recurrence Quantification Analysis (RQA).

Computes the binary recurrence matrix ``R[i, j] = H(epsilon - ||x_i - x_j||)``
(with optional wrapped angular coordinates for pendulum state spaces) and
standard RQA metrics excluding the Line of Identity (Theiler band):
- Recurrence Rate (RR)
- Determinism (DET)
- Laminarity (LAM)
- Average and maximum diagonal line lengths (L, Lmax) and divergence (1/Lmax)
- Diagonal length Shannon entropy (ENTR)
- Trapping Time (TT, average vertical line length)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from chaoscam.contracts.physical_state import Trajectory, wrap_angle

MetricType = Literal["euclidean", "chebyshev", "manhattan"]


@dataclass
class RecurrenceResult:
    """Binary recurrence matrix and Recurrence Quantification Analysis metrics."""

    matrix: np.ndarray  # (N, N) uint8 (0 or 1)
    threshold: float
    recurrence_rate: float  # RR (excluding Theiler window)
    determinism: float  # DET
    laminarity: float  # LAM
    trapping_time: float  # TT
    avg_diagonal_length: float  # L
    max_diagonal_length: int  # Lmax
    divergence: float  # 1 / Lmax (0 if Lmax == 0)
    entropy_diagonal: float  # Shannon entropy of diagonal lengths >= l_min (nats)
    theiler_window: int
    l_min: int
    v_min: int
    metric: str
    diagonal_lengths: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    vertical_lengths: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    metadata: dict[str, Any] = field(default_factory=dict)


def _run_lengths_1d(line: np.ndarray) -> list[int]:
    """Return lengths of contiguous runs of truthy values in a 1D boolean/uint8 array."""
    if line.size == 0 or not np.any(line):
        return []
    padded = np.empty(line.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = line.astype(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return (ends - starts).tolist()


def pairwise_distances(
    points: np.ndarray,
    *,
    metric: MetricType = "euclidean",
    wrap_angle_indices: tuple[int, ...] = (),
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute pairwise distance matrix ``D[i, j]`` with optional angle wrapping."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, np.newaxis]
    if pts.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {pts.shape}")

    diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
    for idx in wrap_angle_indices:
        diff[:, :, idx] = wrap_angle(diff[:, :, idx])

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(1, 1, -1)
        diff = diff * w

    if metric == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=-1))
    if metric == "chebyshev":
        return np.max(np.abs(diff), axis=-1)
    if metric == "manhattan":
        return np.sum(np.abs(diff), axis=-1)
    raise ValueError(f"Unsupported metric {metric!r}. Choose euclidean, chebyshev, or manhattan.")


def compute_recurrence_matrix(
    data: Trajectory | np.ndarray,
    *,
    threshold: float | None = None,
    target_rr: float | None = 0.05,
    metric: MetricType = "euclidean",
    wrap_angle_indices: tuple[int, ...] | None = None,
    weights: np.ndarray | None = None,
    theiler_window: int = 1,
    l_min: int = 2,
    v_min: int = 2,
    max_points: int = 1000,
) -> RecurrenceResult:
    """Compute a recurrence matrix and RQA metrics.

    Args:
        data: ``Trajectory``, 1D scalar series ``(N,)``, or 2D state/embedded array ``(N, D)``.
        threshold: Explicit distance threshold ``epsilon``. If ``None``, chosen as the
            quantile matching ``target_rr`` over off-Theiler pairs.
        target_rr: Target recurrence rate used when ``threshold is None``.
        metric: Distance norm (``"euclidean"``, ``"chebyshev"``, or ``"manhattan"``).
        wrap_angle_indices: Column indices to wrap mod ``2*pi`` when computing differences.
            Defaults to ``(0, 2)`` for ``Trajectory`` inputs and ``()`` otherwise.
        weights: Optional per-dimension scaling factors multiplied before norm.
        theiler_window: Half-width of main diagonal band excluded from RQA metrics.
        l_min: Minimum diagonal line length counted in DET/L/ENTR.
        v_min: Minimum vertical line length counted in LAM/TT.
        max_points: Safety cap on matrix dimension; longer series are uniformly subsampled.
    """
    if isinstance(data, Trajectory):
        pts = np.asarray(data.states, dtype=np.float64)
        eff_wrap: tuple[int, ...] = (0, 2) if wrap_angle_indices is None else wrap_angle_indices
        if weights is None:
            omega_scale = float(np.sqrt(data.params.g / data.params.L1)) if data.params.g > 0 else 1.0
            weights = np.array([1.0, 1.0 / omega_scale, 1.0, 1.0 / omega_scale], dtype=np.float64)
    else:
        pts = np.asarray(data, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[:, np.newaxis]
        eff_wrap = () if wrap_angle_indices is None else wrap_angle_indices

    if pts.ndim != 2 or pts.shape[0] < 4:
        raise ValueError(f"Expected at least 4 samples, got shape {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Input data contains non-finite values.")

    subsampled = False
    stride = 1
    orig_n = int(pts.shape[0])
    if orig_n > max_points:
        stride = int(np.ceil(orig_n / max_points))
        pts = pts[::stride]
        subsampled = True

    n = int(pts.shape[0])
    w = max(0, int(theiler_window))
    if w >= n - 1:
        raise ValueError(f"theiler_window ({w}) is too large for series length ({n}).")

    dist = pairwise_distances(pts, metric=metric, wrap_angle_indices=eff_wrap, weights=weights)

    # Mask of pairs outside the Theiler band
    idx = np.arange(n)
    valid_mask = np.abs(idx[:, None] - idx[None, :]) > w
    valid_dists = dist[valid_mask]

    if threshold is None:
        rr_target = 0.05 if target_rr is None else float(target_rr)
        if not (0.0 < rr_target < 1.0):
            raise ValueError(f"target_rr must be in (0, 1), got {rr_target}")
        eps = float(np.quantile(valid_dists, rr_target))
    else:
        eps = float(threshold)
        if eps < 0.0 or not np.isfinite(eps):
            raise ValueError(f"threshold must be finite and non-negative, got {eps}")

    rec = (dist <= eps).astype(np.uint8)
    valid_rec_count = int(np.sum(rec[valid_mask]))
    total_valid_pairs = int(np.sum(valid_mask))
    rr = float(valid_rec_count / total_valid_pairs) if total_valid_pairs > 0 else 0.0

    # Diagonal lines (strictly upper triangle offsets k > w; symmetric matrix so counts match)
    diag_lengths: list[int] = []
    for k in range(w + 1, n):
        diag = np.diagonal(rec, offset=k)
        diag_lengths.extend(_run_lengths_1d(diag))

    # Count recurrence points strictly above Theiler band
    upper_mask = (idx[None, :] - idx[:, None]) > w
    upper_rec_points = int(np.sum(rec[upper_mask]))

    diag_arr = np.asarray(diag_lengths, dtype=np.int64)
    long_diag = diag_arr[diag_arr >= l_min]
    if upper_rec_points > 0 and long_diag.size > 0:
        det = float(np.sum(long_diag) / upper_rec_points)
        avg_l = float(np.mean(long_diag))
        max_l = int(np.max(long_diag))
        div = float(1.0 / max_l) if max_l > 0 else 0.0
        _, counts = np.unique(long_diag, return_counts=True)
        probs = counts / np.sum(counts)
        entr = float(-np.sum(probs * np.log(probs)))
    else:
        det = 0.0
        avg_l = 0.0
        max_l = int(np.max(diag_arr)) if diag_arr.size > 0 else 0
        div = float(1.0 / max_l) if max_l > 0 else 0.0
        entr = 0.0

    # Vertical lines (exclude Theiler band entries by zeroing them for vertical line extraction)
    rec_masked = rec.copy()
    rec_masked[~valid_mask] = 0
    vert_lengths: list[int] = []
    for col in range(n):
        vert_lengths.extend(_run_lengths_1d(rec_masked[:, col]))

    vert_arr = np.asarray(vert_lengths, dtype=np.int64)
    long_vert = vert_arr[vert_arr >= v_min]
    if valid_rec_count > 0 and long_vert.size > 0:
        lam = float(np.sum(long_vert) / valid_rec_count)
        tt = float(np.mean(long_vert))
    else:
        lam = 0.0
        tt = 0.0

    return RecurrenceResult(
        matrix=rec,
        threshold=eps,
        recurrence_rate=rr,
        determinism=det,
        laminarity=lam,
        trapping_time=tt,
        avg_diagonal_length=avg_l,
        max_diagonal_length=max_l,
        divergence=div,
        entropy_diagonal=entr,
        theiler_window=w,
        l_min=l_min,
        v_min=v_min,
        metric=metric,
        diagonal_lengths=diag_arr,
        vertical_lengths=vert_arr,
        metadata={
            "original_length": orig_n,
            "matrix_size": n,
            "subsampled": subsampled,
            "stride": stride,
            "wrap_angle_indices": list(eff_wrap),
        },
    )
