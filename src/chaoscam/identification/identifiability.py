"""Jacobian singular-value and correlation-matrix identifiability diagnostics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Linearized local parameter identifiability diagnostics from residual Jacobian."""

    param_names: tuple[str, ...]
    singular_values: np.ndarray  # (P,) raw Jacobian singular values
    normalized_singular_values: np.ndarray  # (P,) column-normalized singular values
    condition_number: float
    normalized_condition_number: float
    effective_rank: int
    covariance: np.ndarray  # (P, P) approximate parameter covariance
    std_errors: dict[str, float]
    relative_std_errors: dict[str, float]
    correlation_matrix: np.ndarray  # (P, P)
    high_correlation_pairs: tuple[tuple[str, str, float], ...]
    zero_sensitivity_params: tuple[str, ...]
    status: str  # "identifiable", "weakly_identifiable", "non_identifiable"
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def analyze_identifiability(
    jacobian: np.ndarray,
    param_names: Sequence[str],
    *,
    residual_variance: float = 1.0,
    param_values: Sequence[float] | None = None,
    rcond: float = 1e-10,
    corr_threshold: float = 0.95,
    weak_cond_threshold: float = 1e4,
    non_ident_cond_threshold: float = 1e8,
) -> IdentifiabilityReport:
    """Assess local parameter identifiability from Jacobian ``J = dr/dp``.

    Uses both raw and column-normalized SVD so parameters of widely differing
    physical units (e.g., ``L1 ~ 0.25 m`` vs ``c1 ~ 1e-3 N·m·s/rad``) are judged
    fairly.
    """
    j_mat = np.asarray(jacobian, dtype=np.float64)
    if j_mat.ndim != 2:
        raise ValueError(f"Jacobian must be 2D, got shape {j_mat.shape}")
    m, p = j_mat.shape
    names = tuple(str(n) for n in param_names)
    if len(names) != p:
        raise ValueError(
            f"param_names length ({len(names)}) must match Jacobian columns ({p})"
        )
    if p == 0:
        raise ValueError("At least one parameter is required for identifiability analysis")
    if not math.isfinite(residual_variance) or residual_variance < 0.0:
        raise ValueError(f"residual_variance must be finite and non-negative, got {residual_variance}")

    # Replace any non-finite entries defensively only after recording warning
    has_nonfinite = not bool(np.all(np.isfinite(j_mat)))
    if has_nonfinite:
        j_mat = np.where(np.isfinite(j_mat), j_mat, 0.0)

    # Raw SVD
    _, s_raw, _ = np.linalg.svd(j_mat, full_matrices=False)
    # Pad s_raw if m < p
    if s_raw.size < p:
        s_raw_padded = np.zeros(p, dtype=np.float64)
        s_raw_padded[: s_raw.size] = s_raw
    else:
        s_raw_padded = s_raw

    s_max = float(s_raw_padded[0]) if s_raw_padded.size > 0 else 0.0
    s_min = float(s_raw_padded[-1]) if s_raw_padded.size > 0 else 0.0
    cond_raw = float(s_max / s_min) if s_min > 0.0 else float("inf")

    # Column-normalized SVD to remove unit-scaling bias
    col_norms = np.linalg.norm(j_mat, axis=0)
    zero_cols = [names[i] for i in range(p) if col_norms[i] <= 1e-14]
    safe_norms = np.where(col_norms > 1e-14, col_norms, 1.0)
    j_norm = j_mat / safe_norms[np.newaxis, :]
    _, s_norm, vt_norm = np.linalg.svd(j_norm, full_matrices=False)
    if s_norm.size < p:
        s_norm_padded = np.zeros(p, dtype=np.float64)
        s_norm_padded[: s_norm.size] = s_norm
    else:
        s_norm_padded = s_norm

    sn_max = float(s_norm_padded[0]) if s_norm_padded.size > 0 else 0.0
    sn_min = float(s_norm_padded[-1]) if s_norm_padded.size > 0 else 0.0
    cond_norm = float(sn_max / sn_min) if sn_min > 0.0 else float("inf")

    rank_thresh = rcond * sn_max if sn_max > 0.0 else 0.0
    effective_rank = int(np.sum(s_norm > rank_thresh)) if sn_max > 0.0 else 0

    # Covariance via column-scaled SVD pseudoinverse:
    # J = J_norm @ D => (J^T J)^+ = D^-1 (V S^-2 V^T) D^-1
    inv_sq = np.zeros_like(s_norm)
    active = s_norm > rank_thresh
    inv_sq[active] = 1.0 / (s_norm[active] ** 2)
    cov_norm = (vt_norm.T * inv_sq[np.newaxis, :]) @ vt_norm
    inv_d = np.where(col_norms > 1e-14, 1.0 / safe_norms, 0.0)
    cov = residual_variance * (inv_d[:, np.newaxis] * cov_norm * inv_d[np.newaxis, :])
    cov = 0.5 * (cov + cov.T)

    # Mark unidentifiable zero-sensitivity diagonals as inf variance
    diag = np.diag(cov).copy()
    std_err_arr = np.full(p, float("inf"), dtype=np.float64)
    for i in range(p):
        if col_norms[i] > 1e-14 and diag[i] >= 0.0 and math.isfinite(diag[i]):
            std_err_arr[i] = float(math.sqrt(diag[i]))

    std_errors = {names[i]: float(std_err_arr[i]) for i in range(p)}
    rel_std_errors: dict[str, float] = {}
    if param_values is not None:
        if len(param_values) != p:
            raise ValueError("param_values length must match param_names length")
        for i, name in enumerate(names):
            val = abs(float(param_values[i]))
            if val > 1e-15 and math.isfinite(std_err_arr[i]):
                rel_std_errors[name] = float(std_err_arr[i] / val)
            else:
                rel_std_errors[name] = float("inf")
    else:
        rel_std_errors = {name: float("nan") for name in names}

    # Correlation matrix
    corr = np.eye(p, dtype=np.float64)
    high_pairs: list[tuple[str, str, float]] = []
    for i in range(p):
        for j in range(i + 1, p):
            if (
                math.isfinite(std_err_arr[i])
                and math.isfinite(std_err_arr[j])
                and std_err_arr[i] > 0.0
                and std_err_arr[j] > 0.0
            ):
                r_ij = float(np.clip(cov[i, j] / (std_err_arr[i] * std_err_arr[j]), -1.0, 1.0))
                corr[i, j] = r_ij
                corr[j, i] = r_ij
                if abs(r_ij) >= corr_threshold:
                    high_pairs.append((names[i], names[j], r_ij))
            else:
                corr[i, j] = float("nan")
                corr[j, i] = float("nan")

    # Classify identifiability
    notes_parts: list[str] = []
    if has_nonfinite:
        notes_parts.append("Jacobian contained non-finite entries replaced with 0.")
    if zero_cols:
        notes_parts.append(f"Zero-sensitivity parameters: {', '.join(zero_cols)}.")
    if effective_rank < p:
        notes_parts.append(f"Rank deficient: effective rank {effective_rank}/{p}.")
    if high_pairs:
        pair_desc = ", ".join(f"{a}-{b} (r={r:.3f})" for a, b, r in high_pairs)
        notes_parts.append(f"Highly correlated pairs: {pair_desc}.")

    if zero_cols or effective_rank < p or cond_norm >= non_ident_cond_threshold:
        status = "non_identifiable"
    elif (
        cond_norm >= weak_cond_threshold
        or high_pairs
        or any(math.isfinite(v) and v > 0.5 for v in rel_std_errors.values())
    ):
        status = "weakly_identifiable"
    else:
        status = "identifiable"

    return IdentifiabilityReport(
        param_names=names,
        singular_values=s_raw_padded,
        normalized_singular_values=s_norm_padded,
        condition_number=cond_raw,
        normalized_condition_number=cond_norm,
        effective_rank=effective_rank,
        covariance=cov,
        std_errors=std_errors,
        relative_std_errors=rel_std_errors,
        correlation_matrix=corr,
        high_correlation_pairs=tuple(high_pairs),
        zero_sensitivity_params=tuple(zero_cols),
        status=status,
        notes=" ".join(notes_parts),
        metadata={
            "n_residuals": int(m),
            "n_params": int(p),
            "residual_variance": float(residual_variance),
            "column_norms": col_norms.tolist(),
            "has_nonfinite_jacobian": has_nonfinite,
        },
    )
