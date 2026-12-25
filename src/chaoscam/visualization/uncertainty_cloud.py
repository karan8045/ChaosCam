"""Ensemble uncertainty cloud scatter and confidence ellipse geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceEllipse:
    """2D Gaussian covariance ellipse parameters in physical meters."""

    center_x: float
    center_y: float
    semi_major: float
    semi_minor: float
    angle_rad: float
    sigma_scale: float
    contour_xy: np.ndarray  # (M, 2) closed polyline points

    @property
    def area_m2(self) -> float:
        return float(np.pi * self.semi_major * self.semi_minor)


def compute_confidence_ellipse(
    points_xy: np.ndarray,
    *,
    sigma_scale: float = 2.0,
    num_vertices: int = 64,
) -> ConfidenceEllipse | None:
    """Compute a 2D covariance confidence ellipse from ``(N, 2)`` sample coordinates.

    Returns ``None`` if fewer than 3 finite points are available.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected shape (N, 2), got {pts.shape}")
    mask = np.all(np.isfinite(pts), axis=1)
    valid = pts[mask]
    if valid.shape[0] < 3:
        return None

    center = np.mean(valid, axis=0)
    centered = valid - center
    cov = np.cov(centered, rowvar=False)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return None

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    semi_major = float(sigma_scale * np.sqrt(eigvals[0]))
    semi_minor = float(sigma_scale * np.sqrt(eigvals[1]))
    angle_rad = float(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

    t = np.linspace(0.0, 2.0 * np.pi, max(12, int(num_vertices)), endpoint=True)
    local = np.column_stack([semi_major * np.cos(t), semi_minor * np.sin(t)])
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    contour = center + local @ rot.T

    return ConfidenceEllipse(
        center_x=float(center[0]),
        center_y=float(center[1]),
        semi_major=semi_major,
        semi_minor=semi_minor,
        angle_rad=angle_rad,
        sigma_scale=float(sigma_scale),
        contour_xy=contour,
    )


def compute_ensemble_spread(points_xy: np.ndarray) -> dict[str, float]:
    """Compute scalar dispersion metrics for an ensemble of 2D endpoints."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        return {"rms_m": 0.0, "max_m": 0.0, "std_x_m": 0.0, "std_y_m": 0.0, "count": 0.0}
    valid = pts[np.all(np.isfinite(pts), axis=1)]
    if valid.shape[0] == 0:
        return {"rms_m": 0.0, "max_m": 0.0, "std_x_m": 0.0, "std_y_m": 0.0, "count": 0.0}
    center = np.mean(valid, axis=0)
    diffs = valid - center
    radii = np.linalg.norm(diffs, axis=1)
    return {
        "rms_m": float(np.sqrt(np.mean(radii**2))),
        "max_m": float(np.max(radii)),
        "std_x_m": float(np.std(diffs[:, 0])),
        "std_y_m": float(np.std(diffs[:, 1])),
        "count": float(valid.shape[0]),
    }
