"""Diagnostic, calibration, Lyapunov, and energy report contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LyapunovResult:
    """Result from Benettin, variational QR, or Rosenstein Lyapunov analysis."""

    method: str
    exponent: float | None  # s^-1 (None if inconclusive/failed)
    spectrum: list[float] | None = None
    time_series_t: np.ndarray | None = None
    time_series_lambda: np.ndarray | None = None
    status: str = "inconclusive"  # "converged", "inconclusive", "unstable", "failed"
    confidence_interval: tuple[float, float] | None = None
    units: str = "1/s"
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "exponent": self.exponent,
            "spectrum": self.spectrum,
            "status": self.status,
            "confidence_interval": list(self.confidence_interval)
            if self.confidence_interval is not None
            else None,
            "units": self.units,
            "notes": self.notes,
            "metadata": self.metadata,
        }


@dataclass
class CalibrationData:
    """Spatial calibration mapping image pixels (+Y down) to physical meters (+Y up)."""

    pixels_per_meter: float
    pivot_px: tuple[float, float]
    homography: np.ndarray | None = None
    camera_matrix: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None
    reprojection_error_px: float = 0.0
    scale_uncertainty_pct: float = 0.0
    is_valid: bool = True
    method: str = "manual_scale"
    image_size: tuple[int, int] = (1280, 720)
    arm1_m: float | None = None
    arm2_m: float | None = None
    notes: str = ""

    def pixel_to_meters(self, x_px: float | np.ndarray, y_px: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert image coordinates (+Y down) to physical plane meters relative to pivot (+Y up)."""
        x_arr = np.asarray(x_px, dtype=np.float64)
        y_arr = np.asarray(y_px, dtype=np.float64)
        if self.homography is not None:
            pts = np.stack([x_arr, y_arr, np.ones_like(x_arr)], axis=-1)
            mapped = pts @ self.homography.T
            w = mapped[..., 2]
            xm = mapped[..., 0] / w
            ym = mapped[..., 1] / w
            return xm, ym
        scale = 1.0 / self.pixels_per_meter
        return (x_arr - self.pivot_px[0]) * scale, -(y_arr - self.pivot_px[1]) * scale

    def meters_to_pixel(self, x_m: float | np.ndarray, y_m: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert physical plane meters (+Y up) to image pixels (+Y down)."""
        x_arr = np.asarray(x_m, dtype=np.float64)
        y_arr = np.asarray(y_m, dtype=np.float64)
        if self.homography is not None:
            h_inv = np.linalg.inv(self.homography)
            pts = np.stack([x_arr, y_arr, np.ones_like(x_arr)], axis=-1)
            mapped = pts @ h_inv.T
            w = mapped[..., 2]
            return mapped[..., 0] / w, mapped[..., 1] / w
        return x_arr * self.pixels_per_meter + self.pivot_px[0], -y_arr * self.pixels_per_meter + self.pivot_px[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pixels_per_meter": float(self.pixels_per_meter),
            "pivot_px": [float(self.pivot_px[0]), float(self.pivot_px[1])],
            "homography": None if self.homography is None else self.homography.tolist(),
            "camera_matrix": None if self.camera_matrix is None else self.camera_matrix.tolist(),
            "dist_coeffs": None if self.dist_coeffs is None else self.dist_coeffs.tolist(),
            "reprojection_error_px": float(self.reprojection_error_px),
            "scale_uncertainty_pct": float(self.scale_uncertainty_pct),
            "is_valid": bool(self.is_valid),
            "method": self.method,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "arm1_m": self.arm1_m,
            "arm2_m": self.arm2_m,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationData:
        piv = data.get("pivot_px", [640.0, 240.0])
        img_sz = data.get("image_size", [1280, 720])
        return cls(
            pixels_per_meter=float(data["pixels_per_meter"]),
            pivot_px=(float(piv[0]), float(piv[1])),
            homography=None if data.get("homography") is None else np.asarray(data["homography"], dtype=np.float64),
            camera_matrix=None
            if data.get("camera_matrix") is None
            else np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=None
            if data.get("dist_coeffs") is None
            else np.asarray(data["dist_coeffs"], dtype=np.float64),
            reprojection_error_px=float(data.get("reprojection_error_px", 0.0)),
            scale_uncertainty_pct=float(data.get("scale_uncertainty_pct", 0.0)),
            is_valid=bool(data.get("is_valid", True)),
            method=str(data.get("method", "manual_scale")),
            image_size=(int(img_sz[0]), int(img_sz[1])),
            arm1_m=data.get("arm1_m"),
            arm2_m=data.get("arm2_m"),
            notes=str(data.get("notes", "")),
        )


@dataclass
class EnergyReport:
    """Mechanical energy decomposition and conservation/dissipation diagnostics."""

    timestamps: np.ndarray
    kinetic_trans: np.ndarray
    kinetic_rot: np.ndarray
    kinetic_total: np.ndarray
    potential: np.ndarray
    total: np.ndarray
    initial_energy: float
    max_drift: float
    relative_drift: float
    expected_dissipation: np.ndarray | None = None
    residual_discrepancy: np.ndarray | None = None
    reference_scale: float = 1.0
