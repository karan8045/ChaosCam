"""Publication-style dark-theme Matplotlib figure exporters (PNG & SVG)."""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from chaoscam.contracts.diagnostics import CalibrationData, EnergyReport, LyapunovResult
from chaoscam.contracts.forecast import ForecastErrorSummary
from chaoscam.contracts.observation import FrameObservation, MarkerID
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.config import DEFAULT_PALETTE
from chaoscam.core.exceptions import StorageError


@contextmanager
def dark_lab_style() -> Iterator[None]:
    """Scoped Matplotlib rcParams applying ChaosCam's dark scientific laboratory theme."""
    bg = DEFAULT_PALETTE["background"]
    surface = DEFAULT_PALETTE["surface"]
    border = DEFAULT_PALETTE["border"]
    white = DEFAULT_PALETTE["white"]
    muted = DEFAULT_PALETTE["text_secondary"]
    rc = {
        "figure.facecolor": bg,
        "axes.facecolor": surface,
        "axes.edgecolor": border,
        "axes.labelcolor": white,
        "axes.titlecolor": white,
        "axes.grid": True,
        "grid.color": border,
        "grid.alpha": 0.55,
        "grid.linewidth": 0.6,
        "xtick.color": muted,
        "ytick.color": muted,
        "text.color": white,
        "legend.facecolor": surface,
        "legend.edgecolor": border,
        "legend.labelcolor": white,
        "savefig.facecolor": bg,
        "savefig.edgecolor": bg,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
    }
    with plt.rc_context(rc):
        yield


def save_figure(
    fig: Figure,
    output_path: str | Path,
    *,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Save a Matplotlib figure in one or more formats (e.g., PNG, SVG)."""
    base = Path(output_path)
    if base.suffix.lower().lstrip(".") in {"png", "svg", "pdf"}:
        stem = base.with_suffix("")
    else:
        stem = base
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    try:
        for fmt in formats:
            ext = fmt.lower().lstrip(".")
            if ext not in {"png", "svg", "pdf"}:
                raise StorageError(f"Unsupported figure format {fmt!r}")
            out = stem.with_suffix(f".{ext}")
            fig.savefig(out, format=ext, dpi=dpi, bbox_inches="tight")
            saved.append(out)
    except OSError as exc:
        raise StorageError(f"Failed saving figure to {stem}: {exc}") from exc
    return saved


def figure_to_png_bytes(fig: Figure, *, dpi: int = 180) -> bytes:
    """Render a Matplotlib figure to in-memory PNG bytes (useful for PDF embedding)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def build_trajectory_figure(
    trajectory: Trajectory,
    *,
    observations: Sequence[FrameObservation] | None = None,
    calibration: CalibrationData | None = None,
    title: str | None = None,
) -> Figure:
    """Create a 2-panel dark-theme trajectory figure (angles vs time, XY bob path)."""
    with dark_lab_style():
        fig, (ax_ang, ax_xy) = plt.subplots(1, 2, figsize=(11.0, 4.4))
        t = trajectory.timestamps
        ax_ang.plot(t, trajectory.theta1, color=DEFAULT_PALETTE["cyan"], lw=1.4, label=r"$\theta_1$ (rad)")
        ax_ang.plot(t, trajectory.theta2, color=DEFAULT_PALETTE["magenta"], lw=1.4, label=r"$\theta_2$ (rad)")
        ax_ang.set_xlabel("Time (s)")
        ax_ang.set_ylabel("Angle from downward vertical (rad)")
        ax_ang.set_title("Generalized Angles vs Time")
        ax_ang.legend(loc="best")

        _, _, x2, y2 = trajectory.cartesian()
        kind = "Synthetic" if trajectory.is_synthetic else "Model/Reference"
        ax_xy.plot(x2, y2, color=DEFAULT_PALETTE["cyan"], lw=1.2, alpha=0.9, label=f"{kind} P2 path")
        ax_xy.scatter([0.0], [0.0], color=DEFAULT_PALETTE["white"], s=36, zorder=5, label="Pivot P0")
        if len(x2) > 0:
            ax_xy.scatter([x2[0]], [y2[0]], color=DEFAULT_PALETTE["green"], s=42, zorder=5, label="Start")
            ax_xy.scatter([x2[-1]], [y2[-1]], color=DEFAULT_PALETTE["gold"], s=42, zorder=5, label="End")

        if observations and calibration is not None:
            ox, oy = [], []
            for obs in observations:
                det = obs.get(MarkerID.P2)
                if det.is_valid() and np.isfinite(det.x_px) and np.isfinite(det.y_px):
                    xm, ym = calibration.pixel_to_meters(det.x_px, det.y_px)
                    ox.append(float(xm))
                    oy.append(float(ym))
            if ox:
                ax_xy.scatter(
                    ox,
                    oy,
                    color=DEFAULT_PALETTE["red"],
                    s=10,
                    alpha=0.7,
                    label="Observed P2",
                )

        ax_xy.set_aspect("equal", adjustable="datalim")
        ax_xy.set_xlabel("x (m)")
        ax_xy.set_ylabel("y (m, +up)")
        ax_xy.set_title("Distal Bob Trajectory (Physical Plane)")
        ax_xy.legend(loc="best", fontsize=8)

        fig.suptitle(title or f"ChaosCam Trajectory ({trajectory.label or trajectory.solver})", y=1.02)
        fig.tight_layout()
        return fig


def export_trajectory_figure(
    trajectory: Trajectory,
    output_path: str | Path,
    *,
    observations: Sequence[FrameObservation] | None = None,
    calibration: CalibrationData | None = None,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    title: str | None = None,
) -> list[Path]:
    """Export trajectory figure in PNG/SVG formats."""
    fig = build_trajectory_figure(
        trajectory,
        observations=observations,
        calibration=calibration,
        title=title,
    )
    try:
        return save_figure(fig, output_path, formats=formats, dpi=dpi)
    finally:
        plt.close(fig)


def _extract_state_arrays(
    source: Trajectory | Sequence[PhysicalState],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(source, Trajectory):
        return source.theta1, source.omega1, source.theta2, source.omega2
    if not source:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty
    th1 = np.array([s.theta1 for s in source], dtype=np.float64)
    om1 = np.array([s.omega1 for s in source], dtype=np.float64)
    th2 = np.array([s.theta2 for s in source], dtype=np.float64)
    om2 = np.array([s.omega2 for s in source], dtype=np.float64)
    return th1, om1, th2, om2


def build_phase_space_figure(
    source: Trajectory | Sequence[PhysicalState],
    *,
    title: str | None = None,
) -> Figure:
    """Create a side-by-side phase portrait for (theta1, omega1) and (theta2, omega2)."""
    th1, om1, th2, om2 = _extract_state_arrays(source)
    with dark_lab_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
        for ax, th, om, color, idx in (
            (ax1, th1, om1, DEFAULT_PALETTE["cyan"], 1),
            (ax2, th2, om2, DEFAULT_PALETTE["magenta"], 2),
        ):
            if len(th) > 0:
                ax.plot(th, om, color=color, lw=1.0, alpha=0.88)
                ax.scatter([th[0]], [om[0]], color=DEFAULT_PALETTE["green"], s=36, zorder=5, label="Start")
                ax.scatter([th[-1]], [om[-1]], color=DEFAULT_PALETTE["gold"], s=36, zorder=5, label="End")
                ax.legend(loc="best", fontsize=8)
            else:
                ax.text(0.5, 0.5, "No state data", ha="center", va="center", transform=ax.transAxes)
            ax.set_xlabel(rf"$\theta_{idx}$ (rad)")
            ax.set_ylabel(rf"$\omega_{idx}$ (rad/s)")
            ax.set_title(rf"Phase Portrait — Link {idx}")
        fig.suptitle(title or "ChaosCam Phase-Space Portraits", y=1.02)
        fig.tight_layout()
        return fig


def export_phase_space_figure(
    source: Trajectory | Sequence[PhysicalState],
    output_path: str | Path,
    *,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    title: str | None = None,
) -> list[Path]:
    """Export phase-space portrait figure in PNG/SVG formats."""
    fig = build_phase_space_figure(source, title=title)
    try:
        return save_figure(fig, output_path, formats=formats, dpi=dpi)
    finally:
        plt.close(fig)


def build_energy_figure(
    energy_report: EnergyReport,
    *,
    title: str | None = None,
) -> Figure:
    """Create a 2-panel mechanical energy decomposition and drift/dissipation figure."""
    with dark_lab_style():
        fig, (ax_e, ax_d) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
        t = energy_report.timestamps
        ax_e.plot(t, energy_report.kinetic_total, color=DEFAULT_PALETTE["cyan"], lw=1.2, label="Kinetic T (J)")
        ax_e.plot(t, energy_report.potential, color=DEFAULT_PALETTE["magenta"], lw=1.2, label="Potential V (J)")
        ax_e.plot(t, energy_report.total, color=DEFAULT_PALETTE["white"], lw=1.5, label="Total E = T + V (J)")
        ax_e.set_ylabel("Energy (J)")
        ax_e.set_title("Mechanical Energy Decomposition")
        ax_e.legend(loc="best", ncol=3, fontsize=8.5)

        drift = energy_report.total - energy_report.initial_energy
        ax_d.plot(t, drift, color=DEFAULT_PALETTE["gold"], lw=1.3, label=r"$\Delta E = E(t) - E(t_0)$ (J)")
        if energy_report.expected_dissipation is not None:
            ax_d.plot(
                t,
                energy_report.expected_dissipation,
                color=DEFAULT_PALETTE["green"],
                lw=1.2,
                ls="--",
                label="Expected dissipation (J)",
            )
        if energy_report.residual_discrepancy is not None:
            ax_d.plot(
                t,
                energy_report.residual_discrepancy,
                color=DEFAULT_PALETTE["red"],
                lw=1.0,
                alpha=0.85,
                label="Residual discrepancy (J)",
            )
        ax_d.axhline(0.0, color=DEFAULT_PALETTE["text_secondary"], lw=0.7, ls=":")
        ax_d.set_xlabel("Time (s)")
        ax_d.set_ylabel("Energy Change (J)")
        ax_d.set_title(
            f"Energy Drift (max={energy_report.max_drift:.3e} J, rel={energy_report.relative_drift:.3e})"
        )
        ax_d.legend(loc="best", fontsize=8.5)

        fig.suptitle(title or "ChaosCam Energy Conservation & Dissipation Analysis", y=1.01)
        fig.tight_layout()
        return fig


def export_energy_figure(
    energy_report: EnergyReport,
    output_path: str | Path,
    *,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    title: str | None = None,
) -> list[Path]:
    """Export energy conservation/dissipation figure in PNG/SVG formats."""
    fig = build_energy_figure(energy_report, title=title)
    try:
        return save_figure(fig, output_path, formats=formats, dpi=dpi)
    finally:
        plt.close(fig)


def build_prediction_error_figure(
    errors: ForecastErrorSummary | Sequence[ForecastErrorSummary],
    *,
    title: str | None = None,
) -> Figure:
    """Create a prediction error vs elapsed forecast time figure."""
    err_list = [errors] if isinstance(errors, ForecastErrorSummary) else list(errors)
    colors = [
        DEFAULT_PALETTE["cyan"],
        DEFAULT_PALETTE["magenta"],
        DEFAULT_PALETTE["gold"],
        DEFAULT_PALETTE["green"],
    ]
    with dark_lab_style():
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        if not err_list:
            ax.text(0.5, 0.5, "No forecast error data available", ha="center", va="center", transform=ax.transAxes)
        else:
            tol_values = []
            for idx, err in enumerate(err_list):
                t = np.asarray(err.timestamps, dtype=np.float64)
                dt = t - t[0] if len(t) > 0 else t
                c = colors[idx % len(colors)]
                tag = f"{err.forecast_id} (RMSE={err.rmse_m * 1e3:.2f} mm)"
                ax.plot(dt, err.error_series_m * 1e3, color=c, lw=1.5, label=tag)
                if err.observed_horizon_s is not None:
                    ax.axvline(err.observed_horizon_s, color=c, lw=1.0, ls="--", alpha=0.8)
                tol_values.append(err.tolerance_m * 1e3)
            tol_mm = tol_values[0]
            ax.axhline(
                tol_mm,
                color=DEFAULT_PALETTE["red"],
                lw=1.1,
                ls=":",
                label=f"Tolerance ({tol_mm:.2f} mm)",
            )
            ax.legend(loc="best", fontsize=8.5)
        ax.set_xlabel("Forecast Lead Time (s)")
        ax.set_ylabel("Distal Bob Position Error (mm)")
        ax.set_title(title or "Open-Loop Prediction Error vs Lead Time")
        fig.tight_layout()
        return fig


def export_prediction_error_figure(
    errors: ForecastErrorSummary | Sequence[ForecastErrorSummary],
    output_path: str | Path,
    *,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    title: str | None = None,
) -> list[Path]:
    """Export prediction error figure in PNG/SVG formats."""
    fig = build_prediction_error_figure(errors, title=title)
    try:
        return save_figure(fig, output_path, formats=formats, dpi=dpi)
    finally:
        plt.close(fig)


def build_lyapunov_figure(
    result: LyapunovResult,
    *,
    title: str | None = None,
) -> Figure:
    """Create a finite-time Lyapunov exponent convergence plot with honest status labeling."""
    with dark_lab_style():
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        has_series = (
            result.time_series_t is not None
            and result.time_series_lambda is not None
            and len(result.time_series_t) > 0
            and len(result.time_series_lambda) > 0
        )
        if has_series:
            t = np.asarray(result.time_series_t, dtype=np.float64)
            lam = np.asarray(result.time_series_lambda, dtype=np.float64)
            ax.plot(t, lam, color=DEFAULT_PALETTE["cyan"], lw=1.4, label=rf"$\lambda_1(t)$ ({result.method})")
            if result.exponent is not None:
                ax.axhline(
                    result.exponent,
                    color=DEFAULT_PALETTE["gold"],
                    lw=1.1,
                    ls="--",
                    label=rf"Estimate: {result.exponent:.4f} {result.units}",
                )
            if result.confidence_interval is not None:
                lo, hi = result.confidence_interval
                ax.axhspan(
                    lo,
                    hi,
                    color=DEFAULT_PALETTE["gold"],
                    alpha=0.14,
                    label=f"CI [{lo:.4f}, {hi:.4f}] {result.units}",
                )
            ax.axhline(0.0, color=DEFAULT_PALETTE["text_secondary"], lw=0.8, ls=":")
            ax.legend(loc="best", fontsize=8.5)
        else:
            msg = (
                f"No time-series convergence data supplied.\n"
                f"Method: {result.method} | Status: {result.status.upper()}"
            )
            if result.exponent is not None:
                msg += f"\nExponent: {result.exponent:.4f} {result.units}"
            ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=10.5)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Lyapunov Exponent ({result.units})")
        status_label = result.status.upper()
        ax.set_title(title or f"Lyapunov Convergence ({result.method}) — Status: {status_label}")
        fig.tight_layout()
        return fig


def export_lyapunov_figure(
    result: LyapunovResult,
    output_path: str | Path,
    *,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    title: str | None = None,
) -> list[Path]:
    """Export Lyapunov convergence figure in PNG/SVG formats."""
    fig = build_lyapunov_figure(result, title=title)
    try:
        return save_figure(fig, output_path, formats=formats, dpi=dpi)
    finally:
        plt.close(fig)


def build_chaos_map_figure(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    values: np.ndarray,
    *,
    xlabel: str = r"$\theta_{1,0}$ (rad)",
    ylabel: str = r"$\theta_{2,0}$ (rad)",
    cbar_label: str = r"Metric value",
    title: str | None = None,
    cmap: str = "magma",
) -> Figure:
    """Create a 2D heatmap for Lyapunov, sensitivity, or flip-time chaos maps."""
    gx = np.asarray(grid_x, dtype=np.float64)
    gy = np.asarray(grid_y, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 2:
        raise StorageError(f"chaos map values must be 2D, got shape {vals.shape}")
    with dark_lab_style():
        fig, ax = plt.subplots(figsize=(7.4, 6.0))
        extent = [float(gx.min()), float(gx.max()), float(gy.min()), float(gy.max())]
        im = ax.imshow(
            vals,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap,
            interpolation="nearest",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(cbar_label, color=DEFAULT_PALETTE["white"])
        cbar.ax.yaxis.set_tick_params(color=DEFAULT_PALETTE["text_secondary"])
        plt.setp(cbar.ax.get_yticklabels(), color=DEFAULT_PALETTE["text_secondary"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title or "ChaosCam Initial-Condition Map")
        fig.tight_layout()
        return fig


def export_chaos_map_figure(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    values: np.ndarray,
    output_path: str | Path,
    *,
    xlabel: str = r"$\theta_{1,0}$ (rad)",
    ylabel: str = r"$\theta_{2,0}$ (rad)",
    cbar_label: str = r"Metric value",
    title: str | None = None,
    cmap: str = "magma",
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Export 2D chaos map figure in PNG/SVG formats."""
    fig = build_chaos_map_figure(
        grid_x,
        grid_y,
        values,
        xlabel=xlabel,
        ylabel=ylabel,
        cbar_label=cbar_label,
        title=title,
        cmap=cmap,
    )
    try:
        return save_figure(fig, output_path, formats=formats, dpi=dpi)
    finally:
        plt.close(fig)
