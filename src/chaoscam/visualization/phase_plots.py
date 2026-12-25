"""PyQtGraph scientific plot helpers for ChaosCam."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

from chaoscam.core.config import DEFAULT_PALETTE


def configure_pyqtgraph() -> None:
    """Apply ChaosCam dark laboratory styling globally to PyQtGraph."""
    pg.setConfigOptions(
        antialias=True,
        background=DEFAULT_PALETTE["surface"],
        foreground=DEFAULT_PALETTE["text_secondary"],
    )


def style_plot_item(
    plot: pg.PlotItem,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    show_grid: bool = True,
) -> pg.PlotItem:
    """Style a PyQtGraph PlotItem with crisp laboratory axes and typography."""
    plot.setMenuEnabled(False)
    plot.showGrid(x=show_grid, y=show_grid, alpha=0.18)
    plot.getViewBox().setBackgroundColor(DEFAULT_PALETTE["surface"])

    for axis_name in ("left", "bottom"):
        ax = plot.getAxis(axis_name)
        ax.setPen(pg.mkPen(DEFAULT_PALETTE["border"], width=1))
        ax.setTextPen(pg.mkPen(DEFAULT_PALETTE["text_secondary"]))

    if title:
        plot.setTitle(title, color=DEFAULT_PALETTE["white"], size="10pt")
    if xlabel:
        plot.setLabel("bottom", xlabel, color=DEFAULT_PALETTE["text_secondary"])
    if ylabel:
        plot.setLabel("left", ylabel, color=DEFAULT_PALETTE["text_secondary"])
    return plot


class PhasePlotFactory:
    """Factory creating styled PyQtGraph widgets for all ChaosCam diagnostics."""

    def __init__(self) -> None:
        configure_pyqtgraph()

    @staticmethod
    def _make_widget(
        title: str, xlabel: str, ylabel: str
    ) -> tuple[pg.PlotWidget, pg.PlotItem]:
        widget = pg.PlotWidget()
        widget.setBackground(DEFAULT_PALETTE["surface"])
        item = widget.getPlotItem()
        style_plot_item(item, title=title, xlabel=xlabel, ylabel=ylabel)
        return widget, item

    def create_angle_time_plot(self) -> tuple[pg.PlotWidget, dict[str, pg.PlotDataItem]]:
        w, p = self._make_widget("Angles vs Time", "t (s)", "θ (rad)")
        p.addLegend(offset=(10, 10), labelTextColor=DEFAULT_PALETTE["text_secondary"])
        curves = {
            "theta1": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["cyan"], width=1.6), name="θ1"),
            "theta2": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["gold"], width=1.6), name="θ2"),
        }
        return w, curves

    def create_velocity_time_plot(self) -> tuple[pg.PlotWidget, dict[str, pg.PlotDataItem]]:
        w, p = self._make_widget("Angular Velocity vs Time", "t (s)", "ω (rad/s)")
        p.addLegend(offset=(10, 10), labelTextColor=DEFAULT_PALETTE["text_secondary"])
        curves = {
            "omega1": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["cyan"], width=1.5), name="ω1"),
            "omega2": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["magenta"], width=1.5), name="ω2"),
        }
        return w, curves

    def create_theta_omega_plot(
        self, which: int = 2
    ) -> tuple[pg.PlotWidget, pg.PlotDataItem]:
        lbl = f"θ{which}"
        w, p = self._make_widget(f"Phase Portrait ({lbl} vs ω{which})", f"{lbl} (rad)", f"ω{which} (rad/s)")
        color = DEFAULT_PALETTE["cyan"] if which == 1 else DEFAULT_PALETTE["magenta"]
        curve = p.plot(pen=pg.mkPen(color, width=1.3))
        return w, curve

    def create_theta1_theta2_plot(self) -> tuple[pg.PlotWidget, pg.PlotDataItem]:
        w, p = self._make_widget("Configuration Space (θ1 vs θ2)", "θ1 (rad)", "θ2 (rad)")
        curve = p.plot(pen=pg.mkPen(DEFAULT_PALETTE["cyan"], width=1.3))
        return w, curve

    def create_omega1_omega2_plot(self) -> tuple[pg.PlotWidget, pg.PlotDataItem]:
        w, p = self._make_widget("Velocity Space (ω1 vs ω2)", "ω1 (rad/s)", "ω2 (rad/s)")
        curve = p.plot(pen=pg.mkPen(DEFAULT_PALETTE["gold"], width=1.3))
        return w, curve

    def create_energy_plot(self) -> tuple[pg.PlotWidget, dict[str, pg.PlotDataItem]]:
        w, p = self._make_widget("Energy Decomposition", "t (s)", "E (J)")
        p.addLegend(offset=(10, 10), labelTextColor=DEFAULT_PALETTE["text_secondary"])
        curves = {
            "kinetic": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["cyan"], width=1.4), name="T (kinetic)"),
            "potential": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["magenta"], width=1.4), name="V (potential)"),
            "total": p.plot(pen=pg.mkPen(DEFAULT_PALETTE["white"], width=1.8), name="E = T + V"),
        }
        return w, curves

    def create_prediction_error_plot(
        self,
    ) -> tuple[pg.PlotWidget, pg.PlotDataItem, pg.InfiniteLine]:
        w, p = self._make_widget("Forecast Position Error", "t (s)", "‖Δr2‖ (mm)")
        curve = p.plot(pen=pg.mkPen(DEFAULT_PALETTE["red"], width=1.7))
        tol_line = pg.InfiniteLine(
            pos=10.0,
            angle=0,
            pen=pg.mkPen(DEFAULT_PALETTE["gold"], width=1.2, style=pg.QtCore.Qt.PenStyle.DashLine),
        )
        p.addItem(tol_line)
        return w, curve, tol_line

    def create_log_divergence_plot(self) -> tuple[pg.PlotWidget, pg.PlotDataItem]:
        w, p = self._make_widget("Log State Divergence", "t (s)", "ln(‖δx(t)‖ / ‖δx0‖)")
        curve = p.plot(pen=pg.mkPen(DEFAULT_PALETTE["magenta"], width=1.7))
        return w, curve

    def create_lyapunov_plot(
        self,
    ) -> tuple[pg.PlotWidget, pg.PlotDataItem, pg.InfiniteLine]:
        w, p = self._make_widget("Running Lyapunov Estimate", "t (s)", "λ(t) (1/s)")
        curve = p.plot(pen=pg.mkPen(DEFAULT_PALETTE["green"], width=1.7))
        zero = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            pen=pg.mkPen(DEFAULT_PALETTE["border"], width=1.1, style=pg.QtCore.Qt.PenStyle.DashLine),
        )
        p.addItem(zero)
        return w, curve, zero

    def create_poincare_plot(self) -> tuple[pg.PlotWidget, pg.ScatterPlotItem]:
        w, p = self._make_widget(
            "Poincaré Section (θ1 = 0, ω1 > 0)", "θ2 (rad)", "ω2 (rad/s)"
        )
        scatter = pg.ScatterPlotItem(
            size=5,
            pen=pg.mkPen(None),
            brush=pg.mkBrush(DEFAULT_PALETTE["cyan"]),
        )
        p.addItem(scatter)
        return w, scatter

    @staticmethod
    def safe_set_data(curve: pg.PlotDataItem, x: np.ndarray, y: np.ndarray) -> None:
        if len(x) == 0 or len(y) == 0:
            curve.setData([], [])
            return
        n = min(len(x), len(y))
        curve.setData(np.asarray(x[:n], dtype=np.float64), np.asarray(y[:n], dtype=np.float64))
