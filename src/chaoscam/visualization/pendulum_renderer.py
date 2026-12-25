"""High-DPI QPainter renderer for planar double-pendulum overlays and instrumentation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF, QRadialGradient

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.core.config import DEFAULT_PALETTE
from chaoscam.visualization.uncertainty_cloud import ConfidenceEllipse


def _qcolor(key: str, alpha: int = 255) -> QColor:
    c = QColor(DEFAULT_PALETTE[key])
    c.setAlpha(alpha)
    return c


@dataclass
class PendulumRenderStyle:
    """Visual flags for the QPainter double-pendulum canvas."""

    show_grid: bool = True
    show_reach_ring: bool = True
    show_legend: bool = True
    show_angles: bool = True
    show_trail: bool = True
    show_shadow: bool = True
    show_velocity_vectors: bool = False
    bob_radius_px: float = 11.0
    rod_width_px: float = 3.2
    trail_width_px: float = 2.0


@dataclass
class PendulumOverlayState:
    """Bundle of physical states and trajectories rendered in one frame."""

    params: PendulumParameters
    primary_state: np.ndarray  # [theta1, omega1, theta2, omega2]
    primary_color_key: str = "cyan"
    primary_label: str = "ESTIMATE"
    measured_state: np.ndarray | None = None
    perturbed_states: Sequence[np.ndarray] | None = None  # Magenta shadow / ensemble arms
    forecast_xy2: np.ndarray | None = None  # (N, 2) gold open-loop path
    perturbed_trail_xy2: np.ndarray | None = None  # (N, 2) magenta path
    primary_trail_chunks: Sequence[tuple[np.ndarray, float]] | None = None  # (pts, alpha)
    uncertainty_points_xy: np.ndarray | None = None  # (M, 2) ensemble endpoint cloud
    confidence_ellipse: ConfidenceEllipse | None = None
    error_vector: tuple[tuple[float, float], tuple[float, float]] | None = None


def state_to_positions(
    state: np.ndarray, params: PendulumParameters
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Map [theta1, omega1, theta2, omega2] to ((x1, y1), (x2, y2)) in meters (+Y up)."""
    th1 = float(state[0])
    th2 = float(state[2])
    x1 = params.L1 * math.sin(th1)
    y1 = -params.L1 * math.cos(th1)
    x2 = x1 + params.L2 * math.sin(th2)
    y2 = y1 - params.L2 * math.cos(th2)
    return (x1, y1), (x2, y2)


class PendulumRenderer:
    """Crisp high-DPI QPainter helper adhering to ChaosCam scientific color semantics."""

    def __init__(self, style: PendulumRenderStyle | None = None) -> None:
        self.style = style or PendulumRenderStyle()

    def compute_transform(
        self, rect: QRectF, params: PendulumParameters
    ) -> tuple[QPointF, float]:
        """Compute pivot pixel position and pixels-per-meter scale inside ``rect``."""
        total_reach = max(0.05, params.L1 + params.L2)
        margin_frac = 0.80
        half_min = min(rect.width(), rect.height()) * 0.5
        ppm = (half_min * margin_frac) / total_reach
        pivot = QPointF(rect.center().x(), rect.center().y() - rect.height() * 0.04)
        return pivot, ppm

    @staticmethod
    def phys_to_px(x_m: float, y_m: float, pivot: QPointF, ppm: float) -> QPointF:
        """Convert physical (+X right, +Y up) meters to widget pixel coordinates (+Y down)."""
        return QPointF(pivot.x() + x_m * ppm, pivot.y() - y_m * ppm)

    @staticmethod
    def px_to_phys(px: QPointF, pivot: QPointF, ppm: float) -> tuple[float, float]:
        return ((px.x() - pivot.x()) / ppm, -(px.y() - pivot.y()) / ppm)

    def render(
        self,
        painter: QPainter,
        rect: QRectF,
        overlay: PendulumOverlayState,
        *,
        hovered_bob: int | None = None,
        dragging_bob: int | None = None,
    ) -> tuple[QPointF, float]:
        """Render complete double-pendulum scene and return ``(pivot_px, ppm)``."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Background
        painter.fillRect(rect, _qcolor("background"))
        pivot, ppm = self.compute_transform(rect, overlay.params)

        if self.style.show_grid:
            self._draw_grid(painter, rect, pivot, ppm, overlay.params)

        if self.style.show_reach_ring:
            self._draw_reach_ring(painter, pivot, ppm, overlay.params)

        # Uncertainty cloud & confidence ellipse
        if overlay.confidence_ellipse is not None:
            self._draw_confidence_ellipse(painter, pivot, ppm, overlay.confidence_ellipse)
        if overlay.uncertainty_points_xy is not None and len(overlay.uncertainty_points_xy) > 0:
            self._draw_uncertainty_cloud(painter, pivot, ppm, overlay.uncertainty_points_xy)

        # Perturbed trail (MAGENTA)
        if overlay.perturbed_trail_xy2 is not None and len(overlay.perturbed_trail_xy2) >= 2:
            self._draw_polyline(
                painter,
                overlay.perturbed_trail_xy2,
                pivot,
                ppm,
                _qcolor("magenta", 150),
                1.8,
                Qt.PenStyle.SolidLine,
            )

        # Open-loop forecast path (GOLD dashed)
        if overlay.forecast_xy2 is not None and len(overlay.forecast_xy2) >= 2:
            self._draw_polyline(
                painter,
                overlay.forecast_xy2,
                pivot,
                ppm,
                _qcolor("gold", 220),
                2.2,
                Qt.PenStyle.DashLine,
            )
            tip = overlay.forecast_xy2[-1]
            tip_px = self.phys_to_px(float(tip[0]), float(tip[1]), pivot, ppm)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_qcolor("gold", 230))
            painter.drawEllipse(tip_px, 4.5, 4.5)

        # Primary history trail (GREEN or primary fading glow)
        if self.style.show_trail and overlay.primary_trail_chunks:
            trail_base = "green" if overlay.measured_state is not None else overlay.primary_color_key
            for pts, alpha in overlay.primary_trail_chunks:
                c = _qcolor(trail_base, int(round(alpha * 255)))
                self._draw_polyline(painter, pts, pivot, ppm, c, self.style.trail_width_px)

        # Perturbed / ensemble shadow pendulums (MAGENTA)
        if self.style.show_shadow and overlay.perturbed_states:
            n_ens = len(overlay.perturbed_states)
            alpha = 165 if n_ens <= 3 else max(22, int(200 / math.sqrt(n_ens)))
            for pstate in overlay.perturbed_states:
                self._draw_pendulum_arms(
                    painter,
                    pstate,
                    overlay.params,
                    pivot,
                    ppm,
                    rod_color=_qcolor("magenta", alpha),
                    bob_color=_qcolor("magenta", min(230, alpha + 30)),
                    rod_width=1.8 if n_ens <= 4 else 1.0,
                    bob_scale=0.68 if n_ens <= 4 else 0.36,
                    glow=False,
                )

        # Measured / physical reference pendulum (WHITE)
        if overlay.measured_state is not None:
            self._draw_pendulum_arms(
                painter,
                overlay.measured_state,
                overlay.params,
                pivot,
                ppm,
                rod_color=_qcolor("white", 235),
                bob_color=_qcolor("white", 245),
                rod_width=2.8,
                bob_scale=0.9,
                glow=False,
            )

        # Error vector (RED)
        if overlay.error_vector is not None:
            (ax, ay), (bx, by) = overlay.error_vector
            pa = self.phys_to_px(ax, ay, pivot, ppm)
            pb = self.phys_to_px(bx, by, pivot, ppm)
            pen = QPen(_qcolor("red", 230), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(pa, pb)
            painter.setBrush(_qcolor("red", 230))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(pb, 3.5, 3.5)

        # Pivot laboratory mount
        self._draw_pivot_mount(painter, pivot)

        # Primary pendulum (default CYAN estimate)
        self._draw_pendulum_arms(
            painter,
            overlay.primary_state,
            overlay.params,
            pivot,
            ppm,
            rod_color=_qcolor(overlay.primary_color_key, 240),
            bob_color=_qcolor(overlay.primary_color_key, 255),
            rod_width=self.style.rod_width_px,
            bob_scale=1.0,
            glow=True,
            hovered_bob=hovered_bob,
            dragging_bob=dragging_bob,
        )

        # Velocity vector for distal bob (optional)
        if self.style.show_velocity_vectors:
            self._draw_velocity_vector(painter, overlay.primary_state, overlay.params, pivot, ppm)

        # Angle arcs (theta1, theta2)
        if self.style.show_angles:
            self._draw_angle_guides(painter, overlay.primary_state, overlay.params, pivot, ppm)

        # Crisp scientific legend
        if self.style.show_legend:
            self._draw_legend(painter, rect, overlay)

        painter.restore()
        return pivot, ppm

    def _draw_grid(
        self,
        painter: QPainter,
        rect: QRectF,
        pivot: QPointF,
        ppm: float,
        params: PendulumParameters,
    ) -> None:
        # Adaptive metric grid spacing
        reach = params.L1 + params.L2
        step_m = 0.1 if reach <= 1.2 else (0.25 if reach <= 3.0 else 0.5)
        step_px = step_m * ppm
        if step_px < 14.0:
            step_m *= 2.0
            step_px *= 2.0

        minor_pen = QPen(_qcolor("border", 70), 1.0)
        axis_pen = QPen(_qcolor("border", 150), 1.2, Qt.PenStyle.DotLine)

        painter.setPen(minor_pen)
        # Vertical lines
        x = pivot.x()
        while x <= rect.right():
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            x += step_px
        x = pivot.x() - step_px
        while x >= rect.left():
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            x -= step_px

        # Horizontal lines
        y = pivot.y()
        while y <= rect.bottom():
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            y += step_px
        y = pivot.y() - step_px
        while y >= rect.top():
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            y -= step_px

        # Principal crosshair through pivot
        painter.setPen(axis_pen)
        painter.drawLine(QPointF(pivot.x(), rect.top()), QPointF(pivot.x(), rect.bottom()))
        painter.drawLine(QPointF(rect.left(), pivot.y()), QPointF(rect.right(), pivot.y()))

        # Subtle scale bar in bottom-left
        bar_m = step_m
        bar_px = bar_m * ppm
        bx = rect.left() + 18.0
        by = rect.bottom() - 18.0
        painter.setPen(QPen(_qcolor("text_secondary", 160), 1.5))
        painter.drawLine(QPointF(bx, by), QPointF(bx + bar_px, by))
        painter.drawLine(QPointF(bx, by - 4), QPointF(bx, by + 4))
        painter.drawLine(QPointF(bx + bar_px, by - 4), QPointF(bx + bar_px, by + 4))
        font = QFont("JetBrains Mono, Menlo, Consolas, monospace")
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(_qcolor("text_secondary", 190))
        painter.drawText(QPointF(bx, by - 8), f"{bar_m * 100:.0f} cm")

    def _draw_reach_ring(
        self, painter: QPainter, pivot: QPointF, ppm: float, params: PendulumParameters
    ) -> None:
        r_outer = (params.L1 + params.L2) * ppm
        r_inner = abs(params.L1 - params.L2) * ppm
        pen = QPen(_qcolor("border", 125), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(pivot, r_outer, r_outer)
        if r_inner > 6.0:
            painter.setPen(QPen(_qcolor("border", 80), 1.0, Qt.PenStyle.DotLine))
            painter.drawEllipse(pivot, r_inner, r_inner)

    def _draw_pivot_mount(self, painter: QPainter, pivot: QPointF) -> None:
        bar_pen = QPen(_qcolor("border", 255), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(bar_pen)
        painter.drawLine(QPointF(pivot.x() - 26, pivot.y()), QPointF(pivot.x() + 26, pivot.y()))
        painter.setBrush(_qcolor("elevated"))
        painter.setPen(QPen(_qcolor("white", 220), 2.0))
        painter.drawEllipse(pivot, 6.0, 6.0)
        painter.setBrush(_qcolor("cyan"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(pivot, 2.2, 2.2)

    def _draw_pendulum_arms(
        self,
        painter: QPainter,
        state: np.ndarray,
        params: PendulumParameters,
        pivot: QPointF,
        ppm: float,
        *,
        rod_color: QColor,
        bob_color: QColor,
        rod_width: float,
        bob_scale: float,
        glow: bool,
        hovered_bob: int | None = None,
        dragging_bob: int | None = None,
    ) -> None:
        (x1, y1), (x2, y2) = state_to_positions(state, params)
        p1 = self.phys_to_px(x1, y1, pivot, ppm)
        p2 = self.phys_to_px(x2, y2, pivot, ppm)

        # Rods
        pen = QPen(rod_color, rod_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(pivot, p1)
        painter.drawLine(p1, p2)

        # Mass-scaled bob radii
        base_r = self.style.bob_radius_px * bob_scale
        m_avg = max(1e-6, 0.5 * (params.m1 + params.m2))
        r1 = float(np.clip(base_r * (params.m1 / m_avg) ** 0.3, 4.0, 22.0))
        r2 = float(np.clip(base_r * (params.m2 / m_avg) ** 0.3, 4.0, 24.0))

        for bob_idx, (pt, rad) in enumerate(((p1, r1), (p2, r2)), start=1):
            if glow:
                grad = QRadialGradient(pt, rad * 2.8)
                gcol = QColor(bob_color)
                gcol.setAlpha(72)
                grad.setColorAt(0.0, gcol)
                gcol.setAlpha(0)
                grad.setColorAt(1.0, gcol)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(grad)
                painter.drawEllipse(pt, rad * 2.8, rad * 2.8)

            if dragging_bob == bob_idx or hovered_bob == bob_idx:
                ring_color = _qcolor("gold" if dragging_bob == bob_idx else "white", 230)
                painter.setPen(QPen(ring_color, 1.8))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(pt, rad + 6.0, rad + 6.0)

            painter.setBrush(_qcolor("surface") if bob_idx == 1 and glow else bob_color)
            painter.setPen(QPen(bob_color if bob_idx == 1 else _qcolor("white", 230), 2.2))
            painter.drawEllipse(pt, rad, rad)
            if bob_idx == 1 and glow:
                painter.setBrush(_qcolor("white", 230))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(pt, max(2.2, rad * 0.35), max(2.2, rad * 0.35))

    def _draw_polyline(
        self,
        painter: QPainter,
        pts_m: np.ndarray,
        pivot: QPointF,
        ppm: float,
        color: QColor,
        width: float,
        style: Qt.PenStyle = Qt.PenStyle.SolidLine,
    ) -> None:
        if pts_m.shape[0] < 2:
            return
        poly = QPolygonF(
            [self.phys_to_px(float(r[0]), float(r[1]), pivot, ppm) for r in pts_m]
        )
        pen = QPen(color, width, style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(poly)

    def _draw_uncertainty_cloud(
        self, painter: QPainter, pivot: QPointF, ppm: float, pts_m: np.ndarray
    ) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor("magenta", 145))
        for row in pts_m:
            if not (np.isfinite(row[0]) and np.isfinite(row[1])):
                continue
            pt = self.phys_to_px(float(row[0]), float(row[1]), pivot, ppm)
            painter.drawEllipse(pt, 2.6, 2.6)

    def _draw_confidence_ellipse(
        self, painter: QPainter, pivot: QPointF, ppm: float, ell: ConfidenceEllipse
    ) -> None:
        poly = QPolygonF(
            [self.phys_to_px(float(r[0]), float(r[1]), pivot, ppm) for r in ell.contour_xy]
        )
        painter.setPen(QPen(_qcolor("magenta", 170), 1.3, Qt.PenStyle.DashLine))
        painter.setBrush(_qcolor("magenta", 28))
        painter.drawPolygon(poly)

    def _draw_velocity_vector(
        self,
        painter: QPainter,
        state: np.ndarray,
        params: PendulumParameters,
        pivot: QPointF,
        ppm: float,
    ) -> None:
        th1, w1, th2, w2 = (float(v) for v in state)
        (x1, y1), (x2, y2) = state_to_positions(state, params)
        vx2 = params.L1 * w1 * math.cos(th1) + params.L2 * w2 * math.cos(th2)
        vy2 = params.L1 * w1 * math.sin(th1) + params.L2 * w2 * math.sin(th2)
        scale = 0.08
        p_start = self.phys_to_px(x2, y2, pivot, ppm)
        p_end = self.phys_to_px(x2 + vx2 * scale, y2 + vy2 * scale, pivot, ppm)
        painter.setPen(QPen(_qcolor("green", 220), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(p_start, p_end)

    def _draw_angle_guides(
        self,
        painter: QPainter,
        state: np.ndarray,
        params: PendulumParameters,
        pivot: QPointF,
        ppm: float,
    ) -> None:
        th1 = math.degrees(float(state[0]))
        th2 = math.degrees(float(state[2]))
        font = QFont("JetBrains Mono, Menlo, Consolas, monospace")
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(_qcolor("text_secondary", 210))
        painter.drawText(
            QPointF(pivot.x() + 14, pivot.y() + 18),
            f"θ1 {th1:+.1f}°   θ2 {th2:+.1f}°",
        )

    def _draw_legend(
        self, painter: QPainter, rect: QRectF, overlay: PendulumOverlayState
    ) -> None:
        entries: list[tuple[str, str]] = []
        if overlay.measured_state is not None:
            entries.append(("white", "MEASURED"))
        entries.append((overlay.primary_color_key, overlay.primary_label))
        if overlay.forecast_xy2 is not None and len(overlay.forecast_xy2) >= 2:
            entries.append(("gold", "FORECAST"))
        if (overlay.perturbed_states and len(overlay.perturbed_states) > 0) or (
            overlay.uncertainty_points_xy is not None and len(overlay.uncertainty_points_xy) > 0
        ):
            entries.append(("magenta", "PERTURBED"))
        if self.style.show_trail and overlay.primary_trail_chunks:
            entries.append(("green" if overlay.measured_state is not None else overlay.primary_color_key, "TRAIL"))
        if overlay.error_vector is not None:
            entries.append(("red", "ERROR"))

        if not entries:
            return
        font = QFont("JetBrains Mono, Menlo, Consolas, monospace")
        font.setPixelSize(10)
        painter.setFont(font)

        x = rect.left() + 14.0
        y = rect.top() + 14.0
        row_h = 16.0
        pad = 8.0
        w = 112.0
        h = len(entries) * row_h + pad * 2 - 2.0

        painter.setPen(QPen(_qcolor("border"), 1.0))
        painter.setBrush(_qcolor("surface", 215))
        painter.drawRoundedRect(QRectF(x, y, w, h), 6.0, 6.0)

        for idx, (ckey, label) in enumerate(entries):
            cy = y + pad + idx * row_h + 6.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_qcolor(ckey))
            painter.drawEllipse(QPointF(x + 12.0, cy), 3.6, 3.6)
            painter.setPen(_qcolor("text_secondary"))
            painter.drawText(QPointF(x + 22.0, cy + 3.5), label)
