"""Interactive draggable double-pendulum canvas with live physics overlays."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.visualization.pendulum_renderer import (
    PendulumOverlayState,
    PendulumRenderer,
    PendulumRenderStyle,
    state_to_positions,
)
from chaoscam.visualization.trajectory import TrajectoryTrail
from chaoscam.visualization.uncertainty_cloud import ConfidenceEllipse


class PendulumCanvas(QWidget):
    """High-DPI interactive QPainter double-pendulum canvas.

    Supports direct mouse dragging of bob ``m1`` or ``m2``, emitting
    ``stateDragged(np.ndarray)`` with the new ``[theta1, 0, theta2, 0]`` state.
    Also renders measured (white), estimate (cyan), open-loop forecast (gold),
    perturbed/ensemble shadows (magenta), uncertainty clouds, and history trails.
    """

    stateDragged = Signal(object)  # emits np.ndarray shape (4,)
    dragFinished = Signal(object)

    def __init__(
        self,
        params: PendulumParameters | None = None,
        state: np.ndarray | None = None,
        *,
        style: PendulumRenderStyle | None = None,
        interactive: bool = True,
        primary_color_key: str = "cyan",
        primary_label: str = "ESTIMATE",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(280, 260)
        self.setMouseTracking(True)

        self._params = params or PendulumParameters()
        self._state = (
            np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
            if state is None
            else np.asarray(state, dtype=np.float64).reshape(4).copy()
        )
        self._renderer = PendulumRenderer(style or PendulumRenderStyle())
        self._interactive = interactive
        self._primary_color_key = primary_color_key
        self._primary_label = primary_label

        self._trail = TrajectoryTrail(maxlen=360)
        self._measured_state: np.ndarray | None = None
        self._perturbed_states: list[np.ndarray] = []
        self._perturbed_trail = TrajectoryTrail(maxlen=360)
        self._forecast_xy2: np.ndarray | None = None
        self._uncertainty_points_xy: np.ndarray | None = None
        self._confidence_ellipse: ConfidenceEllipse | None = None
        self._error_vector: tuple[tuple[float, float], tuple[float, float]] | None = None

        self._last_pivot = QPointF(150.0, 150.0)
        self._last_ppm = 240.0
        self._hovered_bob: int | None = None
        self._dragging_bob: int | None = None

    # ---- properties & configuration ----

    @property
    def params(self) -> PendulumParameters:
        return self._params

    def set_params(self, params: PendulumParameters) -> None:
        self._params = params
        self.update()

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    def set_state(self, state: np.ndarray, *, record_trail: bool = True) -> None:
        arr = np.asarray(state, dtype=np.float64).reshape(4)
        self._state = arr.copy()
        if record_trail:
            _, (x2, y2) = state_to_positions(arr, self._params)
            self._trail.append(x2, y2)
        self.update()

    def set_primary_style(self, color_key: str, label: str) -> None:
        self._primary_color_key = color_key
        self._primary_label = label
        self.update()

    def set_measured_state(self, state: np.ndarray | None) -> None:
        self._measured_state = None if state is None else np.asarray(state, dtype=np.float64).reshape(4).copy()
        self.update()

    def set_perturbed_states(
        self, states: Sequence[np.ndarray] | None, *, record_trail: bool = False
    ) -> None:
        if states is None or len(states) == 0:
            self._perturbed_states = []
        else:
            self._perturbed_states = [np.asarray(s, dtype=np.float64).reshape(4).copy() for s in states]
            if record_trail and len(self._perturbed_states) >= 1:
                _, (px2, py2) = state_to_positions(self._perturbed_states[0], self._params)
                self._perturbed_trail.append(px2, py2)
        self.update()

    def set_forecast_xy2(self, xy2: np.ndarray | None) -> None:
        self._forecast_xy2 = None if xy2 is None else np.asarray(xy2, dtype=np.float64)
        self.update()

    def set_uncertainty_cloud(
        self,
        points_xy: np.ndarray | None,
        ellipse: ConfidenceEllipse | None = None,
    ) -> None:
        self._uncertainty_points_xy = None if points_xy is None else np.asarray(points_xy, dtype=np.float64)
        self._confidence_ellipse = ellipse
        self.update()

    def set_error_vector(
        self, vec: tuple[tuple[float, float], tuple[float, float]] | None
    ) -> None:
        self._error_vector = vec
        self.update()

    def clear_trails(self) -> None:
        self._trail.clear()
        self._perturbed_trail.clear()
        self.update()

    def set_show_trail(self, enabled: bool) -> None:
        self._renderer.style.show_trail = enabled
        self.update()

    def set_show_velocity(self, enabled: bool) -> None:
        self._renderer.style.show_velocity_vectors = enabled
        self.update()

    def set_show_shadow(self, enabled: bool) -> None:
        self._renderer.style.show_shadow = enabled
        self.update()

    def set_trail_length(self, length: int) -> None:
        self._trail.set_maxlen(max(20, int(length)))
        self._perturbed_trail.set_maxlen(max(20, int(length)))

    # ---- painting ----

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        overlay = PendulumOverlayState(
            params=self._params,
            primary_state=self._state,
            primary_color_key=self._primary_color_key,
            primary_label=self._primary_label,
            measured_state=self._measured_state,
            perturbed_states=self._perturbed_states,
            forecast_xy2=self._forecast_xy2,
            perturbed_trail_xy2=self._perturbed_trail.as_array()
            if len(self._perturbed_trail) >= 2
            else None,
            primary_trail_chunks=self._trail.build_segments(bins=28),
            uncertainty_points_xy=self._uncertainty_points_xy,
            confidence_ellipse=self._confidence_ellipse,
            error_vector=self._error_vector,
        )
        self._last_pivot, self._last_ppm = self._renderer.render(
            painter,
            QRectF(self.rect()),
            overlay,
            hovered_bob=self._hovered_bob,
            dragging_bob=self._dragging_bob,
        )
        painter.end()

    # ---- mouse dragging ----

    def _hit_test_bob(self, pos: QPointF) -> int | None:
        (x1, y1), (x2, y2) = state_to_positions(self._state, self._params)
        p1 = PendulumRenderer.phys_to_px(x1, y1, self._last_pivot, self._last_ppm)
        p2 = PendulumRenderer.phys_to_px(x2, y2, self._last_pivot, self._last_ppm)
        d2 = math.hypot(pos.x() - p2.x(), pos.y() - p2.y())
        d1 = math.hypot(pos.x() - p1.x(), pos.y() - p1.y())
        if d2 <= 24.0:
            return 2
        if d1 <= 24.0:
            return 1
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._interactive and event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test_bob(event.position())
            if hit is not None:
                self._dragging_bob = hit
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._interactive:
            return super().mouseMoveEvent(event)
        pos = event.position()
        if self._dragging_bob is not None:
            xm, ym = PendulumRenderer.px_to_phys(pos, self._last_pivot, self._last_ppm)
            if self._dragging_bob == 1:
                theta1 = math.atan2(xm, -ym)
                self._state = np.array([theta1, 0.0, self._state[2], 0.0], dtype=np.float64)
            else:
                (x1, y1), _ = state_to_positions(self._state, self._params)
                dx = xm - x1
                dy = ym - y1
                theta2 = math.atan2(dx, -dy)
                self._state = np.array([self._state[0], 0.0, theta2, 0.0], dtype=np.float64)
            self._trail.clear()
            self._perturbed_trail.clear()
            self.stateDragged.emit(self._state.copy())
            self.update()
            event.accept()
            return

        hit = self._hit_test_bob(pos)
        if hit != self._hovered_bob:
            self._hovered_bob = hit
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if hit is not None else Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_bob is not None and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_bob = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._hovered_bob else Qt.CursorShape.ArrowCursor)
            self.dragFinished.emit(self._state.copy())
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def drag_bob_to_physical(self, bob_index: int, x_m: float, y_m: float) -> np.ndarray:
        """Programmatic helper matching interactive bob dragging (useful in tests)."""
        if bob_index == 1:
            th1 = math.atan2(x_m, -y_m)
            self._state = np.array([th1, 0.0, self._state[2], 0.0], dtype=np.float64)
        else:
            (x1, y1), _ = state_to_positions(self._state, self._params)
            th2 = math.atan2(x_m - x1, -(y_m - y1))
            self._state = np.array([self._state[0], 0.0, th2, 0.0], dtype=np.float64)
        self._trail.clear()
        self.stateDragged.emit(self._state.copy())
        self.update()
        return self._state.copy()
