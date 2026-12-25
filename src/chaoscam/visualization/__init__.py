"""Pure-data scientific visualization helpers for ChaosCam."""

from chaoscam.visualization.camera_overlay import CameraOverlayRenderer
from chaoscam.visualization.heatmap import build_chaos_lut, create_chaos_image_item
from chaoscam.visualization.pendulum_renderer import PendulumRenderStyle, PendulumRenderer
from chaoscam.visualization.phase_plots import (
    PhasePlotFactory,
    configure_pyqtgraph,
    style_plot_item,
)
from chaoscam.visualization.trajectory import TrailSegment, TrajectoryTrail
from chaoscam.visualization.uncertainty_cloud import (
    ConfidenceEllipse,
    compute_confidence_ellipse,
    compute_ensemble_spread,
)

__all__ = [
    "CameraOverlayRenderer",
    "ConfidenceEllipse",
    "PendulumRenderStyle",
    "PendulumRenderer",
    "PhasePlotFactory",
    "TrailSegment",
    "TrajectoryTrail",
    "build_chaos_lut",
    "compute_confidence_ellipse",
    "compute_ensemble_spread",
    "configure_pyqtgraph",
    "create_chaos_image_item",
    "style_plot_item",
]
