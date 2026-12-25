"""Scientific dark colormap LUT builder and PyQtGraph heatmap helper."""

from __future__ import annotations

import numpy as np


# Dark laboratory inferno/viridis-inspired stops: deep obsidian -> indigo -> teal -> cyan -> gold -> rose
_CHAOS_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (5, 7, 11)),       # #05070B background
    (0.18, (18, 26, 56)),     # deep blue-slate (regular/periodic)
    (0.38, (14, 96, 128)),    # laboratory teal
    (0.56, (0, 200, 224)),    # cyan transition zone
    (0.75, (248, 197, 85)),   # gold high-divergence ridge
    (0.90, (244, 114, 182)),  # magenta strong chaos
    (1.00, (255, 83, 100)),   # red extreme FTLE / fast flip
]


def build_chaos_lut(num_colors: int = 256, *, palette: str = "chaos_lab") -> np.ndarray:
    """Build an ``(num_colors, 4)`` uint8 RGBA lookup table for chaos heatmaps."""
    n = max(16, int(num_colors))
    if palette == "viridis_dark":
        stops = [
            (0.00, (5, 7, 11)),
            (0.25, (38, 42, 102)),
            (0.50, (22, 128, 136)),
            (0.75, (48, 217, 154)),
            (1.00, (248, 197, 85)),
        ]
    elif palette == "inferno_lab":
        stops = [
            (0.00, (5, 7, 11)),
            (0.25, (58, 18, 72)),
            (0.50, (158, 44, 102)),
            (0.75, (248, 152, 68)),
            (1.00, (240, 246, 252)),
        ]
    else:
        stops = _CHAOS_STOPS

    xs = np.array([s[0] for s in stops], dtype=np.float64)
    rs = np.array([s[1][0] for s in stops], dtype=np.float64)
    gs = np.array([s[1][1] for s in stops], dtype=np.float64)
    bs = np.array([s[1][2] for s in stops], dtype=np.float64)

    grid = np.linspace(0.0, 1.0, n)
    lut = np.empty((n, 4), dtype=np.uint8)
    lut[:, 0] = np.clip(np.round(np.interp(grid, xs, rs)), 0, 255).astype(np.uint8)
    lut[:, 1] = np.clip(np.round(np.interp(grid, xs, gs)), 0, 255).astype(np.uint8)
    lut[:, 2] = np.clip(np.round(np.interp(grid, xs, bs)), 0, 255).astype(np.uint8)
    lut[:, 3] = 255
    return lut


def map_values_to_rgba(
    field: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    palette: str = "chaos_lab",
) -> np.ndarray:
    """Convert a 2D scalar array to an ``(H, W, 4)`` uint8 RGBA image."""
    arr = np.asarray(field, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros((*arr.shape, 4), dtype=np.uint8)
    lo = float(np.min(finite)) if vmin is None else float(vmin)
    hi = float(np.max(finite)) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1e-12
    norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    lut = build_chaos_lut(256, palette=palette)
    idx = np.clip(np.round(norm * 255).astype(np.int32), 0, 255)
    return lut[idx]


def create_chaos_image_item(
    field: np.ndarray | None = None,
    *,
    bounds: tuple[float, float, float, float] = (-np.pi, -np.pi, 2 * np.pi, 2 * np.pi),
    palette: str = "chaos_lab",
):
    """Create a configured ``pyqtgraph.ImageItem`` with the ChaosCam LUT."""
    import pyqtgraph as pg

    item = pg.ImageItem(axisOrder="row-major")
    if field is not None:
        rgba = map_values_to_rgba(np.asarray(field, dtype=np.float64), palette=palette)
        item.setImage(rgba, autoLevels=False)
    x, y, w, h = bounds
    item.setRect(x, y, w, h)
    return item
