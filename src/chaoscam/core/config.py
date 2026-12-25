"""Application configuration and scientific dark-theme palette tokens."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PALETTE: dict[str, str] = {
    "background": "#05070B",
    "surface": "#0B1018",
    "elevated": "#121A26",
    "border": "#233042",
    "cyan": "#00E5FF",
    "white": "#F0F6FC",
    "gold": "#F8C555",
    "magenta": "#F472B6",
    "green": "#30D99A",
    "red": "#FF5364",
    "text_secondary": "#91A1B5",
}


@dataclass
class AppConfig:
    """Persistent ChaosCam settings."""

    data_dir: str = str(Path.home() / ".chaoscam")
    default_camera_index: int = 0
    target_fps: float = 60.0
    frame_buffer_size: int = 32
    default_solver: str = "DOP853"
    default_horizon_s: float = 2.0
    default_tolerance_mm: float = 10.0
    plot_refresh_hz: float = 30.0
    marker_colors_bgr: dict[str, tuple[int, int, int]] = field(
        default_factory=lambda: {
            "P0": (255, 100, 30),   # Blue
            "P1": (60, 220, 80),    # Green
            "P2": (50, 60, 245),    # Red
        }
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def ensure_dirs(self) -> Path:
        root = Path(self.data_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "experiments").mkdir(exist_ok=True)
        (root / "exports").mkdir(exist_ok=True)
        (root / "cache").mkdir(exist_ok=True)
        return root


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path else Path.home() / ".chaoscam" / "config.json"
    if not cfg_path.exists():
        return AppConfig()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    colors = {k: tuple(v) for k, v in data.get("marker_colors_bgr", {}).items()}
    return AppConfig(
        data_dir=data.get("data_dir", str(Path.home() / ".chaoscam")),
        default_camera_index=int(data.get("default_camera_index", 0)),
        target_fps=float(data.get("target_fps", 60.0)),
        frame_buffer_size=int(data.get("frame_buffer_size", 32)),
        default_solver=str(data.get("default_solver", "DOP853")),
        default_horizon_s=float(data.get("default_horizon_s", 2.0)),
        default_tolerance_mm=float(data.get("default_tolerance_mm", 10.0)),
        plot_refresh_hz=float(data.get("plot_refresh_hz", 30.0)),
        marker_colors_bgr=colors or AppConfig().marker_colors_bgr,
        extra=dict(data.get("extra", {})),
    )


def save_config(cfg: AppConfig, path: str | Path | None = None) -> Path:
    cfg_path = Path(path) if path else Path(cfg.data_dir) / "config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return cfg_path
