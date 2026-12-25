"""HSV color segmentation with hue wrap-around support and patch calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from chaoscam.contracts import MarkerID


@dataclass(frozen=True)
class HSVColorRange:
    """OpenCV HSV threshold range (H in [0, 179], S and V in [0, 255]).

    When ``lower[0] > upper[0]``, the hue interval wraps around the 179 -> 0
    boundary (used for red markers), selecting pixels with
    ``H >= lower[0] OR H <= upper[0]``.
    """

    lower: tuple[int, int, int]
    upper: tuple[int, int, int]
    name: str = ""

    def __post_init__(self) -> None:
        for idx, (lo, hi, limit) in enumerate(
            ((self.lower[0], self.upper[0], 179), (self.lower[1], self.upper[1], 255), (self.lower[2], self.upper[2], 255))
        ):
            if not (0 <= lo <= limit and 0 <= hi <= limit):
                raise ValueError(
                    f"HSV channel {idx} out of range [0, {limit}]: lower={self.lower}, upper={self.upper}"
                )

    @property
    def wraps_hue(self) -> bool:
        """True if the hue range crosses the 179 -> 0 seam."""
        return self.lower[0] > self.upper[0]

    def mask(self, hsv_image: np.ndarray) -> np.ndarray:
        """Compute binary uint8 mask (0 or 255) on an HSV image."""
        if not self.wraps_hue:
            return cv2.inRange(
                hsv_image,
                np.array(self.lower, dtype=np.uint8),
                np.array(self.upper, dtype=np.uint8),
            )
        lo1 = np.array((self.lower[0], self.lower[1], self.lower[2]), dtype=np.uint8)
        hi1 = np.array((179, self.upper[1], self.upper[2]), dtype=np.uint8)
        lo2 = np.array((0, self.lower[1], self.lower[2]), dtype=np.uint8)
        hi2 = np.array((self.upper[0], self.upper[1], self.upper[2]), dtype=np.uint8)
        return cv2.bitwise_or(cv2.inRange(hsv_image, lo1, hi1), cv2.inRange(hsv_image, lo2, hi2))

    def contains_hsv(self, h: float, s: float, v: float) -> bool:
        """Check whether a single HSV sample falls inside this range."""
        if not (self.lower[1] <= s <= self.upper[1] and self.lower[2] <= v <= self.upper[2]):
            return False
        h_mod = h % 180.0
        if self.wraps_hue:
            return h_mod >= self.lower[0] or h_mod <= self.upper[0]
        return self.lower[0] <= h_mod <= self.upper[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": list(self.lower),
            "upper": list(self.upper),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HSVColorRange:
        return cls(
            lower=tuple(int(x) for x in data["lower"]),  # type: ignore[arg-type]
            upper=tuple(int(x) for x in data["upper"]),  # type: ignore[arg-type]
            name=str(data.get("name", "")),
        )


DEFAULT_MARKER_COLOR_RANGES: dict[MarkerID, HSVColorRange] = {
    MarkerID.P0: HSVColorRange(lower=(95, 80, 60), upper=(135, 255, 255), name="blue"),
    MarkerID.P1: HSVColorRange(lower=(35, 70, 50), upper=(85, 255, 255), name="green"),
    # Red wraps around H=0/179 in OpenCV HSV.
    MarkerID.P2: HSVColorRange(lower=(168, 80, 60), upper=(12, 255, 255), name="red"),
}


def default_color_ranges() -> dict[MarkerID, HSVColorRange]:
    """Return a mutable copy of the default P0=blue, P1=green, P2=red HSV ranges."""
    return dict(DEFAULT_MARKER_COLOR_RANGES)


def segment_hsv(
    bgr_image: np.ndarray,
    color_range: HSVColorRange,
    *,
    morph_open_ksize: int = 3,
    morph_close_ksize: int = 5,
    hsv_image: np.ndarray | None = None,
) -> np.ndarray:
    """Segment a BGR image using an ``HSVColorRange`` and morphological cleanup.

    Handles hue wrap-around transparently for red markers.
    """
    hsv = hsv_image if hsv_image is not None else cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = color_range.mask(hsv)

    if morph_open_ksize and morph_open_ksize >= 2:
        k = morph_open_ksize if morph_open_ksize % 2 == 1 else morph_open_ksize + 1
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    if morph_close_ksize and morph_close_ksize >= 2:
        k = morph_close_ksize if morph_close_ksize % 2 == 1 else morph_close_ksize + 1
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    return mask


def _circular_hue_bounds(hues: np.ndarray, margin: int) -> tuple[int, int]:
    """Compute wrap-aware ``(h_low, h_high)`` in OpenCV hue units [0, 179]."""
    angles = hues.astype(np.float64) * (2.0 * np.pi / 180.0)
    mean_angle = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
    # Signed angular offsets relative to circular mean in (-pi, pi]
    deltas = np.angle(np.exp(1j * (angles - mean_angle)))
    delta_h = deltas * (180.0 / (2.0 * np.pi))

    lo_off = float(np.percentile(delta_h, 5)) - float(margin)
    hi_off = float(np.percentile(delta_h, 95)) + float(margin)
    mean_h = (mean_angle * 180.0 / (2.0 * np.pi)) % 180.0

    # Clamp total span to < 180 so the interval remains meaningful.
    if hi_off - lo_off >= 170.0:
        return 0, 179

    h_low = int(round((mean_h + lo_off) % 180.0)) % 180
    h_high = int(round((mean_h + hi_off) % 180.0)) % 180
    return h_low, h_high


def estimate_color_range_from_patch(
    bgr_image: np.ndarray,
    cx: float,
    cy: float,
    radius: int = 6,
    *,
    h_margin: int = 12,
    s_margin: int = 60,
    v_margin: int = 60,
    min_s: int = 40,
    min_v: int = 40,
    name: str = "calibrated",
) -> HSVColorRange:
    """Estimate a wrap-aware HSV color range from a circular click patch.

    Uses circular statistics for hue so red patches straddling ``H=179/0``
    produce a valid wrap-around ``HSVColorRange`` automatically.
    """
    h_img, w_img = bgr_image.shape[:2]
    r = max(1, int(radius))
    icx = int(round(float(cx)))
    icy = int(round(float(cy)))

    x0 = max(0, icx - r)
    x1 = min(w_img, icx + r + 1)
    y0 = max(0, icy - r)
    y1 = min(h_img, icy + r + 1)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Patch center ({cx}, {cy}) is outside image bounds ({w_img}x{h_img})")

    patch_bgr = bgr_image[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    circle_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r ** 2)
    if not np.any(circle_mask):
        circle_mask = np.ones(patch_bgr.shape[:2], dtype=bool)

    patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    samples = patch_hsv[circle_mask]
    hues = samples[:, 0]
    sats = samples[:, 1].astype(np.float64)
    vals = samples[:, 2].astype(np.float64)

    # Filter out nearly achromatic pixels when estimating hue if colored pixels exist.
    chromatic = (sats >= 25.0) & (vals >= 25.0)
    hues_for_stats = hues[chromatic] if np.any(chromatic) else hues

    h_low, h_high = _circular_hue_bounds(hues_for_stats, h_margin)
    s_low = int(np.clip(np.floor(np.percentile(sats, 10) - s_margin), min_s, 255))
    s_high = int(np.clip(np.ceil(np.percentile(sats, 90) + s_margin), s_low, 255))
    v_low = int(np.clip(np.floor(np.percentile(vals, 10) - v_margin), min_v, 255))
    v_high = int(np.clip(np.ceil(np.percentile(vals, 90) + v_margin), v_low, 255))

    return HSVColorRange(
        lower=(h_low, s_low, v_low),
        upper=(h_high, s_high, v_high),
        name=name,
    )
