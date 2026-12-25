"""Image preprocessing, blur estimation, and illumination diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameDiagnostics:
    """Per-frame image quality diagnostics."""

    blur_score: float
    brightness_mean: float
    contrast_std: float
    clipped_dark_frac: float
    clipped_bright_frac: float
    is_blurry: bool
    is_underexposed: bool
    is_overexposed: bool


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR (or already grayscale) image to single-channel uint8 gray."""
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def estimate_blur(image: np.ndarray) -> float:
    """Estimate image sharpness via variance of the Laplacian.

    Higher values indicate sharper edges; lower values indicate motion or
    defocus blur.
    """
    gray = to_grayscale(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def compute_brightness_contrast(image: np.ndarray) -> tuple[float, float]:
    """Return ``(mean_brightness, contrast_std)`` on grayscale luminance [0, 255]."""
    gray = to_grayscale(image)
    mean, std = cv2.meanStdDev(gray)
    return float(mean[0, 0]), float(std[0, 0])


def diagnose_frame(
    image: np.ndarray,
    *,
    blur_threshold: float = 100.0,
    dark_threshold: float = 35.0,
    bright_threshold: float = 220.0,
) -> FrameDiagnostics:
    """Compute blur, brightness, contrast, and clipping diagnostics."""
    gray = to_grayscale(image)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_arr, std_arr = cv2.meanStdDev(gray)
    brightness_mean = float(mean_arr[0, 0])
    contrast_std = float(std_arr[0, 0])
    total = float(gray.size) if gray.size > 0 else 1.0
    clipped_dark_frac = float(np.count_nonzero(gray <= 5)) / total
    clipped_bright_frac = float(np.count_nonzero(gray >= 250)) / total

    return FrameDiagnostics(
        blur_score=blur_score,
        brightness_mean=brightness_mean,
        contrast_std=contrast_std,
        clipped_dark_frac=clipped_dark_frac,
        clipped_bright_frac=clipped_bright_frac,
        is_blurry=blur_score < blur_threshold,
        is_underexposed=brightness_mean < dark_threshold,
        is_overexposed=brightness_mean > bright_threshold,
    )


def apply_clahe(
    image: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply contrast-limited adaptive histogram equalization (CLAHE).

    For BGR images, CLAHE is applied strictly to the luminance (L) channel in
    CIE LAB color space so marker hue is preserved.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def resize_frame(
    image: np.ndarray,
    *,
    max_width: int | None = None,
    max_height: int | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, float]:
    """Resize image preserving aspect ratio.

    Returns ``(resized_image, scale_factor)`` where
    ``new_coord = old_coord * scale_factor``.
    """
    h, w = image.shape[:2]
    factor = 1.0
    if scale is not None:
        if scale <= 0:
            raise ValueError(f"scale must be > 0, got {scale}")
        factor = float(scale)
    else:
        candidates: list[float] = [1.0]
        if max_width is not None and w > max_width:
            candidates.append(float(max_width) / float(w))
        if max_height is not None and h > max_height:
            candidates.append(float(max_height) / float(h))
        factor = min(candidates)

    if abs(factor - 1.0) < 1e-6:
        return image, 1.0

    new_w = max(1, int(round(w * factor)))
    new_h = max(1, int(round(h * factor)))
    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    return resized, factor


def preprocess_frame(
    image: np.ndarray,
    *,
    use_clahe: bool = False,
    clahe_clip_limit: float = 2.0,
    gaussian_ksize: int = 0,
    max_width: int | None = None,
    max_height: int | None = None,
) -> tuple[np.ndarray, float]:
    """Apply optional resize, CLAHE, and Gaussian denoising.

    Returns ``(processed_image, scale_factor)``.
    """
    out, scale = resize_frame(image, max_width=max_width, max_height=max_height)
    if use_clahe:
        out = apply_clahe(out, clip_limit=clahe_clip_limit)
    if gaussian_ksize and gaussian_ksize >= 3:
        k = gaussian_ksize if gaussian_ksize % 2 == 1 else gaussian_ksize + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out, scale
