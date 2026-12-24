"""Core spatial smoothing, sharpening, edge detection, and FFT filtering helpers."""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np


def load_image(path: Union[str, Path], grayscale: bool = False) -> np.ndarray:
    """Load an image from disk after validating that the file exists."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(image_path), flag)
    if image is None:
        raise ValueError(f"Failed to decode image file: {image_path}")
    return image


def _ensure_odd_positive(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1 or value % 2 == 0:
        raise ValueError(f"{name} must be an odd positive integer (>= 1).")


def _ensure_grayscale(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def box_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply normalized box averaging blur."""
    if kernel_size < 1:
        raise ValueError("kernel_size must be >= 1.")
    return cv2.blur(image, (kernel_size, kernel_size))


def weighted_average_filter(image: np.ndarray) -> np.ndarray:
    """Apply a 3x3 binomial weighted averaging kernel."""
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    return cv2.filter2D(image, -1, kernel)


def gaussian_blur(image: np.ndarray, kernel_size: int = 5, sigma: float = 0.0) -> np.ndarray:
    """Apply isotropic Gaussian smoothing."""
    _ensure_odd_positive(kernel_size, "kernel_size")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def median_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply non-linear median filtering for impulse noise suppression."""
    _ensure_odd_positive(kernel_size, "kernel_size")
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral smoothing."""
    if diameter < 1:
        raise ValueError("diameter must be >= 1.")
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


def sharpen_laplacian(image: np.ndarray) -> np.ndarray:
    """Sharpen an image with a 3x3 Laplacian high-pass convolution kernel."""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def unsharp_mask(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
    amount: float = 1.5,
) -> np.ndarray:
    """Enhance fine details using unsharp masking: (1 + amount) * src - amount * blur."""
    _ensure_odd_positive(kernel_size, "kernel_size")
    if amount < 0:
        raise ValueError("amount must be non-negative.")
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def laplacian_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Compute second-order Laplacian edge magnitudes."""
    _ensure_odd_positive(ksize, "ksize")
    gray = _ensure_grayscale(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
    return np.uint8(np.clip(np.absolute(lap), 0, 255))


def sobel_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Compute combined Sobel gradient magnitude edge map."""
    _ensure_odd_positive(ksize, "ksize")
    gray = _ensure_grayscale(image)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    return np.uint8(np.clip(magnitude / max(magnitude.max(), 1e-6) * 255.0, 0, 255))


def scharr_edges(image: np.ndarray) -> np.ndarray:
    """Compute combined Scharr gradient magnitude edge map for higher rotational accuracy."""
    gray = _ensure_grayscale(image)
    grad_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    grad_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    return np.uint8(np.clip(magnitude / max(magnitude.max(), 1e-6) * 255.0, 0, 255))


def canny_edges(image: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Compute Canny edges using automatic median-based hysteresis thresholds."""
    if not 0.0 < sigma < 1.0:
        raise ValueError("sigma must be strictly between 0 and 1.")
    gray = _ensure_grayscale(image)
    median_val = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * median_val))
    upper = int(min(255, (1.0 + sigma) * median_val))
    return cv2.Canny(gray, lower, upper)


def high_pass_frequency_filter(image: np.ndarray, radius: int = 30) -> np.ndarray:
    """Apply an ideal high-pass filter in the 2D FFT frequency domain."""
    if radius < 1:
        raise ValueError("radius must be >= 1.")
    gray = _ensure_grayscale(image)
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2

    dft = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    y, x = np.ogrid[:rows, :cols]
    mask = ((x - ccol) ** 2 + (y - crow) ** 2) > (radius * radius)
    filtered = np.fft.ifft2(np.fft.ifftshift(dft * mask))
    magnitude = np.abs(filtered)
    norm = magnitude / max(float(magnitude.max()), 1e-6) * 255.0
    return np.uint8(np.clip(norm, 0, 255))


def pencil_sketch(
    image: np.ndarray,
    sigma_s: float = 60.0,
    sigma_r: float = 0.05,
    shade_factor: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate grayscale and color pencil sketch renders using domain transform filtering."""
    smoothed = cv2.GaussianBlur(image, (5, 5), 0)
    return cv2.pencilSketch(
        smoothed,
        sigma_s=sigma_s,
        sigma_r=sigma_r,
        shade_factor=shade_factor,
    )
