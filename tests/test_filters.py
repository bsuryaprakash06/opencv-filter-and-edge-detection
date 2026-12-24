"""Unit tests for basic and advanced image filtering and edge detection."""

from pathlib import Path

import numpy as np
import pytest

from src.cli import main as cli_main
from src.filters import (
    bilateral_filter,
    box_blur,
    canny_edges,
    gaussian_blur,
    high_pass_frequency_filter,
    laplacian_edges,
    load_image,
    median_blur,
    pencil_sketch,
    scharr_edges,
    sharpen_laplacian,
    sobel_edges,
    unsharp_mask,
    weighted_average_filter,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = REPO_ROOT / "Chandler6000.jpg"


@pytest.fixture
def sample_img() -> np.ndarray:
    img = load_image(SAMPLE_IMAGE, grayscale=False)
    return img[::2, ::2].copy()


def test_load_missing_image_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")


def test_smoothing_filters_preserve_shape(sample_img):
    for out in (
        box_blur(sample_img, kernel_size=5),
        weighted_average_filter(sample_img),
        gaussian_blur(sample_img, kernel_size=5),
        median_blur(sample_img, kernel_size=5),
        bilateral_filter(sample_img),
    ):
        assert out.shape == sample_img.shape
        assert out.dtype == np.uint8


def test_sharpening_and_unsharp_mask(sample_img):
    sharp = sharpen_laplacian(sample_img)
    unsharp = unsharp_mask(sample_img, kernel_size=5, sigma=1.0, amount=1.5)
    assert sharp.shape == sample_img.shape
    assert unsharp.shape == sample_img.shape
    with pytest.raises(ValueError, match="non-negative"):
        unsharp_mask(sample_img, amount=-0.5)


def test_edge_detectors_return_2d_uint8(sample_img):
    for edge_map in (
        laplacian_edges(sample_img),
        sobel_edges(sample_img),
        scharr_edges(sample_img),
        canny_edges(sample_img),
        high_pass_frequency_filter(sample_img, radius=20),
    ):
        assert edge_map.shape == sample_img.shape[:2]
        assert edge_map.dtype == np.uint8
        assert int(edge_map.max()) > 0


def test_validation_errors(sample_img):
    with pytest.raises(ValueError, match="odd positive"):
        gaussian_blur(sample_img, kernel_size=4)
    with pytest.raises(ValueError, match="sigma"):
        canny_edges(sample_img, sigma=1.2)
    with pytest.raises(ValueError, match="radius"):
        high_pass_frequency_filter(sample_img, radius=0)


def test_pencil_sketch_returns_bw_and_color(sample_img):
    bw, color = pencil_sketch(sample_img)
    assert bw.shape == sample_img.shape[:2]
    assert color.shape == sample_img.shape


def test_cli_generates_selected_outputs(tmp_path: Path):
    for op in ("bilateral", "unsharp", "sobel", "scharr", "canny", "fft-highpass"):
        exit_code = cli_main(["--input", str(SAMPLE_IMAGE), "--op", op, "--output-dir", str(tmp_path)])
        assert exit_code == 0
        assert (tmp_path / f"Chandler6000_{op}.png").is_file()
