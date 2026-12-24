"""Command-line runner for OpenCV image filtering and edge detection."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2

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

OPERATIONS = (
    "box",
    "weighted",
    "gaussian",
    "median",
    "bilateral",
    "sharpen",
    "unsharp",
    "laplacian",
    "sobel",
    "scharr",
    "canny",
    "fft-highpass",
    "sketch",
    "all",
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the filter and edge detection CLI."""
    parser = argparse.ArgumentParser(
        description="Apply basic and advanced OpenCV image filters and edge detectors."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("Chandler6000.jpg"),
        help="Path to the input image (default: Chandler6000.jpg).",
    )
    parser.add_argument(
        "--op",
        choices=OPERATIONS,
        default="all",
        help="Filter or edge detection operation to apply (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where filtered images are written (default: output).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run selected filter/edge-detection operation(s) and save output images."""
    parser = build_parser()
    args = parser.parse_args(argv)

    image = load_image(args.input, grayscale=False)
    stem = args.input.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = OPERATIONS[:-1] if args.op == "all" else (args.op,)
    for op in selected:
        if op == "box":
            out = box_blur(image, kernel_size=15)
        elif op == "weighted":
            out = weighted_average_filter(image)
        elif op == "gaussian":
            out = gaussian_blur(image, kernel_size=15)
        elif op == "median":
            out = median_blur(image, kernel_size=9)
        elif op == "bilateral":
            out = bilateral_filter(image)
        elif op == "sharpen":
            out = sharpen_laplacian(image)
        elif op == "unsharp":
            out = unsharp_mask(image)
        elif op == "laplacian":
            out = laplacian_edges(image)
        elif op == "sobel":
            out = sobel_edges(image)
        elif op == "scharr":
            out = scharr_edges(image)
        elif op == "canny":
            out = canny_edges(image)
        elif op == "fft-highpass":
            out = high_pass_frequency_filter(image, radius=30)
        elif op == "sketch":
            out, _ = pencil_sketch(image)
        else:
            continue
        cv2.imwrite(str(args.output_dir / f"{stem}_{op}.png"), out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
