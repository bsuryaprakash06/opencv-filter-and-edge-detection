# Image Filtering and Edge Detection with OpenCV

A Python project and Jupyter Notebook demonstrating basic and advanced spatial image filtering, sharpening, edge detection, frequency-domain filtering, and pencil sketch rendering on `Chandler6000.jpg` using OpenCV.

## Techniques

- Mean filtering with a custom 5x5 kernel and `cv2.blur`
- Weighted and Gaussian smoothing
- Median filtering for impulse-noise reduction
- Laplacian sharpening and second-derivative edge detection
- Pencil sketch rendering with `cv2.pencilSketch`

## Advanced Techniques

In addition to the core filters above, `src/filters.py` and the updated notebook (`Implementation-of-filter-OpenCV.ipynb`) include:

| Technique | Function | Implementation | Purpose |
| :--- | :--- | :--- | :--- |
| **Bilateral Filtering** | `bilateral_filter` | `cv2.bilateralFilter` | Edge-preserving smoothing across flat regions |
| **Unsharp Masking** | `unsharp_mask` | `cv2.GaussianBlur` + `cv2.addWeighted` | Adaptive high-frequency detail sharpening |
| **Sobel Edge Magnitude** | `sobel_edges` | `cv2.Sobel` (X/Y gradient norm) | First-order directional edge detection |
| **Scharr Edge Magnitude** | `scharr_edges` | `cv2.Scharr` (X/Y gradient norm) | Higher rotational accuracy than 3x3 Sobel |
| **Auto-Canny Edges** | `canny_edges` | Median-based `cv2.Canny` | Adaptive hysteresis thresholding without manual tuning |
| **2D FFT High-Pass Filter** | `high_pass_frequency_filter` | `np.fft.fft2` / `ifft2` | Frequency-domain edge and detail isolation |

## Requirements

Use Python 3 and set up a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Project Structure

```text
opencv-filter-and-edge-detection/
├── src/
│   ├── __init__.py
│   ├── filters.py                           # Basic & advanced spatial/FFT filtering helpers
│   └── cli.py                               # Command-line runner for all filter operations
├── tests/
│   ├── __init__.py
│   └── test_filters.py                      # Unit tests covering filters, edge maps, and CLI
├── Chandler6000.jpg                         # Sample portrait image
├── Implementation-of-filter-OpenCV.ipynb    # Notebook with basic & advanced techniques + outputs
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```

## Run

Run all filtering and edge detection operations via the CLI:

```bash
python -m src.cli --input Chandler6000.jpg --op all --output-dir output
```

Run a single advanced operation:

```bash
python -m src.cli --input Chandler6000.jpg --op bilateral --output-dir output
python -m src.cli --input Chandler6000.jpg --op fft-highpass --output-dir output
```

Or launch the notebook from the repository root and run its cells in order:

```bash
jupyter notebook Implementation-of-filter-OpenCV.ipynb
```

## Running Tests

```bash
python -m pytest -v
```

## References

- Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
- Bradski, G., & Kaehler, A. (2008). *Learning OpenCV: Computer Vision with the OpenCV Library*. O'Reilly Media.
- [OpenCV image filtering documentation](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
- [OpenCV pencil sketch API](https://docs.opencv.org/4.x/df/dac/group__photo__render.html)
- [OpenCV Laplacian operator](https://docs.opencv.org/4.x/d5/d0f/tutorial_py_gradients.html)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
