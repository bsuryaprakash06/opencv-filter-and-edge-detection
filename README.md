# Image Filtering and Edge Detection with OpenCV

A Jupyter Notebook demonstrating spatial image filtering, sharpening, Laplacian edge detection, and the pencil sketch effect on `Chandler6000.jpg` using Python and OpenCV.

## Techniques

- Mean filtering with a custom 5x5 kernel and `cv2.blur`
- Weighted and Gaussian smoothing
- Median filtering for impulse-noise reduction
- Laplacian sharpening and second-derivative edge detection
- Pencil sketch rendering with `cv2.pencilSketch`

## Requirements

Use Python 3 and install the notebook dependencies. The pencil sketch operation is provided by OpenCV's contrib modules:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install opencv-contrib-python numpy matplotlib notebook
```

## Run

From the repository root, launch the notebook and run its cells in order:

```bash
jupyter notebook Implementation-of-filter-OpenCV.ipynb
```

The notebook reads `Chandler6000.jpg` from the repository root and displays intermediate and final comparisons. Run it from that directory so the relative image path resolves.

## Repository contents

```text
.
├── Chandler6000.jpg
├── Implementation-of-filter-OpenCV.ipynb
├── LICENSE
└── README.md
```

## References

- [OpenCV image filtering documentation](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
- [OpenCV pencil sketch API](https://docs.opencv.org/4.x/df/dac/group__photo__render.html)

## License

See [LICENSE](LICENSE) for the terms applicable to this repository.
