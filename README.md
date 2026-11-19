# Image Filtering and Edge Detection with OpenCV

## Objective
The objective of this project is to implement and evaluate fundamental spatial domain filtering and edge detection techniques on digital images using OpenCV and Python. The experiment demonstrates both manual kernel convolution and built-in OpenCV functions across image smoothing (averaging, weighted averaging, Gaussian, and median filtering), image sharpening, second-order derivative edge detection (Laplacian operator), and non-photorealistic edge rendering (pencil sketch effect) applied to a sample portrait image (`Chandler6000.jpg`).

## Algorithm / Approach
The implementation is structured into three primary image processing stages:

1. **Spatial Domain Convolution and Smoothing (Low-Pass Filtering)**
   - **Manual 2D Convolution:** Convolves the image with a normalized $5 \times 5$ uniform kernel using `cv2.filter2D` with identical weights ($1/25$) to compute local neighborhood averages.
   - **Normalized Box Filter (`cv2.blur`):** Implements an averaging filter with a $30 \times 30$ kernel that replaces each pixel with the mean intensity of its surrounding window.
   - **Weighted Averaging Filter:** Uses a custom $3 \times 3$ kernel with binomial-like coefficients (`[[1, 2, 1], [2, 4, 2], [1, 2, 1]] / 16`), giving maximum weight to the center pixel and diminishing weights to peripheral pixels.
   - **Gaussian Blur (`cv2.GaussianBlur`):** Applies a 2D Gaussian distribution kernel ($29 \times 29$, $\sigma=0$) to achieve isotropic smoothing without harsh edge transitions.
   - **Median Blur (`cv2.medianBlur`):** Replaces each pixel with the median value in a neighborhood of aperture size 19, an effective non-linear method for removing impulse noise while preserving sharp boundaries.

2. **Sharpening and Edge Detection (High-Pass Filtering)**
   - **Laplacian Sharpening Kernel:** Applies a manual $3 \times 3$ high-pass spatial filter (`[[0, -1, 0], [-1, 5, -1], [0, -1, 0]]`) via `cv2.filter2D`. This kernel subtracts second derivatives from the central pixel, boosting high-frequency boundary transitions and textural contrast.
   - **Laplacian Edge Operator (`cv2.Laplacian`):** Computes the second-order derivative $\nabla^2 f = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2}$ on a grayscale converted image using 64-bit floating point precision (`cv2.CV_64F`). The absolute magnitude is computed via `np.absolute` and cast to 8-bit unsigned integer format (`np.uint8`) to capture zero-crossing edge structures.

3. **Non-Photorealistic Rendering**
   - **Pencil Sketch Filter (`cv2.pencilSketch`):** Pre-smooths the image with a $5 \times 5$ Gaussian kernel and applies edge-preserving domain transform filtering (`sigma_s=60`, `sigma_r=0.05`, `shade_factor=0.04`) to generate a stylized grayscale pencil drawing emphasizing prominent outlines and contours.

## Results
The experiment executes across the sample portrait image (`Chandler6000.jpg`) and displays comparison figures using Matplotlib:

- **2D Convolution & Averaging Blur:** The $5 \times 5$ uniform convolution introduces mild softening of facial features, while the $30 \times 30$ box filter yields pronounced, uniform defocus blurring across the subject and background.
- **Weighted Averaging vs. Gaussian Blur:** The custom $3 \times 3$ weighted kernel produces subtle smoothing that maintains facial structure, whereas the $29 \times 29$ Gaussian filter delivers smooth, natural skin tone blending with low-pass frequency attenuation.
- **Median Filter:** Using a kernel size of 19 produces a distinct posterized, painterly appearance; local color variance is flattened while sharp silhouette edges and boundary outlines remain intact.
- **Laplacian Sharpening:** The manual $3 \times 3$ Laplacian kernel accentuates fine details, hair strands, and facial contours, yielding higher perceived local contrast.
- **Laplacian Operator:** When applied to the grayscale portrait, the second-order operator outputs an edge map against a dark background, highlighting significant intensity gradients along facial boundaries, eyes, and garment contours.
- **Pencil Sketch Effect:** The resulting output renders a clean, black-and-white artistic sketch capturing dominant edge geometry and tone shading without photographic noise.

## References
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
- Bradski, G., & Kaehler, A. (2008). *Learning OpenCV: Computer Vision with the OpenCV Library*. O'Reilly Media.
- OpenCV Documentation: [Image Filtering (`imgproc` module)](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
- OpenCV Documentation: [Laplacian Operator](https://docs.opencv.org/4.x/d5/d0f/tutorial_py_gradients.html)
- OpenCV Documentation: [Non-Photorealistic Rendering (`photo` module)](https://docs.opencv.org/4.x/df/da0/group__photo__clone.html)
