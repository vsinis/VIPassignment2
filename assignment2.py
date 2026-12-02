import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import cv2
    from pathlib import Path
    import time

    return Path, cv2, mo, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Assignment 2: Filtering and edge detection

    Group members (name, KU username):

    - Christian Ainis (bwp179)
    - Valerio Siniscalco (tdz504)
    - Pavel Dohnal (gbd830)
    - Lennart Moritz Reh (rqj141)

    Library routines used, with their parameters, are listed in each section.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Setup: images

    `mandrill.jpg` and `peppers.jpg` from Absalon are in the `images/` folder.
    A simple synthetic image, such as a black square on a white background,
    helps to check the implementation.
    """)


@app.cell
def _(Path, cv2, np):
    IMAGE_DIR = Path(__file__).parent / "images"
    FIGURE_DIR = Path(__file__).parent / "figures"  # the report figures are saved here
    FIGURE_DIR.mkdir(exist_ok=True)


    def load_gray(name):
        """Load an image from images/ as a float grayscale array in [0, 1]."""
        path = IMAGE_DIR / name
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"{path} not found; see the Setup section.")
        return img.astype(np.float64) / 255.0

    mandrill_img = load_gray("mandrill.jpg")
    print(mandrill_img.shape)
    return FIGURE_DIR, mandrill_img


@app.cell
def _(np):
    # Create synthetic image
    _PADDING = 25
    synth_img = np.full((255, 255), 0.80, dtype=np.float32)
    synth_img[_PADDING:-_PADDING, _PADDING:-_PADDING] = 0.20
    synth_img
    return (synth_img,)


@app.cell
def _(mandrill_img, np, plt, synth_img):
    def show(*images, titles=None, dpi=None):
        fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4), dpi=dpi)
        axes = np.atleast_1d(axes)
        for i, (ax, im) in enumerate(zip(axes, images)):
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            ax.set_title(titles[i] if titles else "")
            # ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        return fig


    def show_grid(rows, titles=None, row_labels=None, title=None, dpi=None, fontsize=14):
        """Like show(), but several rows of images in one figure; columns line up so each column can be compared.
        fontsize sets the column titles; row labels are 2 pt and the figure title 6 pt larger."""
        fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(4 * len(rows[0]), 4 * len(rows)), dpi=dpi, squeeze=False)
        for r, row in enumerate(rows): # one row of the figure per list of images
            for c, im in enumerate(row): # one column per image in that row
                axes[r, c].imshow(im, cmap="gray", vmin=0, vmax=1)
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
            if row_labels:
                axes[r, 0].set_ylabel(row_labels[r], fontsize=fontsize + 2) # label each row on its first image
        if titles:
            for c, t in enumerate(titles):
                axes[0, c].set_title(t, pad=12, fontsize=fontsize) # column titles only on the top row, with some space above the image
        if title:
            fig.suptitle(title, fontsize=fontsize + 6) # name of the whole figure
        fig.tight_layout(h_pad=3, rect=(0, 0, 1, 0.96)) # h_pad: space between the rows; rect: leave room below the figure title
        return fig

    show(mandrill_img, synth_img)
    return (show_grid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 0. 1D Gaussian and its derivatives

    Plot the 1D Gaussian and its first and second derivatives, and check the
    truncation at about ±3.0σ, ±3.4σ and ±3.8σ.
    """)


@app.cell
def _(FIGURE_DIR, np, plt):
    # Gaussian with sigma = 1 (unnormalised, peak = 1), adapted from the first VIP assignment; every other sigma gives
    # the same curve stretched in x, so truncation at k*sigma behaves the same for all sigma.
    def gauss(x):
        return np.exp(-x**2 / 2)

    def gauss_d1(x): # first derivative; reuses gauss(x) since the exponential term stays the same
        return -x * gauss(x)

    def gauss_d2(x): # second derivative
        return (x**2 - 1) * gauss(x)

    CUTOFFS = [3.0, 3.4, 3.8]  # truncation points in units of sigma

    # 500 evenly spaced x values between -7 and 7 (x is measured in units of sigma)
    _x = np.linspace(-7, 7, 500)

    _fig, _ax = plt.subplots(figsize=(9, 5))
    _ax.plot(_x, gauss(_x), label=r"$g(x) = e^{-x^2/2}$")
    _ax.plot(_x, gauss_d1(_x), label=r"$g'(x) = -x\,e^{-x^2/2}$")
    _ax.plot(_x, gauss_d2(_x), label=r"$g''(x) = (x^2-1)\,e^{-x^2/2}$")

    # dashed lines at the truncation points +-k*sigma
    for _k, _c in zip(CUTOFFS, ["C3", "C4", "C5"]):
        _ax.axvline(_k, ls="--", lw=1, color=_c, label=rf"$\pm{_k}\sigma$")
        _ax.axvline(-_k, ls="--", lw=1, color=_c)

    _ax.axhline(0, color="black", linewidth=0.5)  # x-axis line for orientation
    _ax.set_xlabel(r"$x / \sigma$  (distance from the centre in units of $\sigma$)")
    _ax.set_ylabel(r"function value ($\sigma = 1$, unnormalized)")
    _ax.set_title(r"1D Gaussian $g$ and its derivatives $g'$, $g''$ with truncation points ($\sigma = 1$)")
    _ax.legend()
    _ax.grid(alpha=0.2)
    _fig.savefig(FIGURE_DIR / "truncation.png", dpi=200, bbox_inches="tight")
    _fig
    return CUTOFFS, gauss, gauss_d1, gauss_d2


@app.cell
def _(CUTOFFS, gauss, gauss_d1, gauss_d2, mo, np):
    # How much is left at each cut-off, relative to each function's peak? (in %)
    _peaks = {"g": 1.0, "g'": np.exp(-0.5), "g''": 1.0}  # max |g|, |g'|, |g''| (at x = 0, 1, 0)
    _funcs = {"g": gauss, "g'": gauss_d1, "g''": gauss_d2}

    _rows = []
    for _k in CUTOFFS:
        _row = {"cutoff": f"{_k}σ"}
        for _name, _func in _funcs.items():
            _row[_name] = round(100 * abs(_func(_k)) / _peaks[_name], 2)
        _rows.append(_row)

    mo.ui.table(_rows, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Verifying the truncation limits ($\pm 3.0\sigma$, $\pm 3.4\sigma$, $\pm 3.8\sigma$)

    The Gaussian $g(x) = e^{-x^2/(2\sigma^2)}$ is never equal to zero for any real number of x. This means that a mathematically exact filter would need an infinitely large kernel. Since this is in practice computationally not feasible, the remaining small values on the horizontal asymptotes of the Gaussian get cut off because they are too small to have a significant impact on the result. In general a wider kernel is more accurate but simultaneously more computationally expensive, since the kernel length grows with the cut-off. Rather than a fixed number of pixels, the cut-off is therefore defined in multiples of $\sigma$ (e.g. $\pm 3\sigma$), so it scales with the width of the curve. Given that every $\sigma$ produces the same curve stretched along x, i.e. $g_\sigma(x) = g_1(x/\sigma)$, plotting $\sigma = 1$ against $x/\sigma$ is enough to check the truncation for all $\sigma$.

    For the Gaussian, $\pm 3\sigma$ is sufficient, however its derivatives require wider cut-offs, as the plot and the table highlight. The first and second derivatives, $g'(x) = -x\,e^{-x^2/2}$ and $g''(x) = (x^2 - 1)\,e^{-x^2/2}$ (for $\sigma = 1$), are the Gaussian multiplied by a polynomial. This means for larger $|x|$ values the exponential shrinks fast, but the polynomial grows with $|x|$. Looking at the figure both the first and second order derivatives decay more slowly relative to their own peak, so they have heavier tails at the horizontal asymptotes. At $x = 3\sigma$, $g$ has dropped to 1.11 % of its peak, while $g'$ ($3 \cdot e^{-4.5}$, relative to its peak of 0.61) and $g''$ ($8 \cdot e^{-4.5}$) still retain 5.49 % and 8.89 %, so the higher the derivative, the stronger the polynomial factor and the further out the cut-off has to be.

    At the recommended cut-offs all the three curves have dropped to a similar level of about 1-2% of their peak, with $g$ at 1.11 % ($3\sigma$), $g'$ at 1.73 % ($3.4\sigma$) and $g''$ at 0.98 % ($3.8\sigma$). The three values at the respective $\sigma$ therefore follow the same accuracy criterion, with the cut-off placed further out for the derivatives because their tails decay more slowly. Truncating the derivatives too early would reduce the gradient response and make the Laplacian kernel no longer sum to zero, so flat image regions would give a non-zero response.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Gaussian filtering

    Show the result for σ = 1, 2, 4, 8 pixels and explain what can be seen.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Libraries and routines used in Task 1**

    - **Own implementation (NumPy for array operations only):** `gaussian_kernel_1d` samples $e^{-x^2/(2\sigma^2)}$, truncates it at $r = \lceil 3\sigma \rceil$ and normalizes it to sum to 1. `gaussian_filter_2d` applies it separably (rows, then columns) with zero padding (`np.pad`). `gaussian_kernel_2d` + `convolve_2d` do the same as a direct 2D convolution. All Task 1 result images come from `gaussian_filter_2d`.
    - **OpenCV, only as a reference check:** `cv2.GaussianBlur(img, ksize=(2r+1, 2r+1), sigmaX=σ, borderType=cv2.BORDER_CONSTANT)` (`sigmaY` defaults to `sigmaX`), i.e. filter sizes 7, 13, 25, 49 for σ = 1, 2, 4, 8, with zero padding like ours.
    - **Input and display:** images are loaded with `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` and scaled to $[0, 1]$; shown with matplotlib `imshow(cmap="gray", vmin=0, vmax=1)`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Gaussian filtering: separable 1D convolution with zero padding
    """)
    return


@app.cell
def _(np):
    SIGMAS = [1, 2, 4, 8] # the sigmas (in pixels) used throughout task 1 & 2

    def smoothing(signal, weights):
        padding = len(weights) // 2 # the radius for the kernel
        padded = np.pad(signal, padding) # zero-padding left and right in line with the radius of the kernel
        weights = np.array(weights)
        smooth_signal = np.zeros(len(signal)) # zero signal which will be adjusted afterwards
        for i in range(len(signal)): # looping through each entry in the signal
            smooth_signal[i] = np.sum(padded[i : i + len(weights)] * weights) # the sum of the padded entries at position i to i + len(weights) times the np.array(weights)
        return smooth_signal # return the smooth_signal

    def gaussian_kernel_1d(sigma):
        radius = int(np.ceil(3*sigma)) #truncate at ±3σ, which covers ~99.7% of the Gaussian
        x = np.arange(-radius, radius + 1) # integer offsets from the centre: length 2r+1
        kernel = np.exp(-x**2 / (2 * sigma**2)) # sample g(x) = exp(-x²/2σ²); prefactor skipped since it cancels
        return kernel / sum(kernel) # normalize so weights sum to 1; keeps mean brightness unchanged

    # separable 2D Gaussian filter: one 1D convolution along the rows, then one along the columns
    def gaussian_filter_2d(image, sigma):
        kernel_1d = gaussian_kernel_1d(sigma) # one 1D kernel suffices since G(x,y) = g(x)·g(y)
        temporary = np.empty(image.shape , dtype=float) #holds the row-blurred image
        out_img = np.empty(image.shape , dtype=float) # holds the final result
        for row in range(image.shape[0]): # pass 1, blur along x
            temporary[row] = smoothing(image[row], kernel_1d) # 1D convolution of one row
        for column in range(image.shape[1]): #pass 2, blur along y (needs pass 1 complete)
            out_img[:, column] = smoothing(temporary[:, column], kernel_1d) # 1D convolution of one column
        return out_img  # equals full 2D Gaussian convolution at 2(2r+1) instead of (2r+1)² ops per pixel

    return SIGMAS, gaussian_filter_2d, gaussian_kernel_1d


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Gaussian filtering: direct 2D convolution with zero padding
    """)
    return


@app.cell
def _(gaussian_kernel_1d, np):
    #creating a 2d kernel through the outer product of the 1d kernel of gaussian_kernel_1d, computed element by element
    def gaussian_kernel_2d(sigma):
        k_1d = gaussian_kernel_1d(sigma) #creating a 1D filter, calling from the cell above
        size_2d = len(k_1d) #size of the kernel dimensions
        kernel_2d = np.zeros((size_2d, size_2d)) # creating a empyt 2d kernel which will be filled later
        for i in range(size_2d): # row index of the 2D kernel (vertical offset)
            for j in range(size_2d):# column index of the 2D kernel (horizontal offset)
                kernel_2d[i,j] = k_1d[i] * k_1d[j] # G(x,y) = g(x)·g(y)
        return kernel_2d # no normalizing because the 1d kernel is already normalize so weights sum to 1 so does it for a 2d

    # strictly speaking this computes a correlation, since the kernel is not flipped; this equals convolution here
    # because the Gaussian kernel is symmetric (flipping it gives the same kernel)
    def convolve_2d(image, kernel):
        out_image = np.zeros((image.shape)) # float output, same size as the input
        kernel2d_radius = kernel.shape[0] // 2 # radius r, since the kernel is (2r+1)×(2r+1)
        k = kernel.shape[0]  # side length of the kernel, 2r+1
        tmp_image = np.pad(image, kernel2d_radius) # zero padding of r pixels on all four sides
        for i in range(image.shape[0]): #looping through every row of the original image
            for j in range(image.shape[1]): #looping through every column of the original image
                out_image[i, j] = np.sum(tmp_image[i : i + k, j : j + k] * kernel) # k×k patch centred on pixel (i, j), element-wise product with the kernel, then summed
        return out_image # direct 2D convolution, (2r+1)² multiplications per pixel

    return convolve_2d, gaussian_kernel_2d


@app.cell
def _(
    SIGMAS,
    convolve_2d,
    cv2,
    gaussian_filter_2d,
    gaussian_kernel_1d,
    gaussian_kernel_2d,
    mandrill_img,
    mo,
    np,
    time,
):
    # comparison of our separable 1D implementation (gaussian_filter_2d), our direct 2D convolution (convolve_2d)
    # and OpenCV's cv2.GaussianBlur set up to mimic ours (same kernel size, zero padding): number of multiplications, time and accuracy
    comparison_rows = [] # one row per sigma, shown as a table at the end

    for _s in SIGMAS: # loop through the different sigmas
        _size = len(gaussian_kernel_1d(_s)) # kernel length 2r+1, the same for all three methods

        _start = time.perf_counter() # start the clock
        _result_1d = gaussian_filter_2d(mandrill_img, _s) # separable: blur the rows first, then the columns
        _time_1d = time.perf_counter() - _start # elapsed time in seconds

        _start = time.perf_counter()
        _result_2d = convolve_2d(mandrill_img, gaussian_kernel_2d(_s)) # direct: the full (2r+1)×(2r+1) kernel at every pixel
        _time_2d = time.perf_counter() - _start

        _start = time.perf_counter()
        _result_cv = cv2.GaussianBlur(mandrill_img, ksize=(_size, _size), sigmaX=_s, borderType=cv2.BORDER_CONSTANT) # zero padding, like ours
        _time_cv = time.perf_counter() - _start

        comparison_rows.append({
            "σ": _s,
            "kernel": f"{_size}×{_size}",
            "mult. per pixel 1D": 2 * _size, # two passes with 2r+1 weights each
            "mult. per pixel 2D": _size**2, # every weight of the 2D kernel
            "time 1D (ms)": round(_time_1d * 1000, 3),
            "time 2D (ms)": round(_time_2d * 1000, 3),
            "time OpenCV (ms)": round(_time_cv * 1000, 4),
            "max |1D − 2D|": f"{np.abs(_result_1d - _result_2d).max():.2e}", # accuracy: separable vs direct
            "max |1D − OpenCV|": f"{np.abs(_result_1d - _result_cv).max():.2e}", # accuracy: ours vs OpenCV
        })

    mo.ui.table(comparison_rows, selection=None)
    return


@app.cell
def _(
    FIGURE_DIR,
    SIGMAS,
    gaussian_filter_2d,
    gaussian_kernel_1d,
    mandrill_img,
    show_grid,
    synth_img,
):
    # Task 1 result: Gaussian filtering for σ = 1, 2, 4, 8 on the mandrill (top row) and the synthetic square (bottom row)
    # the comparison above shows that the separable 1D, the direct 2D and cv2.GaussianBlur give the same output (differences ~1e-16),
    # so we only show one of them: our separable filter (gaussian_filter_2d), since it is our own implementation and needs the fewest operations
    # the squares sharp step edges make it easy to see how the blur widens an edge as σ grows
    _filtered_images = [mandrill_img] # start with the original image, then add one blurred image per sigma
    _synth_images = [synth_img] # same for the synthetic square
    _filtered_titles = ["original"]

    for _sigma in SIGMAS: # loop through the different sigmas
        _kernel_size = len(gaussian_kernel_1d(_sigma)) # kernel length 2r+1; only used for the plot title
        _filtered_images.append(gaussian_filter_2d(mandrill_img, _sigma)) # apply our separable Gaussian filter to the mandrill
        _synth_images.append(gaussian_filter_2d(synth_img, _sigma)) # and to the synthetic square, with the same sigma
        _filtered_titles.append(f"σ = {_sigma}, kernel {_kernel_size}×{_kernel_size}") # label with sigma and the kernel size

    # the report figure has no title, since the caption gives it
    _report_fig = show_grid([_filtered_images, _synth_images], titles=_filtered_titles, row_labels=["mandrill", "synthetic square"], fontsize=16)
    _report_fig.savefig(FIGURE_DIR / "task1_gaussian.png", dpi=150, bbox_inches="tight")

    show_grid([_filtered_images, _synth_images], titles=_filtered_titles, row_labels=["mandrill", "synthetic square"],
              title="Task 1: Gaussian filtering with our separable filter", dpi=72, fontsize=16)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:** The more the value of $\sigma$ increases, the more details disappear. Looking at the mandrill picture (top row), the fine and distinct fur texture is mostly gone by $\sigma = 1$–$2$. At a sigma value of 4, the ridges on the cheeks become indistinct, and at a sigma value of 8, only the basic and most remarkable shapes remain visible, mainly the eyes, the nose, and the bright cheeks. This blurring is expected, because each pixel becomes a weighted average of its neighbouring pixels out to about $3\sigma$, so anything much smaller than that neighbourhood gets averaged out and therefore loses its distinct shape. On the bottom row of the figure the synthetic square shows the same effect on one clean edge. The sharp jump from lighter to darker pixels becomes a gradual ramp that widens with $\sigma$, and the corners round off.

    Because the kernel weights add up to 1, flat areas keep their brightness. Each pixel is replaced by a true weighted average of its neighbours, so a flat area retains its exact brightness. Smoothing only redistributes intensity, so it never adds to or removes it. However, the exception is the image border, where a dark frame appears and grows with $\sigma$. This effect is caused by the zero padding. Near the edge, part of the kernel lands on black pixels outside the image and pulls the average down, to roughly half along a straight edge and a quarter in the corners. It's easiest to see on the light background of the square. Mirroring the image at the border instead of padding with zeros would avoid this effect. We decided to keep the zero padding to highlight this border effect of the Gaussian filtering.

    In general, the Gaussian filtering works as a low-pass filter, which means that it keeps the coarse, slowly changing structures and removes fine detail and noise. Within that, $\sigma$ determines which size of structure survives. Details fade out gradually, from smallest to largest, and no new details appear along the way. That is the main reason the Gaussian is considered the standard choice for smoothing. However, using the Gaussian filtering has a cost, which is a trade-off. More smoothing removes more noise and fine texture, but it also blurs edges and merges structures that lie close together. As no single $\sigma$ suits every structure, the next tasks are to compute the gradient magnitude and the Laplacian with Gaussian kernels at $\sigma = 1, 2, 4$ and $8$. This allows us to compare how edges and blobs respond at each scale.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Gradient magnitude with Gaussian derivatives

    Use σ = 1, 2, 4, 8 pixels and explain what can be seen and how the results differ.
    """)


@app.cell
def _(np):
    from scipy import ndimage

    def gradient_magnitude(image, sigma):
        image = image.astype(float)
        radius = int(np.ceil(3.4 * sigma))  # cut off at ±3.4σ, as the assignment gives for g'
        # order is (y, x): 1 means first derivative of the Gaussian along that axis, 0 means plain smoothing
        Lx = ndimage.gaussian_filter(image, sigma, order=(0, 1), mode="mirror", radius=radius)
        Ly = ndimage.gaussian_filter(image, sigma, order=(1, 0), mode="mirror", radius=radius)
        return np.sqrt(Lx**2 + Ly**2)  # length of the gradient vector at each pixel

    return (gradient_magnitude,)


@app.cell
def _(FIGURE_DIR, SIGMAS, gradient_magnitude, mandrill_img, plt, synth_img):
    # gradient magnitude for each sigma: mandrill in the top row, synthetic square in the bottom row
    # each image is divided by its own maximum for display; the true maximum is printed and shown in the title
    _fig, _axes = plt.subplots(2, len(SIGMAS), figsize=(4 * len(SIGMAS), 8.6))
    for _row, (_name, _img) in enumerate([("mandrill", mandrill_img), ("synthetic square", synth_img)]):
        for _col, _sigma in enumerate(SIGMAS):
            _mag = gradient_magnitude(_img, _sigma)
            print(f"{_name}, sigma {_sigma}: max {_mag.max():.4f}")
            _ax = _axes[_row, _col]
            _ax.imshow(_mag / _mag.max(), cmap="gray", vmin=0, vmax=1)
            _ax.set_title(f"σ = {_sigma}, max = {_mag.max():.3f}", fontsize=16)
            _ax.set_xticks([])
            _ax.set_yticks([])
        _axes[_row, 0].set_ylabel(_name, fontsize=18)
    _fig.tight_layout()
    _fig.savefig(FIGURE_DIR / "gradient.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:** The gradient magnitude $\sqrt{L_x^2 + L_y^2}$ was computed with `scipy.ndimage.gaussian_filter`, using `order=(0, 1)` for $L_x$ and `order=(1, 0)` for $L_y$, kernels truncated at $\pm 3.4\sigma$ and mirrored borders (`mode="mirror"`). Each image in the figure is divided by its own maximum, given in its title.

    On the mandrill, $\sigma = 1$ responds mostly to fur and whiskers, while at $\sigma = 8$ mainly the contours of the facial features remain, because details that are thin compared with $\sigma$ are averaged away. On the square, the response is a ring along the edge that widens with $\sigma$, with rounder corners. Its maximum roughly halves each time $\sigma$ doubles (0.218, 0.117, 0.059, 0.030), since smoothing spreads the same brightness jump over a longer distance. The choice of $\sigma$ is a trade-off: small values locate fine edges precisely but respond to texture, and large values keep the main shapes but lose detail and precision.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Laplacian-Gaussian filtering
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We define a function that creates explicit kernels that contain values of 2D Laplacian of a Gaussian. We parametrize the truncation to establish an appropriate kernel size based on sigma.

    The following calculation of the second degree derivative of the Gaussian is used:

    $$
    \operatorname{LoG}_\sigma(x,y)=
    \frac{x^2+y^2-2\sigma^2}{2\pi\sigma^6}
    \exp\left(-\frac{x^2+y^2}{2\sigma^2}\right)
    $$
    """)


@app.cell
def _(np):
    def offsets(sigma, truncate):
        half = int(np.ceil(truncate * sigma))
        ax = np.arange(-half, half + 1, dtype=np.float64)
        return np.meshgrid(ax, ax)          # x, y in pixels

    def log_kernel(sigma, truncate=3.8):
        x, y = offsets(sigma, truncate)
        r2 = x**2 + y**2
        k = (r2 - 2 * sigma**2) / (2 * np.pi * sigma**6) * np.exp(-r2 / (2 * sigma**2))
        k -= k.mean()                                    # sums to 0
        return (k * sigma**2).astype(np.float32)         # scale-normalized


    return log_kernel, offsets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To check whether we succeeded with saving the values of a laplacian inside a kernel, we plot values along one of dimensions for different sigmas (luckily, the dimensions share exactly the same parametrization). What we are looking for is:

    - **Shape:** a negative dip at the center, surrounded by a positive ring (an inverted "Mexican hat").
    - **Zero crossings** at about ±√2·σ pixels (≈ ±1.4, ±2.8, ±5.7, ±11.3), where the curve passes through zero.
    - **Tails:** the curve flattens to about 0 at the ends of the kernel. This confirms that the 3.8σ truncation cuts off only negligible values.
    - **Scaling with σ:** the shape is the same for every σ, but stretched in x. The kernel for σ = 8 is 8 times wider than for σ = 1, and its center dip is shallower (≈ −1/(πσ²) with our σ² normalization).
    - **Discretization:** for σ = 1 the kernel has only 9 samples, so the curve is coarse.
    """)
    return


@app.cell
def _(SIGMAS, log_kernel, np, plt):
    _fig, _axes = plt.subplots(1, 4, figsize=(14, 3))
    for _ax, _s in zip(_axes, SIGMAS):
        _k = log_kernel(_s)
        _c = _k.shape[0] // 2
        _ax.plot(np.arange(-_c, _c + 1), _k[_c, :])
        _ax.axhline(0, color="gray", lw=0.5)
        _ax.set_title(f"σ = {_s}")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To apply the LoG filter, we make use of cv2's filter2D function:
    """)
    return


@app.cell
def _(
    FIGURE_DIR,
    SIGMAS,
    cv2,
    log_kernel,
    mandrill_img,
    np,
    show_grid,
    synth_img,
):
    def to_display_float(x, scale):
        return np.clip(0.5 + 0.5 * x / scale, 0, 1)

    def apply_log(img, sigma, border=cv2.BORDER_REFLECT_101):
        return cv2.filter2D(img.astype(np.float32), cv2.CV_32F,
                            log_kernel(sigma), borderType=border)

    log_results = {s: apply_log(mandrill_img, s) for s in SIGMAS}
    log_results_synth = {s: apply_log(synth_img, s) for s in SIGMAS}

    _scale_m = np.percentile(np.abs(np.stack(list(log_results.values()))), 99.5)
    _scale_s = max(np.abs(v).max() for v in log_results_synth.values())
    _titles = [f"σ = {s}, kernel {log_kernel(s).shape[0]}×{log_kernel(s).shape[0]}" for s in SIGMAS]
    _rows = [[to_display_float(log_results[s], _scale_m) for s in SIGMAS],
             [to_display_float(log_results_synth[s], _scale_s) for s in SIGMAS]]

    _fig = show_grid(_rows, titles=_titles, row_labels=["mandrill", "synthetic square"], fontsize=16)
    _fig.savefig(FIGURE_DIR / "task3_log.png", dpi=150, bbox_inches="tight")
    _fig
    return log_results, log_results_synth, to_display_float


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:** The LoG is implemented as an explicit kernel (truncated at ±3.8σ, zero mean, multiplied by σ² for scale normalisation) and applied with `cv2.filter2D` using `BORDER_REFLECT_101`. Since the responses are signed, they are displayed as $0.5 + 0.5\,x/s$ with a fixed scale $s$, so mid-grey means zero response, bright means positive and dark means negative.

    *Synthetic square.* Each edge produces a pair of bands of opposite sign, one on each side of the intensity step, and the edge itself lies on the zero crossing between them. The bands become wider and smoother as σ grows, because the filter integrates over a larger neighbourhood, and the corners become rounded. The response is strongest at the corners, where the curvature is highest.

    *Mandrill.* At σ = 1 the response is dominated by fur texture and whiskers, which are structures of about the same size as the kernel. At σ = 2 the facial features start becoming more prominent. At σ = 4 the fur has mostly vanished into noise and the response follows the cheek ridges and the outline of the nose. At σ = 8 only blob-like structures remain, such as the eyes and cheeks, which gives a coarse picture where the extrema indicate blobs of size roughly $\sqrt{2}\sigma$.

    *Effect of σ.* Because the kernel is scale-normalised, response amplitudes are comparable across σ, so the differences in the figure reflect which structures are detected, not overall brightness. Small σ locates edges precisely but is sensitive to noise and texture. Large σ gives smooth, connected zero-crossing contours but displaces and merges nearby edges and loses fine detail. Since the zero crossings require no threshold, they form closed contours, but they also appear in flat noisy regions, where the response is weak.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Approximation of LoG using Difference of Gaussians (DoG)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Difference of Gaussians can be used to approximate the Laplacian of Gaussian and consequently for edge detection, just like its direct calculation.

    $$
    \sigma_1^2
    =
    \sigma^2
    \frac{k^2-1}{k^2\ln(k^2)}
    $$

    $$
    B=
    \frac{2\sigma_1^2}{\sigma^4}
    \frac{k^2}{1-k^2}
    $$

    $$
    \operatorname{DoG}_\sigma
    =
    B\left(G_{\sigma_1}-G_{k\sigma_1}\right)
    $$
    """)
    return


@app.cell
def _(np, offsets):
    def dog_kernel(sigma, k=1.6, truncate=3.8):
        x, y = offsets(sigma, truncate)
        r2 = x**2 + y**2

        sigma1 = sigma * np.sqrt(
            (k**2 - 1) / (k**2 * np.log(k**2))
        )
        sigma2 = k * sigma1

        B = (
            2 * sigma1**2 / sigma**4
            * k**2 / (1 - k**2)
        )

        g1 = np.exp(-r2 / (2 * sigma1**2)) / (
            2 * np.pi * sigma1**2
        )
        g2 = np.exp(-r2 / (2 * sigma2**2)) / (
            2 * np.pi * sigma2**2
        )

        dog = B * (g1 - g2)

        # Match the scale normalization of your LoG kernel
        dog *= sigma**2

        # Correct the discrete kernel's residual mean
        dog -= dog.mean()

        return dog.astype(np.float32)

    return (dog_kernel,)


@app.cell
def _(
    FIGURE_DIR,
    SIGMAS,
    cv2,
    dog_kernel,
    mandrill_img,
    np,
    show_grid,
    synth_img,
    to_display_float,
):
    def apply_dog(img, sigma, k=1.6, border=cv2.BORDER_REFLECT_101):
        return cv2.filter2D(
            img.astype(np.float32),
            cv2.CV_32F,
            dog_kernel(sigma, k=k),
            borderType=border
        )


    K = 1.6

    dog_results = {
        s: apply_dog(mandrill_img, s, k=K)
        for s in SIGMAS
    }

    dog_results_synth = {
        s: apply_dog(synth_img, s, k=K)
        for s in SIGMAS
    }

    _scale_m = np.percentile(
        np.abs(np.stack(list(dog_results.values()))),
        99.5
    )

    _scale_s = max(
        np.abs(v).max()
        for v in dog_results_synth.values()
    )

    _titles = [
        f"σ = {s}, k = {K}, kernel {dog_kernel(s, k=K).shape[0]}×{dog_kernel(s, k=K).shape[0]}"
        for s in SIGMAS
    ]

    _rows = [
        [to_display_float(dog_results[s], _scale_m) for s in SIGMAS],
        [to_display_float(dog_results_synth[s], _scale_s) for s in SIGMAS]
    ]

    _fig = show_grid(
        _rows,
        titles=_titles,
        row_labels=["mandrill", "synthetic square"],
        fontsize=16
    )

    _fig.savefig(
        FIGURE_DIR / "task3_dog.png",
        dpi=150,
        bbox_inches="tight"
    )

    _fig
    return dog_results, dog_results_synth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:** The DoG approximates the LoG by subtracting two Gaussians whose widths differ by the factor $k$. We use $k = 1.6$, the value commonly used for a close match, with $\sigma_1$ chosen from the formula above so that the zero crossing of the DoG lies at the same radius $\sqrt{2}\sigma$ as that of the LoG. The kernel is built on the same grid (truncated at ±3.8σ), scaled by σ² like the LoG and corrected for its residual mean, and applied with `cv2.filter2D` and `BORDER_REFLECT_101`.

    The results behave as for the LoG: increasing σ removes fine texture and leaves coarse structures, and the edges of the square appear as bands of opposite sign with a zero crossing in between.

    Advantages of the DoG are that it needs only Gaussian smoothing, which can be done with separable filters, so it is cheaper for large kernels, and that it relates to how a scale-space pyramid is built. The drawback is the extra parameter $k$, which controls the accuracy of the approximation (as $k \to 1$ the DoG approaches the LoG, while for larger $k$ the approximation is coarser).
    """)
    return


@app.cell
def _(
    FIGURE_DIR,
    SIGMAS,
    dog_results,
    dog_results_synth,
    log_results,
    log_results_synth,
    mandrill_img,
    np,
    show_grid,
    synth_img,
    to_display_float,
):
    def compare_log_dog(img, log_res, dog_res, name, percentile=99.5):
        # shared scale from both responses (not from the difference)
        scale = np.percentile(
            np.abs(np.concatenate([v.ravel() for v in (*log_res.values(), *dog_res.values())])),
            percentile,
        )
        diffs = {s: dog_res[s] - log_res[s] for s in SIGMAS}

        rows = [
            [to_display_float(log_res[s], scale) for s in SIGMAS],
            [to_display_float(dog_res[s], scale) for s in SIGMAS],
            [to_display_float(diffs[s], scale) for s in SIGMAS],
        ]
        titles = [f"σ = {s}" for s in SIGMAS]
        fig = show_grid(rows, titles=titles,
                        row_labels=["LoG", "DoG", "DoG − LoG"], fontsize=16)

        # numbers to go with the picture: how big is the difference relative to the LoG?
        for s in SIGMAS:
            rel = np.abs(diffs[s]).max() / np.abs(log_res[s]).max()
            rms = np.sqrt(np.mean(diffs[s]**2)) / np.sqrt(np.mean(log_res[s]**2))
            corr = np.corrcoef(log_res[s].ravel(), dog_res[s].ravel())[0, 1]
            print(f"{name}, σ={s}: max|diff|/max|LoG| = {rel:.3f}, "
                  f"RMS ratio = {rms:.3f}, corr = {corr:.4f}")
        return fig


    _fig_m = compare_log_dog(mandrill_img, log_results, dog_results, "mandrill")
    _fig_m.savefig(FIGURE_DIR / "task3_log_vs_dog_mandrill.png", dpi=150, bbox_inches="tight")

    _fig_s = compare_log_dog(synth_img, log_results_synth, dog_results_synth, "square")
    _fig_s.savefig(FIGURE_DIR / "task3_log_vs_dog_square.png", dpi=150, bbox_inches="tight")

    _fig_m
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:** The difference images (DoG − LoG, displayed on the same scale as the responses) are close to uniform mid-grey, which means the two filters agree closely. This is confirmed by the numbers: the correlation between the two responses is 0.9991 – 0.9993 for all σ, the RMS of the difference is 0.039 - 0.045 of the RMS of the LoG response, and the maximum difference is 0.035-0.060 of the maximum LoG response (mandrill) and 0.042-0.056 (square).

    The difference is small compared with the response itself, so for edge detection by zero crossings the two are practically interchangeable, and the DoG is a good approximation of the LoG.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Canny edge detection

    Describe the parameters and their impact, choose a good set of values,
    then apply, show and describe the result.
    """)


@app.cell
def _(Path, cv2, plt):
    # Load grayscale image
    image_path = Path(__file__).parent / "images" / "mandrill.jpg"
    canny_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if canny_gray is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Display original image
    plt.figure(figsize=(7, 5))
    plt.imshow(canny_gray, cmap="gray")
    plt.title("Original grayscale image")
    plt.axis("off")
    plt.show()
    return (canny_gray,)


@app.cell
def _(cv2, np):
    # apply Gaussian smoothing with kernel size based on sigma
    def gaussian_smoothing(image, sigma):
        if sigma == 0:
            return image

        kernel_size = 2 * int(np.ceil(3 * sigma)) + 1

        return cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            sigmaX=sigma
        )

    return (gaussian_smoothing,)


@app.cell
def _(canny_gray, cv2, plt):
    # Experiment 1: testing different hysteresis thresholds
    canny_thresholds = [
        (30, 60),
        (50, 100),
        (100, 200),
        (150, 300),
        (200, 400),
        (250, 500),
        (400, 800),
        (500, 1000)
    ]

    canny_threshold_fig, canny_threshold_axes = plt.subplots(
        4, 2, figsize=(12, 14), dpi=70
    )

    for threshold_ax, (threshold_low, threshold_high) in zip(
        canny_threshold_axes.flat, canny_thresholds
    ):
        threshold_edges = cv2.Canny(
            canny_gray,
            threshold1=threshold_low,
            threshold2=threshold_high,
            apertureSize=3,
            L2gradient=False
        )

        threshold_ax.imshow(threshold_edges, cmap="gray")
        threshold_ax.set_title(f"Thresholds: ({threshold_low}, {threshold_high})")
        threshold_ax.axis("off")

    canny_threshold_fig.suptitle(
        "Experiment 1: Effect of Hysteresis Thresholds",
        fontsize=14
    )
    canny_threshold_fig.tight_layout()
    canny_threshold_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Hysteresis Thresholds:**

    The Canny algorithm classifies gradient responses intro three categories:
    - Strong edges: Gradient magnitude above the upper threshold.
    - Weak edges: Gradient magnitude between the lower and upper thresholds.
    - Non-edges: Gradient magnitude below the lower threshold.
    """)


@app.cell
def _(canny_gray, cv2, plt):
    # Experiment 2: different Sobel aperture sizes
    aperture_sizes = [3, 5, 7]
    aperture_scales = {3: 1, 5: 12, 7: 175}

    aperture_fig, aperture_axes = plt.subplots(
        1, 3, figsize=(11, 4), dpi=80
    )

    for aperture_ax, aperture_size in zip(aperture_axes, aperture_sizes):

        aperture_scale = aperture_scales[aperture_size]

        aperture_edges = cv2.Canny(
            canny_gray,
            threshold1=100 * aperture_scale,
            threshold2=200 * aperture_scale,
            apertureSize=aperture_size,
            L2gradient=False
        )

        aperture_ax.imshow(aperture_edges, cmap="gray")
        aperture_ax.set_title(
            f"Aperture: {aperture_size}x{aperture_size}\n"
            f"Thresholds: ({100 * aperture_scale}, "
            f"{200 * aperture_scale})"
        )
        aperture_ax.axis("off")

    aperture_fig.suptitle(
        "Experiment 2: Effect of Sobel Aperture Size",
        fontsize=13
    )
    aperture_fig.tight_layout()
    aperture_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Increasing the Sobel aperture size produced relatively similar overall edge maps after adjusting the thresholds. However, the 7×7 aperture removed some finer edges around the nose, potentially caused by local lighting variations. The 3×3 and 5x5 aperture retained more detail. Due to the relatively small differences and simplicity, we will continue with the 3x3 aperture.
    """)


@app.cell
def _(canny_gray, cv2, np, plt):
    # Experiment 3: comparing L1 and L2 gradient magnitude
    canny_gradient_methods = [
        ("L1 gradient", False, 100, 200),
        ("L2 gradient", True, 100 / np.sqrt(2), 200 / np.sqrt(2))
    ]

    canny_gradient_fig, canny_gradient_axes = plt.subplots(
        1, 2, figsize=(9, 4), dpi=80
    )

    for gradient_ax, (gradient_title, gradient_l2,
                      gradient_low, gradient_high) in zip(
        canny_gradient_axes, canny_gradient_methods
    ):
        gradient_edges = cv2.Canny(
            canny_gray,
            threshold1=gradient_low,
            threshold2=gradient_high,
            apertureSize=3,
            L2gradient=gradient_l2
        )

        gradient_ax.imshow(gradient_edges, cmap="gray")
        gradient_ax.set_title(
            f"{gradient_title}\n"
            f"Thresholds: ({gradient_low:.1f}, {gradient_high:.1f})"
        )
        gradient_ax.axis("off")

    canny_gradient_fig.suptitle(
        "Experiment 3: Effect of Gradient Magnitude",
        fontsize=13
    )
    canny_gradient_fig.tight_layout()
    canny_gradient_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The L1 and L2 gradient magnitude methods produced very similar edge maps after adjusting the thresholds to account for their different magnitude scales. Only minor visual differences were observed, suggesting that the choice of gradient magnitude had limited impact on the overall result for this image. We will continue with the L1 gradient.
    """)


@app.cell
def _(canny_gray, cv2, gaussian_smoothing, plt):
    # Experiment 4: testing the effect of Gaussian smoothing (fixed threshold 100,200)
    canny_sigmas = [0, 1, 2, 4, 8]

    canny_smoothing_fig, canny_smoothing_axes = plt.subplots(
        1, 5, figsize=(16, 4), dpi=80
    )

    for smoothing_ax, smoothing_sigma in zip(
        canny_smoothing_axes, canny_sigmas
    ):
        smoothing_input = gaussian_smoothing(
            canny_gray, smoothing_sigma
        )

        smoothing_edges = cv2.Canny(
            smoothing_input,
            threshold1=100,
            threshold2=200,
            apertureSize=3,
            L2gradient=False
        )

        smoothing_ax.imshow(smoothing_edges, cmap="gray")
        smoothing_ax.set_title(
            "No smoothing" if smoothing_sigma == 0
            else f"Sigma: {smoothing_sigma}"
        )
        smoothing_ax.axis("off")

    canny_smoothing_fig.suptitle(
        "Experiment 4: Effect of Gaussian Smoothing",
        fontsize=13
    )
    canny_smoothing_fig.tight_layout()
    canny_smoothing_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Increasing the Gaussian standard deviation progressively suppresses fine details and weaker edges. At higher sigma values, only the strongest edges remain detectable. It plays a big role for filtering out the dense clusters of edges in the hair of the mandrill. We will explore it more and with different threshold levels.
    """)


@app.cell
def _(canny_gray, cv2, gaussian_smoothing, np, plt):
    # Experiment 5: testing hysteresis thresholds and Gaussian smoothing
    # Different upper threshold levels and lower-to-upper ratios
    ratio_upper_levels = [100, 200, 400, 600]
    ratio_threshold_values = [0.25, 0.50, 0.75]
    ratio_sigmas = [0, 1, 2, 4, 8]

    # Generate all threshold combinations
    ratio_combinations = [
        (int(ratio_upper * ratio_value), ratio_upper, ratio_value)
        for ratio_value in ratio_threshold_values
        for ratio_upper in ratio_upper_levels
    ]

    # Store figures for display
    ratio_figures = []

    # Generate a separate figure for each Gaussian smoothing value
    for ratio_sigma in ratio_sigmas:

        ratio_input = gaussian_smoothing(canny_gray, ratio_sigma)

        ratio_fig, ratio_axes = plt.subplots(
            3, 4, figsize=(14, 11), dpi=80
        )

        for ratio_ax, (ratio_low, ratio_high, ratio_value) in zip(
            ratio_axes.flat, ratio_combinations
        ):

            ratio_edges = cv2.Canny(
                ratio_input,
                threshold1=ratio_low,
                threshold2=ratio_high,
                apertureSize=3,
                L2gradient=False
            )

            ratio_edge_percentage = (
                np.count_nonzero(ratio_edges) / ratio_edges.size * 100
            )

            ratio_ax.imshow(ratio_edges, cmap="gray")
            ratio_ax.set_title(
                f"Thresholds: ({ratio_low}, {ratio_high})\n"
                f"Ratio: {ratio_value:.2f} | Edges: {ratio_edge_percentage:.1f}%"
            )
            ratio_ax.axis("off")

        ratio_fig.suptitle(
            f"Experiment 5: Thresholds and Gaussian Smoothing "
            f"(Sigma = {ratio_sigma})",
            fontsize=14
        )

        ratio_fig.tight_layout()
        ratio_figures.append(ratio_fig)

    ratio_figures
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Based on the experiments, the combination of thresholds (25, 100) and Gaussian smoothing with σ = 2 provided the best balance between preserving the main facial features and retaining some of the finer fur details. The final configuration uses a 3×3 Sobel aperture and L1 gradient magnitude (`L2gradient=False`).
    """)
    return


@app.cell
def _(FIGURE_DIR, canny_gray, cv2, gaussian_smoothing, plt):
    # Final report: comparing Canny with and without Gaussian smoothing
    final_report_thresholds = [(25, 100), (50, 100), (75, 100)]
    final_report_smoothing_levels = [0, 2]

    # Create a grid with an additional column for row labels
    final_report_fig = plt.figure(figsize=(11, 7.3), dpi=150)

    final_report_grid = final_report_fig.add_gridspec(
        2, 4,
        width_ratios=[0.1, 1, 1, 1],
        wspace=0.03,
        hspace=0.03,
        left=0, right=1, bottom=0, top=0.95
    )

    for final_report_row, final_report_sigma in enumerate(
        final_report_smoothing_levels
    ):
        # Add row label in the first column
        final_report_label_ax = final_report_fig.add_subplot(
            final_report_grid[final_report_row, 0]
        )
        final_report_label_ax.axis("off")
        final_report_label_ax.text(
            0.5, 0.5,
            "No smoothing" if final_report_sigma == 0
            else r"Gaussian, $\sigma=2$",
            ha="center",
            va="center",
            rotation=90,
            fontsize=16,
            fontweight="bold"
        )

        # Apply Gaussian smoothing
        final_report_input = gaussian_smoothing(
            canny_gray, final_report_sigma
        )

        # Generate edge maps
        for final_report_col, (
            final_report_low, final_report_high
        ) in enumerate(final_report_thresholds):

            final_report_ax = final_report_fig.add_subplot(
                final_report_grid[final_report_row, final_report_col + 1]
            )

            final_report_edges = cv2.Canny(
                final_report_input,
                threshold1=final_report_low,
                threshold2=final_report_high,
                apertureSize=3,
                L2gradient=False
            )

            final_report_ax.imshow(final_report_edges, cmap="gray")
            if final_report_row == 0:  # the columns share their thresholds
                final_report_ax.set_title(
                    f"({final_report_low}, {final_report_high})",
                    fontsize=18,
                    pad=5
                )
            final_report_ax.axis("off")

    final_report_fig.savefig(
        FIGURE_DIR / "final_report_canny.png",
        dpi=300,
        bbox_inches="tight"
    )

    final_report_fig
    return


@app.cell
def _(canny_gray, cv2, gaussian_smoothing, np, plt, synth_img):
    # Compare Canny edge detection on synthetic image and mandrill
    # Convert synthetic image to uint8
    synth_img_uint8 = (synth_img * 255).astype(np.uint8)

    # Gaussian smoothing (sigma=2)
    synth_smoothed = gaussian_smoothing(synth_img_uint8, 2)
    mandrill_smoothed = gaussian_smoothing(canny_gray, 2)

    # Canny edge detection
    synth_edges = cv2.Canny(
        synth_smoothed,
        threshold1=25,
        threshold2=100,
        apertureSize=3,
        L2gradient=False
    )

    mandrill_edges = cv2.Canny(
        mandrill_smoothed,
        threshold1=25,
        threshold2=100,
        apertureSize=3,
        L2gradient=False
    )

    # Visualize results
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))

    axes[0, 0].imshow(synth_img, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Synthetic image")
    axes[0, 1].imshow(synth_edges, cmap="gray")
    axes[0, 1].set_title("Synthetic – Canny")
    axes[1, 0].imshow(canny_gray, cmap="gray")
    axes[1, 0].set_title("Mandrill")
    axes[1, 1].imshow(mandrill_edges, cmap="gray")
    axes[1, 1].set_title("Mandrill – Canny")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The best parameter configuration seems to work normally on the synthetic block too.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:**

    **Implementation:**

    Canny edge detection was not implemented from scratch, but rather used from the available library cv2, since this was allowed by the assignment instructions. The implementation details can be found in their documentation for cv2.Canny. Gaussian smoothing was additionally used to remove edges that were detected as noise.

    **Parameters and their impact on the results:**

    We have the following parameters:
    - Hysteresis threshold (including also ratios): gradient magnitude above/below a certain threshold.
    - Sobel aperture size: a Sobel aperture size of 3 generally produced the clearest edge maps. After adjusting the thresholds to account for different gradient magnitudes, the results were relatively similar. However, the 7x7 aperture removed some finer edges around the nose, potentially caused by lighting variations.
    - L2gradient (True/False): the L1 and L2 gradient magnitude methods produced very similar edge maps after adjusting the thresholds to account for their different magnitude scales. Its impact was not substantial, and we therefore chose to use L1 gradient magnitude.
    - Gaussian Smoothing sigma (treated as an additional parameter with a kernel size proportional to sigma): since the OpenCV implementation does not include Gaussian smoothing, we apply several sigma values to the image. The overall outcome is positive, removing a lot of edge noise from the fur while keeping the central facial structures intact. The kernel size was adjusted according to sigma, using a truncation of ±3σ. Sigma values [1, 2] had a noticeable effect, removing noise while preserving facial details, whereas values [4, 8] removed too many details, including parts of the facial features.

    **Good parameter configuration and its result:**

    In order to pick a good set of parameter values, one must know what the objective is for this particular edge detection case. We assume that in this case a good objective would be to capture the edges of crucial facial features of the mandrill. That includes the eyes, nose and nostrils, the cheeks and its lines inside the cheeks. On the other hand, we would want to discard a lot of the fur hairs, lighting and reflections, or any other edge noise, which doesn't constitute the main facial features.

    Current best hyperparameter configuration seems to be:
    - Hysteresis threshold: (25, 100)
    - Sobel aperture size: (3, 3)
    - L2gradient = False
    - Gaussian Smoothing σ = 2 (kernel size 13x13)

    With the above configuration, the central facial features are visible alongside some fur, so that the overall head structure is kept. The most problematic features are the lines on the cheeks.

    **Limitations and Possible Improvements:**
    - We have "overfitted" the parameters just for the mandrill image, changing the image to peppers.jpg (or any other) would probably require a new set of best values for the parameters.
    - The picture of the mandrill does not consist of clear and contrasting edges. For example, the fur hair is not exactly a clear edge, but rather consists of a group of hairs forming fur. Therefore, it can be ambiguous to decide how much fur we want to be able to detect.
    - The analysis was mostly done qualitatively, where images were visually inspected. There might be other possible quantitative methods, which could be more beneficial for finding better hysteresis threshold cutoffs.
    """)


if __name__ == "__main__":
    app.run()
