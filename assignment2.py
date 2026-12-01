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

    - TODO

    Library routines used, with their parameters, are listed in each section.
    """)


@app.cell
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


    def load_gray(name):
        """Load an image from images/ as a float grayscale array in [0, 1]."""
        path = IMAGE_DIR / name
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"{path} not found; see the Setup section.")
        return img.astype(np.float64) / 255.0

    mandrill_img = load_gray("mandrill.jpg")
    print(mandrill_img.shape)
    return (mandrill_img,)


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


@app.cell
def _(mo):
    mo.md("""
    ## 0. 1D Gaussian and its derivatives

    Plot the 1D Gaussian and its first and second derivatives, and check the
    truncation at about ±3.0σ, ±3.4σ and ±3.8σ.
    """)


@app.cell
def _(np, plt):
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Verifying the truncation limits ($\pm 3.0\sigma$, $\pm 3.4\sigma$, $\pm 3.8\sigma$)

    The Gaussian $g(x) = e^{-x^2/(2\sigma^2)}$ is never equal to zero for any real number of x. This means that a mathematically exact filter would need an infinitely large kernel. Since this is in practice computationally not feasible, the remaining small values on the horizontal asymptotes of the Gaussian get cut off because they are too small to have a significant impact on the result. In general a wider kernel is more accurate but simultaneously more computationally expensive, since the kernel length grows with the cut-off. Rather than a fixed number of pixels, the cut-off is therefore defined in multiples of $\sigma$ (e.g. $\pm 3\sigma$), so it scales with the width of the curve. Given that every $\sigma$ produces the same curve stretched along x, i.e. $g_\sigma(x) = g_1(x/\sigma)$, plotting $\sigma = 1$ against $x/\sigma$ is enough to check the truncation for all $\sigma$.

    For the Gaussian, $\pm 3\sigma$ is sufficient, however its derivatives require wider cut-offs, as the plot and the table highlight. The first and second derivatives, $g'(x) = -x\,e^{-x^2/2}$ and $g''(x) = (x^2 - 1)\,e^{-x^2/2}$ (for $\sigma = 1$), are the Gaussian multiplied by a polynomial. This means for larger $|x|$ values the exponential shrinks fast, but the polynomial grows with $|x|$. Looking at the figure both the first and second order derivatives decay more slowly relative to their own peak, so they have heavier tails at the horizontal asymptotes. At $x = 3\sigma$, $g$ has dropped to 1.11 % of its peak, while $g'$ ($3 \cdot e^{-4.5}$, relative to its peak of 0.61) and $g''$ ($8 \cdot e^{-4.5}$) still retain 5.49 % and 8.89 %, so the higher the derivative, the stronger the polynomial factor and the further out the cut-off has to be.

    At the recommended cut-offs all the three curves have dropped to a similar level of about 1-2% of their peak, with $g$ at 1.11 % ($3\sigma$), $g'$ at 1.73 % ($3.4\sigma$) and $g''$ at 0.98 % ($3.8\sigma$). The three values at the respective $\sigma$ therefore follow the same accuracy criterion, with the cut-off placed further out for the derivatives because their tails decay more slowly. Truncating the derivatives too early would reduce the gradient response and make the Laplacian kernel no longer sum to zero, so flat image regions would give a non-zero response.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Gaussian filtering

    Show the result for σ = 1, 2, 4, 8 pixels and explain what can be seen.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Gaussian filtering: separable 1D convolution with zero padding
    """)


@app.cell
def _(np):
    SIGMAS = [1, 2, 4, 8] # the sigmas (in pixels) used throughout task 1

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


@app.cell
def _(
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

    show_grid([_filtered_images, _synth_images], titles=_filtered_titles, row_labels=["mandrill", "synthetic square"],
              title="Task 1: Gaussian filtering with our separable filter", dpi=72, fontsize=16) # fontsize: size of all text in the figure


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 2. Gradient magnitude with Gaussian derivatives

    Use σ = 1, 2, 4, 8 pixels and explain what can be seen and how the results differ.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 3. Laplacian-Gaussian filtering

    May be implemented as a difference of Gaussians. Use σ = 1, 2, 4, 8 pixels
    and explain what can be seen and how the results differ.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 4. Canny edge detection

    Describe the parameters and their impact, choose a good set of values,
    then apply, show and describe the result.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)


if __name__ == "__main__":
    app.run()
