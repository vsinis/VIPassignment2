import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import cv2
    from pathlib import Path

    return Path, cv2, mo, np, plt


@app.cell
def _(mo):
    mo.md("""
    # Assignment 2: Filtering and edge detection

    Group members (name, KU username):

    - TODO

    Library routines used, with their parameters, are listed in each section.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Setup: images

    `mandrill.jpg` and `peppers.jpg` from Absalon are in the `images/` folder.
    A simple synthetic image, such as a black square on a white background,
    helps to check the implementation.
    """)
    return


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
    PADDING = 25
    synth_img = np.full((255, 255), 0.80, dtype=np.float32)
    synth_img[PADDING:-PADDING, PADDING:-PADDING] = 0.20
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

    show(mandrill_img, synth_img)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 0. 1D Gaussian and its derivatives

    Plot the 1D Gaussian and its first and second derivatives, and check the
    truncation at about ±3.0σ, ±3.4σ and ±3.8σ.
    """)
    return


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 1. Gaussian filtering

    Show the result for σ = 1, 2, 4, 8 pixels and explain what can be seen.
    """)
    return


@app.cell
def _():
    SIGMAS = [1, 2, 4, 8]    # TODO
    return (SIGMAS,)


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. Gradient magnitude with Gaussian derivatives

    Use σ = 1, 2, 4, 8 pixels and explain what can be seen and how the results differ.
    """)
    return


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
def _(SIGMAS, gradient_magnitude, mandrill_img, plt, synth_img):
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
    _fig.savefig("figures/gradient.png", dpi=150)
    _fig


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. Laplacian-Gaussian filtering

    May be implemented as a difference of Gaussians. Use σ = 1, 2, 4, 8 pixels
    and explain what can be seen and how the results differ.
    """)
    return


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    **Discussion:** TODO
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Canny edge detection

    Describe the parameters and their impact, choose a good set of values,
    then apply, show and describe the result.
    """)
    return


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
    plt.show()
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
    return


@app.cell
def _(canny_gray, cv2, plt):
    # Experiment 2: different Sobel aperture sizes
    aperture_sizes = [3, 5, 7]

    aperture_fig, aperture_axes = plt.subplots(
        1, 3, figsize=(11, 4), dpi=80
    )

    for aperture_ax, aperture_size in zip(aperture_axes, aperture_sizes):
        aperture_edges = cv2.Canny(
            canny_gray,
            threshold1=100,
            threshold2=200,
            apertureSize=aperture_size,
            L2gradient=False
        )

        aperture_ax.imshow(aperture_edges, cmap="gray")
        aperture_ax.set_title(f"Aperture: {aperture_size}x{aperture_size}")
        aperture_ax.axis("off")

    aperture_fig.suptitle(
        "Experiment 2: Effect of Sobel Aperture Size",
        fontsize=13
    )
    aperture_fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    It seems like the sobel aperture size of 3x3 is ideal.
    """)
    return


@app.cell
def _(canny_gray, cv2, plt):
    # Experiment 3: comparing L1 and L2 gradient magnitude
    canny_gradient_methods = [False, True]

    canny_gradient_fig, canny_gradient_axes = plt.subplots(
        1, 2, figsize=(9, 4), dpi=80
    )

    for gradient_ax, gradient_l2 in zip(
        canny_gradient_axes, canny_gradient_methods
    ):
        gradient_edges = cv2.Canny(
            canny_gray,
            threshold1=100,
            threshold2=200,
            apertureSize=3,
            L2gradient=gradient_l2
        )

        gradient_ax.imshow(gradient_edges, cmap="gray")
        gradient_ax.set_title("L2 gradient" if gradient_l2 else "L1 gradient")
        gradient_ax.axis("off")

    canny_gradient_fig.suptitle(
        "Experiment 3: Effect of Gradient Magnitude",
        fontsize=13
    )
    canny_gradient_fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    There isn't much difference, but we see some removal of noise (e.g. lighting on the nose) when using L2 gradient. So will will continue with L2gradient=True.
    """)
    return


@app.cell
def _(canny_gray, cv2, plt):
    # Experiment 4: testing the effect of Gaussian smoothing
    canny_sigmas = [0, 1, 2]

    canny_smoothing_fig, canny_smoothing_axes = plt.subplots(
        1, 3, figsize=(11, 4), dpi=80
    )

    for smoothing_ax, smoothing_sigma in zip(
        canny_smoothing_axes, canny_sigmas
    ):
        if smoothing_sigma == 0:
            smoothing_input = canny_gray
        else:
            smoothing_input = cv2.GaussianBlur(
                canny_gray, (5, 5), sigmaX=smoothing_sigma
            )

        smoothing_edges = cv2.Canny(
            smoothing_input,
            threshold1=100,
            threshold2=200,
            apertureSize=3,
            L2gradient=True
        )

        smoothing_ax.imshow(smoothing_edges, cmap="gray")
        smoothing_ax.set_title(
            "No smoothing" if smoothing_sigma == 0
            else f"Gaussian sigma: {smoothing_sigma}"
        )
        smoothing_ax.axis("off")

    canny_smoothing_fig.suptitle(
        "Experiment 4: Effect of Gaussian Smoothing",
        fontsize=13
    )
    canny_smoothing_fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Gaussian smoothing with different sigmas seems to play a big role for filtering out the dense clusters of edges in the hair of the mandrill. We will explore it more.
    """)
    return


@app.cell
def _(canny_gray, cv2, np, plt):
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

    # Generate a separate figure for each Gaussian smoothing value
    for ratio_sigma in ratio_sigmas:

        ratio_fig, ratio_axes = plt.subplots(
            3, 4, figsize=(14, 11), dpi=80
        )

        for ratio_ax, (ratio_low, ratio_high, ratio_value) in zip(
            ratio_axes.flat, ratio_combinations
        ):

            # Apply Gaussian smoothing
            if ratio_sigma == 0:
                ratio_input = canny_gray
            else:
                ratio_input = cv2.GaussianBlur(
                    canny_gray, (5, 5), sigmaX=ratio_sigma
                )

            # Apply Canny edge detection
            ratio_edges = cv2.Canny(
                ratio_input,
                threshold1=ratio_low,
                threshold2=ratio_high,
                apertureSize=3,
                L2gradient=True
            )

            # Calculate percentage of pixels classified as edges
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
        plt.show()
    return


@app.cell
def _(canny_gray, cv2, plt):
    # Final report: comparing Canny with and without Gaussian smoothing

    final_report_thresholds = [(25, 100), (50, 100), (75, 100)]
    final_report_smoothing_levels = [0, 2]

    # Create a grid with an additional column for row labels
    final_report_fig = plt.figure(figsize=(11, 5.5), dpi=150)

    final_report_grid = final_report_fig.add_gridspec(
        2, 4,
        width_ratios=[0.18, 1, 1, 1],
        wspace=0.12,
        hspace=0.15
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
            else r"Gaussian" + "\n" + r"$\sigma=2$",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold"
        )

        # Prepare input image
        if final_report_sigma == 0:
            final_report_input = canny_gray
        else:
            final_report_input = cv2.GaussianBlur(
                canny_gray, (5, 5), sigmaX=final_report_sigma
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
                L2gradient=True
            )

            final_report_ax.imshow(final_report_edges, cmap="gray")
            final_report_ax.set_title(
                f"({final_report_low}, {final_report_high})",
                fontsize=11,
                pad=5
            )
            final_report_ax.axis("off")

    plt.show()
    return


@app.cell
def _(canny_gray, cv2, np, plt, synth_img):
    # Compare Canny edge detection on synthetic image and mandrill
    # Converts synthetic image to uint8
    synth_img_uint8 = (synth_img * 255).astype(np.uint8)

    # Gaussian smoothing (sigma=2)
    synth_smoothed = cv2.GaussianBlur(
        synth_img_uint8, (5, 5), sigmaX=2
    )
    mandrill_smoothed = cv2.GaussianBlur(
        canny_gray, (5, 5), sigmaX=2
    )

    # Canny edge detection
    synth_edges = cv2.Canny(synth_smoothed, 50, 100, apertureSize=3, L2gradient=True)
    mandrill_edges = cv2.Canny(mandrill_smoothed, 50, 100, apertureSize=3, L2gradient=True)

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
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The best parameter configuration seems to work normally on the synthetic block too.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Discussion:**

    **Implementation:**

    Canny edge detection was not implemented from scratch, but rather used from the available library cv2, since this was allowed by the assignment instructions. The implementation details can be found in their documentation for cv2.Canny. Gaussian smoothing was additionally used to remove edges that were detected as noise.

    **Parameters and their impact on the results:**

    We have the following parameters:
    - Hysteresis threshold (including also ratios): gradient magnitude above/ below a certain threshold.
    - Sabel aperture size: a Sobel aperture size of 3 generally produced the clearest edge maps. Larger aperture sizes (5 and 7) appeared to make the images too noisy covering the face of the mandrill completely in edges.
    - L2gradient (True/False): setting this parameter to True cleared up some unnecessary noise such as details from the fur hair and lighting reflections on the nose, but also the lines inside the cheek. Its impact is not that substantial.
    - Gaussian Smoothing sigma (treated as an additional parameter with 5x5 fixed Gaussian kernel): since the opencv2 implementation seems not to include Gaussian smoothing, we apply several sigma values to the image. The overall outcome is positive, removing a lot of edge noise from the fur, keeping the central facial structures intact. It seems that the sigma values [1, 2] can have a bigger effect, removing a lot of noise, whereas the effects of values [4, 8] do not help by a lot.


    **Good parameter configuration and its result:**

    In order to pick a good set of parameter values, one must know what the objective is for this particular edge detection case. We assume that in this case a good objective would be to capture the edges of crucial facial features of the mandrill. That includes the eyes, nose and nostrils, the cheeks and its lines inside the cheeks. On the other hand, we would want to discard a lot of the fur hairs, lighting and reflections, or any other edge noise, which doesn't constitue the main facial features.

    Current best hyperparameter configurations seem to be:
    - Hysteresis threshold: (50, 100)
    - Sabel aperture size (3,3)
    - L2gradient = True
    - Gaussian Smoothing σ=2

    With the above configuration, the central facial features are visible alongside some fur, so that the overall head structure is kept. The most problematic features are the lines on the cheeks.


    **Limitations and Possible Improvements:**
    - We have "overfitted" the parameters just for the mandrill image, changing the image to peppers.jpg (or any other) would probably require a new set of best values for the parameters.
    - The picture of the mandrill does not consist of clear and contrasting edges. For example, the fur hair is not exactly a clear edge, but rather consists as a group of hairs forming fur. Therefore, it can be ambigious to decide how much fur do we want to be able to detect.
    - The analysis was mostly done qualitatively, where images were visually inspected. There might be other possible quantitative methods, which could be more beneficial for finding better hysteresis threshold cutoffs.
    """)
    return


if __name__ == "__main__":
    app.run()
