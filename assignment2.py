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

    return Path, cv2, mo, np, plt


@app.cell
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


@app.cell
def _(mo):
    mo.md("""
    ## 0. 1D Gaussian and its derivatives

    Plot the 1D Gaussian and its first and second derivatives, and check the
    truncation at about ±3.0σ, ±3.4σ and ±3.8σ.
    """)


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


@app.cell
def _():
    SIGMAS = [1, 2, 4, 8]
    # TODO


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
