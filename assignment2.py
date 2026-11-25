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

    return Path, cv2, mo, np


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

    Download `mandrill.jpg` and `peppers.jpg` from Absalon into the `images/` folder.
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


    # TODO: load the image(s) to use, for example img = load_gray("mandrill.jpg")
    # TODO: build a synthetic test image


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
