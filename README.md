# VIP Assignment 2: Filtering and edge detection

Group solution for the second mandatory assignment in Vision and Image Processing. The assignment text is in `assignment2.pdf`.

## Setup

You need Python 3.10 or newer (`python --version`; on some systems the command is `python3`).

1. Clone the repository:

   ```sh
   git clone git@github.com:vsinis/VIPassignment2.git
   # or, without an SSH key on GitHub:
   git clone https://github.com/vsinis/VIPassignment2.git
   cd VIPassignment2
   ```

2. Create a virtual environment, activate it and install the packages:

   ```sh
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

Activate the environment again (step 2, second line) in each new terminal before running code.

The test images `mandrill.jpg` and `peppers.jpg` from Absalon are in `images/`.

## The notebook

The solution goes in `assignment2.py`, a [marimo](https://docs.marimo.io/) notebook with one section per task in the assignment. Marimo saves notebooks as plain Python, so git diffs and merges work as for any other code.

With the environment activated:

- `marimo edit assignment2.py` opens it for editing in the browser; the terminal prints the address if no browser tab opens. Stop the server with Ctrl+C.
- `marimo run assignment2.py` shows it as a read-only app.
- `python assignment2.py` runs every cell as a script, which is the main file for reproducing the results.

Cells rerun automatically when a cell they depend on changes. A variable can be defined in only one cell; names starting with `_` stay local to their cell.

## Other files

- `scalespace.py`: the course module from Absalon (François Lauze) for Gaussian filtering and Gaussian derivatives in the Fourier domain. Import it in the notebook with `import scalespace as ss`.
  - Smoothing: `ss.gaussian_scalespace(img, sigma)`.
  - Derivatives: `gx, gy = ss.gaussian_scalespace(img, sigma, order=[[1, 0], [0, 1]])`; `order` is a list with one `[order_axis0, order_axis1]` row per derivative.
  - `ss.laplacian_of_gaussian` fails on grayscale images with "dimensions mismatch". Compute the Laplacian as the sum of the second derivatives instead: `fxx, fyy = ss.gaussian_scalespace(img, sigma, order=[[2, 0], [0, 2]])`, then `fxx + fyy`.
- `reference/`: the course example notebook `filteredges.ipynb`, with outputs removed, and its images. It is for reading; GitHub shows it formatted, and running it needs Jupyter.

To use the environment from an editor, select the interpreter at `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

## Adding a package

Add it to `requirements.txt` with a minimum version, such as `pandas>=2.0`, and commit the file; the others run `pip install -r requirements.txt` again.

Installed packages: numpy, scipy, matplotlib, scikit-image, opencv-python-headless, marimo.
