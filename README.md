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

To use the environment from an editor, select the interpreter at `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

## Working together

- Run `git pull --rebase` before you start and before you push. Commit small changes and push often.
- Each person works on their own task in `assignment2.py`: Gaussian filtering, gradient magnitude, Laplacian-Gaussian, Canny. The 1D kernel plots and the shared setup cell are changed only after telling the others.
- Edit `report.tex` only in Overleaf, never locally. Overleaf syncs with this repository through its GitHub menu: pull there before writing and push when done.
- Save every figure used in the report to `figures/` with `fig.savefig(FIGURE_DIR / "name.png")` (`FIGURE_DIR` is defined in the shared setup cell) and commit it, so Overleaf can include it after a pull.
- Work directly on `main`.

## Adding a package

Add it to `requirements.txt` with a minimum version, such as `pandas>=2.0`, and commit the file; the others run `pip install -r requirements.txt` again.

Required packages, as in `requirements.txt`: numpy>=1.26, scipy>=1.11 (the `radius` argument of `gaussian_filter` needs at least 1.10), matplotlib>=3.8, scikit-image>=0.22, opencv-python-headless>=4.8, marimo>=0.9.
