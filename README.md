# VIP Assignment 2: Filtering and edge detection

Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd380), Lennart Moritz Reh (rqj141)

`assignment2.py` is the main file. It reproduces all results and figures in the report and has one section per task: truncation of the 1D Gaussian and its derivatives, Gaussian filtering, gradient magnitude, Laplacian-Gaussian filtering and Canny edge detection. It is a [marimo](https://docs.marimo.io/) notebook stored as plain Python.

## Install

Python 3.10 or newer is needed. From this folder:

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Required libraries, as in `requirements.txt`: numpy, scipy, matplotlib, opencv-python-headless, marimo.

## Run

With the environment activated:

- `python assignment2.py` runs everything as a script in about 20 seconds. It saves the figures to `figures/` and prints the gradient maxima and the LoG/DoG comparison.
- `marimo run assignment2.py` opens it in the browser with the text, tables and all figures, including the Canny experiments that are not in the report. The tables (truncation values, comparison of the Gaussian filters) are shown only here. Stop it with Ctrl+C.
- `marimo edit assignment2.py` opens the same notebook for editing, with the code visible.

The timings in the Gaussian filter comparison vary between runs and machines.

## Files

- `assignment2.py`: the code
- `assignment2_notebook.pdf`: the notebook exported to PDF, with code, text and results
- `images/`: the test images `mandrill.jpg` and `peppers.jpg` from Absalon; the results use the mandrill and a synthetic square created in the code
- `figures/`: the figures saved by the code
- `requirements.txt`: the required libraries
- `pyproject.toml`: a marimo setting that raises the output size limit, so that all figures are shown
