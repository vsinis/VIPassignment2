# VIP Assignment 2: Filtering and edge detection

Group solution for the second mandatory assignment in Vision and Image Processing. The assignment text is in `assignment2.pdf`.

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/), which also installs the right Python version (3.13).

1. Install uv, following the [installation guide](https://docs.astral.sh/uv/getting-started/installation/). On Linux and macOS:

   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and install the dependencies:

   ```sh
   git clone git@github.com:vsinis/VIPassignment2.git
   # or, without an SSH key on GitHub:
   git clone https://github.com/vsinis/VIPassignment2.git
   cd VIPassignment2
   uv sync
   ```

   `uv sync` creates `.venv/` with the exact versions pinned in `uv.lock`.

## Running code

- A script: `uv run python script.py`
- A marimo notebook: `uv run marimo edit notebook.py`
- To use the environment from an editor or Jupyter, select the interpreter at `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

## Adding a package

Run `uv add <package>` and commit the changed `pyproject.toml` and `uv.lock`, so everyone gets the same versions on their next `uv sync`.

Installed packages: numpy, scipy, matplotlib, scikit-image, opencv-python-headless, marimo.
