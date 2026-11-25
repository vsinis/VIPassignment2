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

## Running code

- A script: `python script.py`
- A marimo notebook: `marimo edit notebook.py`
- To use the environment from an editor, select the interpreter at `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

## Adding a package

Add it to `requirements.txt` with a minimum version, such as `pandas>=2.0`, and commit the file; the others run `pip install -r requirements.txt` again.

Installed packages: numpy, scipy, matplotlib, scikit-image, opencv-python-headless, marimo.
