# Workflow options

Options for organising the group's work to avoid git conflicts, for the group to decide on. Nothing here is in effect until the README changes.

The assignment asks for "one main file that we can run to reproduce all results", which "may call additional" files.

## How to handle a conflict under the current rules

The README rules (pull with `git pull --rebase` before starting and before pushing, small commits, each person in their own task section, `report.tex` edited only in Overleaf) keep conflicts rare. When `git pull --rebase` stops on one:

1. Run `git status` to see the conflicting files and find the `<<<<<<<`, `=======` and `>>>>>>>` markers.
2. Resolve by file:
   - Your own task section in `assignment2.py`: merge both versions by hand.
   - The shared setup cell or the 1D kernel plots: ask the other person which version to keep.
   - `report.tex`: keep the remote version with `git checkout --ours report.tex` (during a rebase "ours" is the remote side) and make changes in Overleaf.
   - A figure in `figures/`: regenerate it by running the notebook.
3. Check with `python assignment2.py` that the notebook still runs; marimo refuses to run a variable defined in two cells.
4. Run `git add <files>` and `git rebase --continue`, then push. `git rebase --abort` returns to the state before the pull.

## Options

### 1. Keep working on `main` (current rules)

Nothing changes. Conflicts stay small if everyone pulls and pushes often.

### 2. One branch per task, merged through pull requests

Adds review before merging. Overlaps build up on each branch and surface together at merge time, and figures reach Overleaf only after the merge, since Overleaf syncs with `main`. Needs a new workflow section in the README.

### 3. `main` plus optional personal branches

Small finished changes go straight to `main`. Unfinished work goes on a personal branch such as `name/canny`, which can be pushed as a backup and is brought back within a day or two:

```sh
git switch name/canny
git pull --rebase origin main
git switch main
git pull --rebase
git merge --ff-only name/canny
git push
git branch -d name/canny   # and git push origin --delete name/canny if pushed
```

If `--ff-only` refuses, `main` moved in the meantime: repeat the first two lines. Costs one README rule and the time limit.

### 4. Split the code into files (recommended)

- `common.py`: shared helpers (`load_gray`, `show`, the synthetic image), changed only after telling the others.
- One module per task, edited only by its owner: `gaussian.py`, `gradient.py`, `laplacian_gaussian.py`, `canny.py`.
- `assignment2.py` stays the main marimo notebook, with one short section per task that imports its functions, runs them and saves figures to `figures/`.
- `auto_reload = "lazy"` under `[tool.marimo.runtime]` in `pyproject.toml` makes marimo mark cells stale when an imported module changes.

Removes most conflicts, since people stop sharing lines; conflicts remain possible only in `common.py` and the notebook sections. Costs moving the setup code now, creating the task files and rewriting the README sections "The notebook" and "Working together". One marimo notebook per task would also split the work but leaves no single main file.

Recommendation: option 4, done while the notebook is still mostly empty, without personal branches on top.
