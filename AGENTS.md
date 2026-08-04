# AGENTS.md

## Cursor Cloud specific instructions

This repo is a machine-learning portfolio: four independent Python projects under
`projects/`, each with its own pinned dependencies. Some pins conflict across
projects (e.g. `numpy`/`scikit-learn` versions), so each project has its own
`.venv` — do **not** try to share one environment across projects.

### Environment
- The startup update script creates a per-project `.venv` and installs each
  project's dependencies. Use `<project>/.venv/bin/python` to run scripts (no
  need to `source activate`).
- `python3.12-venv` is a system package required for `python3 -m venv`; it is
  already installed in the VM snapshot, so it is intentionally not in the update
  script.
- The RNN project has no `requirements.txt`; the update script installs the
  CPU-only PyTorch wheel (`--index-url https://download.pytorch.org/whl/cpu`)
  plus `pandas numpy scikit-learn`. `rnn_eeg_binary.py` forces `device="cpu"`,
  so the CPU build is correct.

### Running the projects
Each script reads its dataset via a **CWD-relative** path (except LDA, which is
`__file__`-relative), so run every project **from its own directory**:

| Project | Run command (from project dir) |
|---|---|
| `breast-cancer-linear-discriminant-analysis` | `.venv/bin/python src/lda.py` |
| `breast-cancer-mlp-sklearn` | `.venv/bin/python src/main.py` |
| `naivebayes-implementation` | `.venv/bin/python src/main.py` |
| `rnn-for-seizure-prediction` | `.venv/bin/python rnn_eeg_binary.py` |

### Notes / gotchas
- There is no lint config and no automated test suite. "Build/run" verification =
  running the script and checking printed metrics against each project's README.
- Running `rnn_eeg_binary.py` overwrites the tracked `binary_results.json`
  (full run is ~25s on CPU). Revert it (`git checkout -- binary_results.json`)
  unless you intend to commit updated results. Set `QUICK_MODE = True` near the
  top of the script for a 2-epoch smoke run.
- The root `.gitignore` looks malformed (it contains a literal `cat >> ... EOF`
  heredoc) but still functions: the `.venv/`, `__pycache__/`, `*.pyc` patterns
  inside it are valid, so all `.venv` dirs are correctly ignored.
