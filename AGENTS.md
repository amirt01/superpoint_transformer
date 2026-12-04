# Notes for coding agents

- The environment is defined only by `install.sh`. Several versions in
  it are held where they are by failures that show up at import or on
  the GPU, not at install time. Before changing one, read
  [docs/numpy2_validation.md](docs/numpy2_validation.md): it lists the
  reason for each, what was tested on that stack, and the commands to
  rerun the checks.
- Without CUDA, `import src` fails on FRNN. Put
  `scripts/numpy2_validation` on `PYTHONPATH` and load `frnn_stub`
  first (`pytest -p frnn_stub`).
- Run tests with `-o addopts=""`. Two tests in `tests/test_configs.py`
  fail under NumPy 1 and NumPy 2 alike; `tests/test_focal_loss.py` and
  `tests/test_nag_select.py` should give 21 passed.
- CI does not run. Verify changes yourself and say what you ran.
