# NumPy 2 migration: validation record

This records what was checked when the project moved to NumPy 2 (branch
`numpy2-migration`, 3 December 2026), how to rerun each check, and what
was left unchecked. Read it before changing a version in `install.sh`.

The scripts it refers to are in `scripts/numpy2_validation/`. They are
not part of the pytest suite.

## Result

On the stack below, the unmodified `install.sh`, GPU preprocessing,
inference with the released DALES checkpoints, `src/train.py` and
`src/eval.py` all ran on a 15 GB Tesla T4. The NumPy-facing CPU code
gives bit-identical outputs on NumPy 1.26.4 and NumPy 2.5.

Versions `install.sh` resolved on the GPU machine:

| Package | Version |
|---|---|
| python | 3.13.18 |
| numpy | 2.5.5 |
| torch | 2.8.0+cu129 |
| torch_geometric | 2.3.0 |
| torchmetrics | 0.11.4 |
| pytorch-lightning | 2.6.6 |
| numba | 0.68.1 |
| plotly | 7.2.0 |
| setuptools | 80.10.2 |

## Why each version is what it is

Every row was hit as a real failure during the migration, not read from
release notes.

| Constraint | Reason |
|---|---|
| Python is exactly 3.13 | `pycut-pursuit` 0.1.4 and `pygrid-graph` 0.0.4 publish wheels built against NumPy 2 only for Python 3.13. Their wheels for 3.10 to 3.12 are built against NumPy 1 and fail with `numpy.core.multiarray failed to import`; there is no source distribution. `torch-graph-components` requires Python below 3.14. |
| `torch_geometric==2.3.0` | With 2.8.1, `class Batch(PyGBatch, Data)` in `src/data/data.py` fails at import with a metaclass conflict. Versions in between were not tried. |
| `torchmetrics==0.11.4` | With 1.9, a private import in `src/metrics/` fails (`torchmetrics.utilities.imports._TORCHVISION_GREATER_EQUAL_0_8`, `torchmetrics.utilities.checks._check_same_shape`). |
| `setuptools<81` | torchmetrics 0.11.4 and the FRNN `setup.py` import `pkg_resources`, which setuptools 81 removed. |
| `plotly` unpinned | The old pin, 5.9.0, uses `np.bool8` at import, which NumPy 2 removed. |
| NumPy is not pinned | numba caps it: numba 0.68.1 allows NumPy below 2.6. A new numba release moves NumPy up on the next install. |
| `pip install --no-build-isolation` for FRNN, prefix_sum, TorchSparse | Their `setup.py` files import torch. Recent pip always isolates the build, where torch is absent. |
| torch has a ceiling | `torch_cluster` wheels stop at torch 2.11 and `torch_scatter` wheels at torch 2.12 (checked December 2026). |

## Code changes the migration needed

| File | Change | Why |
|---|---|---|
| `src/visualization/visualization.py` | `np.in1d` to `np.isin` | `np.in1d` does not exist in NumPy 2.5. |
| `src/datasets/s3dis.py` | `float(arr[np.where(...), 1])` to `float(arr[mask, 1].item())` | `float()` on an array with more than zero dimensions is a `TypeError` in NumPy 2.5. |
| `src/__init__.py` | sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` if unset | torch 2.6 changed `torch.load` to `weights_only=True`, which rejects the project's checkpoints because they pickle hydra partials as hyperparameters. |
| `src/utils/scatter.py` | `scatter_pca` runs `torch.linalg.eigh` in chunks of 4,096 | torch 2.8 regression, see below. Found only by the GPU run. |
| `install.sh` | the versions above, CUDA 12.6, 12.8 or 12.9, and a final check that fails if a NumPy-1-built extension was installed | |

`ruff check --select NPY201 src tests notebooks scripts` reports nothing
else.

## CPU checks

These compare a NumPy 1.26.4 environment against the NumPy 2 one on the
same machine. FRNN cannot build without CUDA, so `frnn_stub.py` replaces
it with a mock and the harness finds neighbours with `torch.cdist`.

| Check | What it covers | macOS arm64 (NumPy 2.5.5) | Linux x86_64 (NumPy 2.5.4) |
|---|---|---|---|
| `ab_check.py` in both environments, then `ab_compare.py` | pgeof features, cut-pursuit partition, numba helpers, `ConfusionMatrix`, confusion-matrix plots, plotly colour helpers, on a seeded 12,000-point cloud | 27 of 27 outputs bit-identical | 27 of 27 outputs bit-identical |
| `ab_check.py` with the other environment's HDF5 file | a `NAG` saved under one NumPy loads under the other | passes both ways | passes both ways |
| `viz_check.py` | `show()` builds a plotly figure; the error-highlight trace has the expected 241 points | passes | passes |
| `pytest tests/test_focal_loss.py tests/test_nag_select.py` | | 21 passed | 21 passed |
| Checkpoint with a pickled `functools.partial` hyperparameter | loads through `torch.load` and through Lightning's loader | passes | passes |

Compare outputs within one platform only. The partition has 125
superpoints on macOS and 126 on Linux, under both NumPy versions.

The macOS column was rerun on 4 December 2026 from the scripts' current
location, with the same results.

### Rerun

Build two environments. The NumPy 2 one comes from `install.sh`, or on a
machine without CUDA from its package list with CPU wheels:

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate
PKGS=$(sed -n '/^conda install pip/,/^pip install torch-graph-components/p' install.sh \
  | grep -E '^pip3? install' | grep -vE 'download.pytorch.org|data.pyg.org' \
  | sed -E 's/^pip3? install //; s/ --upgrade//' | tr '\n' ' ')
eval "uv pip install torch==2.8.0 torchvision pyg_lib torch_scatter torch_cluster \
  -f https://data.pyg.org/whl/torch-2.8.0+cpu.html $PKGS pytest"
```

The NumPy 1 baseline needs Python 3.11, where the NumPy-1-built wheels
exist:

```bash
uv venv --python 3.11 /tmp/venv-np1 && source /tmp/venv-np1/bin/activate
uv pip install "numpy<2" torch==2.8.0 torchvision torch_scatter torch_cluster pyg_lib \
  -f https://data.pyg.org/whl/torch-2.8.0+cpu.html torch_geometric==2.3.0 \
  torchmetrics==0.11.4 "setuptools<81" gitpython plyfile h5py colorhash seaborn numba \
  pytorch-lightning pyrootutils hydra-core hydra-colorlog hydra-submitit-launcher \
  "rich<=14.0" wandb open3d gdown torch-ransac3d pgeof pycut-pursuit pygrid-graph \
  torch-graph-components matplotlib plotly pandas scipy scikit-learn pytest \
  ipyfilechooser ipywidgets torch_tb_profiler
```

Then, from the repository root:

```bash
export PYTHONPATH=scripts/numpy2_validation:. MPLBACKEND=Agg
S=scripts/numpy2_validation; NP1=/tmp/venv-np1/bin/python; NP2=.venv/bin/python
h5() { $NP2 -c "import numpy as np; print(np.load('$1')['h5_path'])"; }

$NP2 $S/ab_check.py /tmp/np2.npz
$NP1 $S/ab_check.py /tmp/np1.npz "$(h5 /tmp/np2.npz)"   # also loads the NumPy 2 HDF5
$NP2 $S/ab_check.py /tmp/np2.npz "$(h5 /tmp/np1.npz)"   # also loads the NumPy 1 HDF5
$NP2 $S/ab_compare.py /tmp/np1.npz /tmp/np2.npz        # expect 27/27, exit code 0
$NP2 $S/viz_check.py
$NP2 -m pytest -p frnn_stub tests/test_focal_loss.py tests/test_nag_select.py \
  -q -p no:cacheprovider -o addopts=""
uvx ruff check --select NPY201 src tests notebooks scripts
```

`-o addopts=""` drops `--doctest-modules` from `pyproject.toml`, which
would import every module. `-p frnn_stub` is only needed without CUDA.

## GPU checks

Machine: Google Cloud `n1-standard-8` with one Tesla T4 (15 GB), Deep
Learning VM image `common-cu129-ubuntu-2404-nvidia-580` (Ubuntu 24.04,
driver 580.178.04, CUDA 12.9, gcc 13.3), Miniforge installed at
`~/miniconda3`.

| Check | Result |
|---|---|
| `./install.sh`, unmodified | exit 0 in about 14 minutes; prefix_sum and FRNN compiled |
| FRNN neighbour query on the GPU, `import src` | works |
| `pytest tests/test_focal_loss.py tests/test_nag_select.py` | 21 passed |
| `e2e_infer.py`: `pre_transform` on a 266,546-point window | 5.6 s; levels of 260,932, 11,155, 2,155 and 470 nodes; HDF5 round trip passes |
| `e2e_infer.py`: released `spt-2_dales.ckpt` loaded and run | OA 80.0; IoU ground 59.1, vegetation 51.9, buildings 72.8; no NaN |
| `src/train.py`, `dales_nano`, `datamodule.mini=True`, 4 epochs | exit 0: preprocessing, training, checkpoint save, test from the best checkpoint |
| `src/eval.py` from the checkpoint just trained | exit 0 |
| `src/eval.py` from released `spt-2_nano_dales.ckpt` | exit 0; OA 82.3; IoU ground 78.7, buildings 68.6, vegetation 29.0 |

### The data is a stand-in, not DALES

DALES is behind a request form, so the run used one public aerial LiDAR
tile: swisstopo swissSURFACE3D 2023, tile 2600-1199 (Bern), 11.5 million
points over 1 km². `make_standin_dales.py` cuts three 500 m crops and
writes them in DALES file format under the names of the three tiles
`MiniDALES` reads. It maps ASPRS classes to DALES labels: 2 to ground,
3, 4 and 5 to vegetation, 6 to buildings, everything else to unknown.

Read the numbers accordingly:

- The pretrained scores are zero-shot on another country's data with
  three of eight classes present. They show the pipeline produces
  sensible predictions. They say nothing about published accuracy.
- The 4-epoch model scores mIoU 2.2. That run only shows the training
  loop, checkpointing and evaluation execute.

### Rerun

After `./install.sh` and `conda activate spt`, from the repository root.
These are the commands that ran, with script paths changed to where the
scripts now live.

```bash
S=scripts/numpy2_validation
pip install "laspy[lazrs]" pytest          # neither is installed by install.sh

mkdir -p ~/spt-data && cd ~/spt-data
for c in spt-2_dales spt-2_nano_dales; do
  curl -fsSL -o $c.ckpt https://zenodo.org/api/records/8042712/files/$c.ckpt/content
done
curl -fsSL -o tile.zip https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2023_2600-1199/swisssurface3d_2023_2600-1199_2056_5728.las.zip
unzip -q tile.zip && cd -

python $S/make_standin_dales.py ~/spt-data/*.las data/dales
PYTHONPATH=. python $S/e2e_infer.py data/dales/raw/test/5080_54470_new.ply \
  ~/spt-data/spt-2_dales.ckpt /tmp/e2e.json

python src/train.py experiment=semantic/dales_nano datamodule.mini=True \
  trainer.max_epochs=4 trainer.check_val_every_n_epoch=2 logger=csv \
  hydra.run.dir=logs/np2-train
for ck in logs/np2-train/checkpoints/last.ckpt ~/spt-data/spt-2_nano_dales.ckpt; do
  python src/eval.py experiment=semantic/dales_nano datamodule.mini=True ckpt_path=$ck
done
```

`logger=csv` avoids the default Weights & Biases logger, which needs a
login. On the T4, `install.sh` took about 14 minutes and everything
from `make_standin_dales.py` onwards about two minutes.

## The `torch.linalg.eigh` regression in torch 2.8 and later

The first GPU run failed in `scatter_pca` with `CUDA out of memory.
Tried to allocate 25.28 GiB`, on a batch of about 260,000 3×3 matrices.
`eigh_bench.py` measured the cause on the T4, one torch build per
throwaway environment:

| torch | 10,000 matrices | 100,000 matrices | 1,000,000 matrices |
|---|---|---|---|
| 2.2.0+cu121, 2.6.0+cu126, 2.7.1+cu128 | 40 MiB | 402 MiB | 4,018 MiB |
| 2.8.0+cu126 | 1,271 MiB | cuSOLVER error | not reached |
| 2.8.0+cu128 | 2,589 MiB | cuSOLVER error | not reached |
| 2.8.0+cu129 | 2,589 MiB | asks for 25.28 GiB | asks for 252.83 GiB |
| 2.9.1, 2.10.0, 2.11.0 (+cu128) | 2,589 MiB | cuSOLVER error | cuSOLVER error |

From torch 2.8 the batched call goes through cuSOLVER's `XsyevBatched`
instead of `SsyevjBatched` and needs about 260 KB of workspace per
matrix, against about 4 KB before. The cuSOLVER error is
`CUSOLVER_STATUS_INVALID_VALUE` from `cusolverDnXsyevBatched_bufferSize`.

Chunk sizes on torch 2.8.0+cu129, 1,000,000 matrices:

| Chunk | Peak memory | Time |
|---|---|---|
| 4,096 (what `scatter_pca` uses) | 1,106 MiB | 0.15 s |
| 16,384 | 4,288 MiB | 0.12 s |
| 65,536 | asks for 16.57 GiB | fails |
| on CPU, 4 threads | none | 1.72 s |

Pinning torch 2.7.1 would also have avoided the failure. Chunking was
chosen because every later release has the regression. If a future torch
fixes it, the chunking costs nothing measurable and can stay.

## Failures that are not regressions

- `tests/test_configs.py::test_train_config` and `::test_eval_config`
  fail with `Unsupported interpolation type eval` on NumPy 1.26.4 and on
  NumPy 2.5.5 alike.
- `.github/workflows/test.yml` never runs: it triggers on `main`, the
  default branch is `master`, and it installs a `requirements.txt` that
  does not exist.
- Importing `src` prints a `pkg_resources` deprecation warning from
  torchmetrics 0.11.4.

## Not tested

- The old stack (Python 3.8, torch 2.2) on the same GPU input, so
  old-against-new equality is shown only for the CPU checks above.
- Real DALES, S3DIS, KITTI-360 or ScanNet data, and full-size tiles on
  an 11 GB card.
- `tests/test_train.py`, `tests/test_eval.py` and `tests/test_sweeps.py`.
- The optional TorchSparse build in `install.sh`.
- The `panoptic` and `partition` experiments, and the notebooks.
- CUDA 12.6 and 12.8 end to end. Their wheels exist and `eigh_bench.py`
  ran on torch 2.8.0 built for each, but `install.sh` ran only on 12.9.
