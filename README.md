# Bounding-box trajectory reconstruction with lost frames

Repository: https://github.com/VerruckterWissenschaftler/LA_DS_project

Linear-algebra project: reconstruct the bounding box of a tracked vehicle from noisy detections
when some frames have no detection. Two estimators are compared on the same data:

- **QR least squares** (batch): the whole track is stacked into one weighted least-squares problem,
  whitened with the Cholesky factor of the noise covariance, and solved with a QR factorisation.
- **Kalman filter** (causal): the same constant-velocity model, run frame by frame, using only past
  measurements.

Data: UA-DETRAC annotations and frames (sequence `MVI_39031`). Lost frames come from a dropout model
in `la-code` (random and bursty).

## Current implementation

**Model.** Each box channel has a constant-velocity state `[p1, p2, v1, v2]`:

- position channel: `(cx, cy)` = box centre;
- size channel: `(w, h)` = box width and height.

Dynamics: `x_k = A(dt) x_{k-1} + w_k`, with `A(dt) = I + F·dt` (exact, because `F² = 0`) and
process noise `Q(dt, Qc)`. Measurement: the first two state components, with variance `sigma²`.
The prior is the first measured value, zero velocity, velocity std 50 px/s.

**Lost frames.** Frames with no detection, or in a dropout burst, get no measurement row. The
dynamics rows stay, so their states are still estimated from the motion model and the
measurements on either side.

**Dropout models** (`la-code/bboxrecon/dropout.py`):

- `random`: independent misses with probability 0.3.
- `bursty`: Gilbert–Elliott bursts with missing rate 0.3 and mean burst length 8.

**Settings.** `sigma = 5` px and `Qc = diag(50, 50)` for both methods.

**Metrics.** Pixel error of the box centre, width and height error, and IoU between the predicted
and recorded boxes.

### Files

| File | Purpose |
|---|---|
| `src/detrac_test.py` | DETRAC XML loader, IoU, single-object tracker and replay overlay |
| `src/la_utils.py` | Matrix construction (`construct_H`, `construct_W`, `construct_z`), QR and Cholesky solvers, `drop_measurements` |
| `src/kalman_filter.py` | `KalmanFilter` class: `predict`, `update`, `run` |
| `src/kf_vs_qr.py` | Runs both methods on 10 targets × 2 dropout modes, writes videos and `results.csv` |
| `src/plot_kf_qr_errors.py` | Per-run error plots (position, width, height) |
| `src/summary_iou_error.py` | Average IoU and pixel error over all runs |
| `la-code/` | Dropout models and synthetic data generator (separate project) |
| `outputs/kf_vs_qr/` | Videos, GIFs, plots and `results.csv` |

## Install (uv)

This project uses [uv](https://docs.astral.sh/uv/) and requires Python 3.14 (see `.python-version`).

```powershell
# install uv once (Windows PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# from the project folder: create .venv and install the locked dependencies
uv sync
```

Dependencies are listed in `pyproject.toml` and pinned in `uv.lock`: numpy, scipy, opencv-python and
matplotlib. To add a package, use `uv add <name>`. Run scripts with `uv run`, which uses the project
environment, for example `uv run python src/kf_vs_qr.py`.

**Data paths.** The DETRAC annotation and image paths are set at the top of `src/detrac_test.py`
(`DETRAC_XML`, `DETRAC_IMG_DIR`). The `la-code` dropout path is set in `src/kf_vs_qr.py`
(`_DROPOUT_PATH`). Change them if your dataset is somewhere else.

## Run

```powershell
cd src
uv run python kf_vs_qr.py            # 20 runs: CSV + videos in outputs/kf_vs_qr/
uv run python plot_kf_qr_errors.py   # per-run error plots (position, width, height)
uv run python summary_iou_error.py   # average IoU and pixel error over all runs
uv run python detrac_test.py         # single-target replay (needs a display)
```

## Examples

Each GIF is about 4.5 s, cut from the full video of one run. Green is the recorded centre, blue
is the Kalman estimate, and red is the QR estimate. The red `gap` label marks frames with no
detection.

| Target 1, bursty | Target 8, bursty | Target 4, random |
|---|---|---|
| ![target 1 bursty](outputs/kf_vs_qr/gifs/t1_bursty.gif) | ![target 8 bursty](outputs/kf_vs_qr/gifs/t8_bursty.gif) | ![target 4 random](outputs/kf_vs_qr/gifs/t4_random.gif) |

Full videos: `outputs/kf_vs_qr/kf_vs_qr_t{ID}_{mode}.mp4` (20 files).

## Results

Over all 20 runs (10 targets × 2 dropout modes), the QR estimate is more accurate than the Kalman
filter on average:

| Method | Mean pixel error (px) | Median pixel error (px) | Mean IoU | Median IoU |
|---|---|---|---|---|
| QR least squares | 1.54 | 0.94 | 0.88 | 0.89 |
| Kalman filter | 3.18 | 1.23 | 0.83 | 0.87 |

![average IoU and pixel error](outputs/kf_vs_qr/plots/average_iou_pixel_error.png)

The plot averages the per-frame pixel error and IoU over all runs, aligned by frame offset from the
start of each track. The band is ±1 standard deviation across runs.

Per-run results are in `outputs/kf_vs_qr/results.csv`. Summary tables for position, width and height
are in `LA/interim/interim_2.tex`, outside this project folder.

## Limitations

- The Kalman filter is causal, so it has no information after a burst. Its errors grow across long
  bursts. QR uses both sides of a gap and is more accurate on lost frames.
- The motion model is constant velocity. Vehicles that change speed or direction inside a gap are
  not followed well by either method.
- Errors are large in the first few frames for both methods, before velocity is learned from data.
- The runtime comparison is for this data size only. The dense QR solve takes about 1 s per track,
  against about 15 ms for the filter.
