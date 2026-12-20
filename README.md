# Bounding-box trajectory reconstruction with missing detections

This linear-algebra project reconstructs a single object's bounding box from
noisy detections when some frames are missing. It compares four estimates of
the same constant-velocity model:

- **Block Cholesky** solves the offline weighted least-squares normal equations
  using their block-tridiagonal structure.
- **Dense QR** solves the whitened batch least-squares problem and is retained
  as a reference for small tracks.
- **RTS smoother** runs a Kalman filter forward and a Rauch–Tung–Striebel
  smoothing pass backward.
- **Causal Kalman** uses only observations up to the current frame; it is
  intentionally not expected to match the offline estimates.

The batch estimators should agree on identical inputs. Agreement validates
their implementations against the stated model; it does not prove that the
model or noise settings describe real detector errors.

For the solver derivation, experiment results, and project status, see
[PROJECT_GUIDE.md](./PROJECT_GUIDE.md) and [math.md](./math.md).

## Visual example

![Synthetic trajectory with withheld measurements and offline versus causal estimates](assets/trajectory_reconstruction_demo.gif)

This deterministic synthetic illustration shows why an offline smoother can
use later observations to bridge a gap while a causal filter cannot. It is not
footage or detector output from either dataset. Regenerate it with
`uv run python assets/generate_reconstruction_demo.py`.

## Model and experiment protocol

Each box `[cx, cy, w, h]` is split into two independent channels: centre
`(cx, cy)` and size `(w, h)`. Each channel has state
`[position_1, position_2, velocity_1, velocity_2]`, a constant-velocity
transition, continuous-white-acceleration process noise, and position-only
measurements. The first observed frame initializes the prior once. Later
missing detections omit only their measurement term; motion terms remain.

The annotated boxes are retained as ground truth. The experiment runner
creates independent seeded Gaussian measurement noise and random or
Gilbert–Elliott burst dropouts, then gives the same observations and mask to
each estimator. This is a controlled reconstruction study, **not an
object-detector evaluation**. See [math.md](./math.md) for the objective and
[PROJECT_GUIDE.md](./PROJECT_GUIDE.md) for the solver derivation, defence
notes, current results, and remaining submission checklist.

## Install

The project declares Python `>=3.14` and uses `uv`:

```bash
uv sync
uv run pytest -q
```

## Quick example: reconstruct a missing observation

This small example runs without any dataset. A missing measurement is two
`NaN` values for the batch estimators and `None` for the causal filter:

```python
import numpy as np
from kalman_filter import KalmanFilter
from trajectory import (
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)

observations = np.array([
    [100.0, 80.0],
    [102.0, 80.5],
    [np.nan, np.nan],
    [106.0, 81.5],
])
dt = np.full(len(observations) - 1, 1 / 25)
settings = dict(
    measurement_std=2.0,
    acceleration_spectral_density=20.0,
    initial_velocity_std=50.0,
)

block = solve_batch_block_cholesky(observations, dt, **settings)
qr = solve_batch_dense_qr(observations, dt, **settings)
rts = rts_smoother(observations, dt, **settings)
np.testing.assert_allclose(block, qr, rtol=1e-8, atol=1e-8)
np.testing.assert_allclose(block, rts, rtol=1e-8, atol=1e-8)

measurements = [
    row if np.isfinite(row).all() else None for row in observations
]
causal, _ = KalmanFilter(
    observations[0], sigma=2.0, qc=np.diag([20.0, 20.0])
).run(measurements, dt)
print("offline estimate at missing frame:", block[2, :2])
print("causal estimate at missing frame:", causal[2, :2])
```

The batch methods use the later observation to reconstruct the missing
position (about `[103.76, 80.94]` here); the causal filter cannot see it yet.
Each estimate is for one two-coordinate channel. For a bounding box, run the
same model separately for center `(cx, cy)` and size `(w, h)`.

Keep dataset files and videos/results generated from dataset frames out of
Git. The small synthetic illustration above is intentionally versioned.
Repository-root `M0703/` and `UAV-benchmark-MOTD_v1.0/` directories are
ignored.

## UA-DETRAC experiment

The runner supports both UA-DETRAC XML annotations and the MATLAB
`gtInfo` annotations. For MAT files, target IDs are 1-based columns; zero-sized
boxes mark frames where that target is absent. Supply local paths explicitly:

```bash
uv run python src/kf_vs_qr.py \
  --annotations /path/to/DETRAC-Test-Annotations-MAT/MVI_39031.mat \
  --images /path/to/DETRAC-Images/MVI_39031 \
  --targets 2 21 25 \
  --seeds 42 43 44 \
  --render-target 25
```

The default output directory is `~/Downloads/LA_DS_DETRAC_results/`. It
contains:

- `per_run_results.csv`: metrics and two-channel runtime for each
  target/seed/dropout/method;
- `per_frame_results.csv`: per-frame center/size errors and IoU;
- `summary.csv`: means and standard deviations across runs;
- `EXPERIMENT_NOTES.md`: protocol caveats;
- one overlay video per dropout mode for the selected target and first seed.
Dense QR is skipped for tracks longer than 1,000 frames by default; adjust
this safety limit with `--dense-qr-max-frames` if the reference solve is
feasible for your machine and track length.

Plot a run's per-frame errors and the aggregate comparison:

```bash
uv run python src/plot_kf_qr_errors.py \
  --input ~/Downloads/LA_DS_DETRAC_results/per_frame_results.csv \
  --target 4 --mode bursty --seed 42
uv run python src/summary_iou_error.py \
  --input ~/Downloads/LA_DS_DETRAC_results/per_run_results.csv
```

The single-object interactive replay is also configurable:

```bash
uv run python src/detrac_test.py \
  --annotations /path/to/MVI_39031.mat \
  --images /path/to/MVI_39031 \
  --target 4 --gap-length 120
```

## UAVDT M0703 annotated-video study

M0703 is UAVDT-Benchmark-M, not UA-DETRAC. The current local dataset layout
is expected at:

```text
~/Downloads/UAV-benchmark-M/M0703/
~/Downloads/UAV-benchmark-MOTD_v1.0/GT/M0703_gt.txt
```

Run the one-track demonstration and generate two overlay videos:

```bash
uv run python -m trajectory.uavdt_demo
```

The default is track 44, seed 42, 30 fps, 5 px measurement noise, and 30%
random/bursty dropouts. The generated `~/Downloads/LA_DS_M0703_results/`
contains `M0703_track44_random.mp4`, `M0703_track44_bursty.mp4`, metrics,
per-frame results, and run settings.

For repeated accuracy results over multiple fully annotated tracks and seeds,
run:

```bash
uv run python -m trajectory.run_uavdt_study \
  --target-ids 1 4 8 44 \
  --seeds 42 43 44 \
  --output ~/Downloads/LA_DS_UAVDT_study
```

To render a video pair for one selected run, add
`--render-target 44 --render-seed 42`. This optional study also uses annotated
ground truth with simulated noise/dropouts; it does not run YOLO or measure
detector-generated boxes.

## Scaling and numerical behavior

Benchmark the structured methods over increasing track lengths; dense QR is
limited to small reference cases:

```bash
uv run python -m trajectory.scaling_benchmark \
  --lengths 100 1000 10000 50000 \
  --dense-max-frames 64 \
  --output ~/Downloads/LA_DS_solver_benchmark
```

The output contains timing, traced peak-allocation estimates, whitened-design
conditioning, and NumPy/LAPACK dtype support. Dense QR at one million frames
is not attempted: a single dense float64 `4T × 4T` matrix would require about
128 TB. A million-frame run of the structured methods completed locally; see
[PROJECT_GUIDE.md](./PROJECT_GUIDE.md) for measured runtime and traced memory.
The block solver currently promotes inputs to float64; integer inputs are not
a meaningful numerical precision.

## Current limitations

- The constant-velocity model cannot fully represent turning or sudden
  acceleration, and estimated widths/heights are not constrained positive.
- Synthetic Gaussian noise/dropouts applied to annotations are not real
  detector output. A detector-based evaluation would be a separate experiment.
- Video frame rate must match the selected dataset; M0703 currently uses an
  explicit 30 fps assumption.
- UA-DETRAC paths and data are user-local. Configure them with the runner
  arguments; do not commit dataset files or generated results.
