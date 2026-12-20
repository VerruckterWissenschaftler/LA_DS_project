# Project guide: offline trajectory reconstruction

This guide explains the local implementation, the mathematical choices behind it, and how to present the contribution. The package solves one two-coordinate trajectory at a time; run it once for the box centre and once for width/height. This solver work is not yet integrated with the previously reviewed public-main UA-DETRAC/QR-versus-forward-Kalman experiment, and the final report remains follow-up work.

## 1. Contribution scope and project status

The bounded contribution in this worktree is:

1. assemble the weighted least-squares problem as block-tridiagonal normal equations;
2. solve those equations with a block-Cholesky factorization without making a dense trajectory matrix;
3. validate the solution against dense QR and an RTS smoother using the same model and observations;
4. document the derivation, implementation, tests, and limitations.

This is distinct from the project work previously checked on the public `main`: that work compares dense batch QR with a **forward-only** Kalman filter and includes the UA-DETRAC/dropout experiment. The block solver and RTS code described here are local work and should be integrated with the classmate's latest changes after they arrive. Do not treat this guide or the local tests as evidence that the full dataset experiment, runtime study, or final report is complete.

The tests verify solver correctness and estimator equivalence on controlled inputs. A separate M0703 pilot now evaluates one annotated UAVDT track after simulated noise and dropouts. It is not detector-generated input or a broad accuracy study; its single-run timings do not demonstrate runtime scaling.

## 2. Problem and model

At each frame, a bounding box is

```text
[center_x, center_y, width, height]
```

We split it into two channels:

- centre: `(center_x, center_y)`;
- size: `(width, height)`.

Each channel has state

```text
x_t = [position_1, position_2, velocity_1, velocity_2]
```

For elapsed time `dt`, position advances by velocity:

```text
x_t = A(dt) x_(t-1) + process_noise
y_t = H x_t + measurement_noise
```

`H` observes the two position components only. `Q(dt)` models independent continuous white acceleration in the two coordinates. `R` represents the assumed detection noise. See [math.md](./math.md) for the full equations.

The model is linear-Gaussian. It assumes positive, fixed noise settings for a run and does not constrain estimated widths or heights to remain positive. Those are model limitations to mention in a report.

## 3. Important frame-zero convention

The first frame must be observed. Its detection initializes the prior mean as
`[y_0, 0, 0]`; the prior position variances equal the measurement variances, and the velocity variances use `initial_velocity_std**2`. **The first detection is used once in this prior, not again as a separate measurement factor.**

Every later observed frame adds a measurement factor. A missing later frame is represented by `[nan, nan]`: its measurement factor is omitted, but its state and both neighboring motion factors remain. This is what lets the offline solvers interpolate through gaps using measurements on either side.

## 4. What the code does

- [src/trajectory/models.py](./src/trajectory/models.py) defines the transition/observation matrices and the continuous-acceleration process covariance.
- [src/trajectory/reconstruction.py](./src/trajectory/reconstruction.py) validates a trajectory input, assembles weighted block normal equations, solves them by block Cholesky or dense QR, and implements the RTS smoother.
- [src/trajectory/block_cholesky.py](./src/trajectory/block_cholesky.py) factors an already assembled symmetric positive-definite block-tridiagonal matrix and solves it without building a dense matrix.
- [src/trajectory/__init__.py](./src/trajectory/__init__.py) exports the package API.
- [tests/test_block_cholesky.py](./tests/test_block_cholesky.py) checks the generic block solver against dense QR and checks its residual and input errors.
- [tests/test_reconstruction.py](./tests/test_reconstruction.py) checks the integrated batch solvers against RTS on identical noisy observations with full, isolated-missing, and burst-gap masks.
- [tests/test_models.py](./tests/test_models.py) checks the constant-velocity transition matrix.

## 5. How the batch system becomes block-tridiagonal

The objective has an initial-state prior, one motion residual per transition, and one measurement residual per observed frame after frame zero:

```text
prior:       x_0 - mean_0
motion:      x_t - A_t x_(t-1)
measurement: y_t - H x_t
```

Each residual is weighted by its covariance. A prior or measurement touches one state; a motion residual touches two neighboring states. After accumulating the weighted least-squares normal equations, only the diagonal and immediately adjacent state blocks can be nonzero:

```text
[ D_0  E_1ᵀ    0      0   ... ]
[ E_1   D_1   E_2ᵀ    0   ... ]
[  0    E_2    D_2   E_3ᵀ ... ]
```

`build_block_normal_equations(...)` returns a `BlockTridiagonalSystem`:

- `diagonal_blocks[t]` is `D_t`, shape `(T, 4, 4)`;
- `lower_blocks[t]` is `E_(t+1)`, shape `(T-1, 4, 4)`;
- `rhs[t]` is the four-value right-hand-side block.

The upper blocks are defined as the transposes of the lower blocks. This representation is also why a missing detection is straightforward: it adds no diagonal measurement contribution, while the temporal motion structure remains intact.

## 6. The three estimators

All three public estimators take the same inputs:

```python
observations       # shape (T, 2); [nan, nan] marks a missing frame
time_steps         # shape (T - 1); positive elapsed times
measurement_std    # positive scalar or two standard deviations
acceleration_spectral_density  # positive scalar or two densities
initial_velocity_std           # positive scalar; defaults to 50
```

Example:

```python
import numpy as np
from trajectory import (
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)

y = np.array([[100.0, 80.0], [np.nan, np.nan], [104.0, 79.0], [106.0, 79.5]])
dt = np.full(len(y) - 1, 1 / 25)
settings = dict(
    measurement_std=(2.0, 2.0),
    acceleration_spectral_density=(20.0, 20.0),
    initial_velocity_std=50.0,
)

x_block = solve_batch_block_cholesky(y, dt, **settings)
x_qr = solve_batch_dense_qr(y, dt, **settings)
x_rts = rts_smoother(y, dt, **settings)
np.testing.assert_allclose(x_block, x_qr, rtol=1e-8, atol=1e-8)
np.testing.assert_allclose(x_block, x_rts, rtol=1e-8, atol=1e-8)
```

From the repository root, run a saved copy of this example with
`PYTHONPATH=src ./.venv/bin/python example.py` so Python can import the `src`-layout package.

Each result has shape `(T, 4)`. It estimates one channel's positions and velocities; it is not itself a four-coordinate bounding-box result. Run it separately on centre and size observations, then combine the estimated positions into `[cx, cy, w, h]`.

### Block Cholesky

The block factor has diagonal blocks `C_t` and subdiagonal blocks `B_t`, so
`A = L Lᵀ`, where `A` is the block-tridiagonal normal matrix. For the matrix
above:

```text
C_0 C_0ᵀ = D_0
B_t C_(t-1)ᵀ = E_t
C_t C_tᵀ = D_t - B_t B_tᵀ
```

Here, `B_t` is the lower block of `L` at row `t`, column `t-1`. The right
side of the final equation is the Schur complement left after eliminating
previous states. In implementation order, for each block `t`:

1. Start with `S_t = D_t`. For `t > 0`, update it to
   `S_t = D_t - B_t B_tᵀ`.
2. Factor the Schur complement: `C_t = chol(S_t)`.
3. If another block follows, solve
   `C_t B_(t+1)ᵀ = E_(t+1)ᵀ` for the next lower factor. This is a linear
   solve, not a matrix inverse.
4. Solve `L z = rhs` from the first frame to the last, then solve
   `Lᵀ x = z` from the last frame to the first.

The implementation applies Cholesky to each small Schur complement and uses
linear solves for both substitutions. It never forms the full `4T × 4T`
normal matrix. With state-block size `d`, factorization and solves take
`O(T d³)` time and `O(T d²)` storage. Here `d=4` is fixed, so the structured
solver scales linearly with the number of frames.

The solver rejects malformed or non-finite inputs and reports which Schur
block failed if the system is not positive definite. In this application,
the positive-definite prior and process covariances make the full normal
matrix positive definite even when later frames have no detections.

### Dense QR reference

The reference builds the full whitened residual matrix and explicitly factors it with `numpy.linalg.qr`, then solves the triangular system. Whitening uses each covariance's Cholesky factor. This is easy to validate against but uses quadratic memory and substantially more work as the trajectory grows. QR is deliberately kept as the small-problem reference; forming normal equations for block Cholesky can be less numerically stable on poorly conditioned problems.

### RTS smoother

RTS first runs a forward Kalman filter, saving filtered and predicted states/covariances. It then walks backward, using each next-frame prediction to refine the earlier state. Unlike a forward-only filter, the smoothed estimate can use observations after a gap. It uses the same transition, `Q`, `R`, initial prior, and missing-data convention as the batch solvers.

### Cost and numerical trade-offs

For `T` frames and fixed state size `d=4`, the two structured methods—the
block solver and RTS—have linear cost and storage in `T`. Dense QR materializes
a matrix with a number of rows and columns proportional to `T`, so it uses
quadratic memory and cubic work in the general dense implementation. QR is
usually more numerically stable than solving normal equations; block Cholesky
trades some of that stability for exploiting the sparse structure. That is why
QR is valuable as an independent small-problem reference even though it is
not the scalable method.

## 7. How to defend the equivalence tests

Run:

```bash
./.venv/bin/pytest -q
```

The tests build controlled trajectories with variable time steps and
measurement noise, then feed exactly the same observations and masks to the
estimators. The integrated tests assert that block Cholesky, dense QR, and RTS
agree to `1e-8` relative/absolute tolerance and that the block solution
satisfies the normal equations. They include no gaps, isolated gaps, and
consecutive gaps. A one-frame test verifies the initialization observation is
not double-counted. Other tests cover invalid time intervals, partial missing
coordinates, malformed block shapes, and non-positive-definite input.

These are **equivalence and implementation tests**, not an accuracy study:
agreement proves the methods solve the same stated model on these cases, not
that the model matches real vehicle motion or that the parameter settings are
well calibrated. `test_block_cholesky.py` also constructs a whitened dense-QR
reference for a small weighted trajectory and checks the block solver's
normal-equation residual. The integrated QR and RTS paths share the model
preparation and noise assumptions, so their agreement does not independently
validate those assumptions.

The four-frame, 25-fps example above currently gives a maximum absolute difference of about `5.33e-9` between the three state estimates on this machine.

### Short defense explanation

> I model each box channel as position and velocity in a linear-Gaussian
> constant-velocity system. The offline estimate minimizes weighted motion,
> measurement, and initial-prior residuals over the whole track. Because each
> motion residual connects only neighboring frames, the normal matrix is
> block tridiagonal. I implemented Cholesky elimination on its small blocks,
> so it avoids storing a dense trajectory matrix. I validate it against dense
> QR on the same least-squares problem and against RTS, which computes the
> same smoothed mean using a forward/backward filtering approach. The current
> tests validate numerical equivalence. A separate one-track M0703 pilot
> measures reconstruction against the original annotations after simulated
> corruption; multi-track accuracy and runtime-scaling experiments remain.

Useful defense questions and answers:

- **Why is the batch matrix sparse?** Every motion residual connects only adjacent frames; each measurement affects only one frame.
- **Why does the block solver scale linearly?** It eliminates one fixed-size state block at a time and never constructs the dense trajectory matrix.
- **What is a Schur complement doing here?** It is the smaller matrix left for the current state after the preceding states have been eliminated. Cholesky factors that remaining system before moving to the next frame.
- **Why keep dense QR?** It is an independent, understandable reference for small cases and can expose assembly or indexing mistakes.
- **Why must RTS match the batch result?** For the same linear-Gaussian model, observations, and prior, both compute the same posterior state mean; they simply exploit different computation orders.
- **Does an equivalence test show the reconstruction is accurate?** No. It checks that implementations agree under the chosen model. Accuracy needs separate synthetic ground truth and real-data evaluation.
- **What are the caveats?** Normal equations can magnify conditioning problems; noise values are assumptions; the current model has no box-size positivity constraint; real-video appearance changes may violate constant velocity.

## 8. M0703 annotated-sequence pilot

The pilot uses UAVDT sequence M0703, track ID 44, which has a valid annotation
on all 683 frames. The MOT-format source is
`~/Downloads/UAV-benchmark-MOTD_v1.0/GT/M0703_gt.txt`; matching images are in
`~/Downloads/UAV-benchmark-M/M0703`. The annotation's first six fields are
frame, target ID, left, top, width, and height. Keep the original boxes as
ground truth; the runner makes separate noisy/dropout observations.
The complete reader, noise/dropout generation, scoring, and video-rendering
workflow is in [src/trajectory/uavdt_demo.py](./src/trajectory/uavdt_demo.py).

Run from the repository root:

```bash
PYTHONPATH=src uv run python -m trajectory.uavdt_demo
```

By default, the script uses track 44, seed 42, independent Gaussian
measurement noise with standard deviation 5 px, a 30% target missing rate,
mean burst length 8 frames, a 30 fps time assumption, process-noise density
50, and initial velocity standard deviation 50 px/s. It runs random and
Gilbert-Elliott bursty masks, retaining the first observation to initialize
the prior. It reconstructs centre and size separately with block Cholesky,
dense QR, and RTS, then scores every estimate against the untouched
annotations. The raw noisy-detection baseline is scored only where a
detection is present.

The generated files are in `~/Downloads/LA_DS_M0703_results/`:

- `M0703_track44_random.mp4` and `M0703_track44_bursty.mp4`: original frames
  with ground truth (green), noisy detections (cyan/orange), and block
  Cholesky estimates (red).
- `metrics.png`: center RMSE and IoU on observed and artificially dropped
  frames.
- `summary.csv` and `per_frame_metrics.csv`: aggregate and per-frame results.
- `results.md` and `run_info.json`: presentation summary and reproducibility
  settings.

Results from the fixed seed:

| Dropout | Dropped frames | Raw visible center RMSE / IoU | Block center RMSE observed / dropped | Block IoU dropped |
|---|---:|---:|---:|---:|
| Random | 197 / 683 (28.8%) | 7.080 px / 0.7007 | 1.980 / 2.134 px | 0.8956 |
| Bursty | 194 / 683 (28.4%) | 6.883 px / 0.7070 | 1.939 / 1.908 px | 0.9086 |

Dense QR and RTS agree with block Cholesky to a maximum state difference of
about `1.6e-8`. This is expected: under the same linear-Gaussian model, they
estimate the same offline posterior mean. It validates the structured solve,
not independent superiority over those estimators. On this one run, the two
channel solves took about 73 ms for block Cholesky, 3.1 s for dense QR, and
46 ms for RTS in the random case. Treat these as illustrative timings, not a
runtime benchmark.

**Interpretation limit:** M0703 boxes are ground-truth annotations with
simulated noise and missing detections. This does not evaluate a detector, and
one track/seed is not enough for a general accuracy claim. The 30 fps time
step is an explicit assumption; confirm it against the classmate's chosen
protocol before final submission. Dataset folders are local-only and ignored
by Git.

## 9. Classmate feedback and response

On 2026-12-20, the classmate suggested adding an RTS smoother if it was not
already implemented; timing and measuring memory on very large problems
(approximately \(10^6\)); considering COO sparse matrices; comparing
conditioning, accuracy, and runtime across float16/32/64/128 and integer
types; and optionally recording a custom video and running a detector. They
also noted that UA-DETRAC should be sufficient and that `main` already has
scripts to run it and generate synthetic missing detections.

**What is already addressed locally:** `rts_smoother` is implemented and
tested against batch QR and block Cholesky; M0703 has a reproducible
one-track, controlled-noise/dropout pilot. The local work still needs
integration with the classmate's current `main` scripts. No million-frame
benchmark, conditioning study, or dtype comparison has been completed.

**Technical scope notes:**

- At \(10^6\) frames, a dense trajectory matrix is not a practical
  experiment: with four states per frame, even one dense float64 square
  matrix would require about 128 TB, before factorization workspace. Do not
  attempt dense QR at that size. Benchmark dense QR only on small tracks;
  benchmark the block solver and RTS on increasing sizes, and test a
  million-frame structured case only after measuring memory at smaller
  sizes and setting an explicit memory budget.
- In this package, the observation matrix `H` is a fixed 2-by-4 position
  selector with two singular values equal to 1; its 2-norm condition number
  is 1. In shared `main`, `src/la_utils.py` uses `H` for the full stacked
  design matrix returned by `construct_H`; that is likely what the classmate
  means by conditioning `H`. Study the singular values/conditioning of the
  full whitened design matrix or the block normal matrix on small controlled
  cases as noise settings and track length change. Avoid forming a huge dense
  matrix just to estimate its condition number.
- Shared `src/la_utils.py` uses COO blocks when building some matrices but
  calls `.toarray()` before solving. That is not an end-to-end sparse solve.
  The block-tridiagonal solver exploits the trajectory structure directly;
  compare it with a genuinely sparse implementation only if that comparison
  is a specific project objective.
- The solver currently coerces inputs to float64. Float16/float128 support
  depends on the NumPy linear-algebra backend and must be checked before
  promising a comparison. Integer arithmetic is not an appropriate
  precision for Cholesky/QR; compare integer input only to verify safe
  promotion to floating point. A dtype study would require deliberate
  dtype support and accuracy tests, not just changing the input array type.
- A custom video plus detector is optional scope, not required to validate
  the block solver. The current M0703 pilot evaluates controlled corruption
  of annotations; if detector-generated observations are required, keep that
  as a separate experiment and use the existing shared pipeline where
  possible.
- The classmate says UA-DETRAC should be sufficient and its `main` branch
  already has data/dropout scripts. M0703 is therefore an optional pilot, not
  a reason to maintain a second full dataset pipeline.

## 10. Readiness and remaining project work

The local block-Cholesky contribution is implemented and locally validated:
solver, dense QR reference, RTS smoother, focused equivalence tests,
documentation, and one M0703 pilot are present. It is **not yet integrated**
with the classmate's latest branch, so it is ready for review/coordination but
not yet ready to merge into the shared project. The full assignment still
needs:

1. Confirm with the classmate which current branch/files are authoritative, the dataset, frame rate, dropout protocol, and desired division of work.
2. Integrate the estimators into the existing data/run scripts without duplicating the teammate's UA-DETRAC loader or dropout implementation. The fetched `origin/main` has `src/kf_vs_qr.py`, `src/la_utils.py`, and `src/kalman_filter.py`; `src/trajectory/` is separate, but configuration files need reconciliation.
3. Add a bounded scaling experiment: benchmark block Cholesky and RTS over increasing trajectory lengths, record repeated timings and peak memory, and include dense QR only at feasible small sizes. Then decide whether a carefully budgeted million-frame structured test is practical.
4. Run multiple tracks and random seeds for accuracy metrics. Treat real detector boxes as a separate optional comparison from controlled corruption of ground truth.
5. If time permits and the assignment benefits from it, study conditioning and dtype behavior on small controlled cases; do not make COO or custom-video/detector work a prerequisite.
6. Add the course-textbook/survey references and the requested lab/LLM reflection to the final report.

### Suggested clean commit sequence

Keep commits small and logically reviewable; do not include downloaded dataset
files or generated videos/results in Git. The order below is a proposal, not
an instruction to commit before the shared branch has been reviewed.

1. **`chore: configure Python test environment`** — `pyproject.toml` and
   `uv.lock`, after agreeing the supported Python version with the classmate.
   The current local change narrows the declared range from `>=3.14` to
   `>=3.12,<3.13`, so it must not be merged silently.
2. **`feat: add block trajectory solver and RTS reference`** — the trajectory
   model, block normal-equation assembly, block-Cholesky solver, dense QR and
   RTS implementations, focused solver tests, and `math.md`.
3. **`docs: explain solver and validation`** — `PROJECT_GUIDE.md` with the
   derivation, readiness, teammate feedback, and limitations.
4. **Optional: `feat: add M0703 reconstruction pilot`** — `uavdt_demo.py` and
   its tests only if the classmate confirms the shared UA-DETRAC pipeline
   does not already cover this validation; include only dependencies that
   the agreed demo actually needs.
5. **`chore: ignore local datasets and caches`** — `.gitignore` additions,
   only if local dataset folders remain under the repository root.
6. **Integration commit** — after obtaining the classmate's current branch,
   wire the estimator into its existing scripts and remove any duplicated
   data/dropout work.

The local `feature/block-cholesky` branch is still at `133a2ce`, while fetched
`origin/main` is at `a182326` (`interim 2`), six commits ahead. The updated
remote contains the UA-DETRAC and dropout scripts described above. The
repository's `origin` now uses HTTPS with the existing GitHub CLI credential
helper; the local branch and worktree were not switched or merged. Before
creating commits, obtain the classmate's current unpushed changes, reconcile
Python/package configuration, and decide whether the M0703 demo duplicates
shared scripts. Do not stage with `git add .`; stage each planned path
explicitly. The current worktree is intentionally uncommitted.

**Python 3.14 check (2026-12-20):** the 23 tests and Ruff pass on Python
3.14.6 in an isolated `uv` environment using the versions pinned by fetched
`origin/main`. The 23 tests also pass in the current Python 3.12.13 project
environment. This establishes that the current code passes those checks on
both interpreters, but not that `uv sync`, package building, or the shared
UA-DETRAC scripts have been validated under 3.14. The working `pyproject.toml`
still excludes 3.14, and its environment/build configuration must be aligned
with `origin/main` before claiming the project is fully migrated.

The guide describes the local implementation, not necessarily the classmate's newest work. Check the current branch and worktree before integrating updates; cached local Git references may not reflect the latest public `main`.
