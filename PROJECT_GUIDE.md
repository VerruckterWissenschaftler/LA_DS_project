# Project guide: offline trajectory reconstruction

This guide explains the implementation, mathematical choices, experiments, and defence points. The package solves one two-coordinate trajectory at a time; run it once for the box centre and once for width/height. The feature branch has been rebased onto `origin/main` and the UA-DETRAC runner compares block Cholesky, dense QR, RTS, and the causal Kalman filter on identical seeded noisy/masked inputs. Its loader accepts both XML and MATLAB `gtInfo` annotations; the downloaded MVI_39031 sequence now supports the integrated UA-DETRAC experiment.

## 1. Contribution scope and project status

The bounded contribution in this worktree is:

1. assemble the weighted least-squares problem as block-tridiagonal normal equations;
2. solve those equations with a block-Cholesky factorization without making a dense trajectory matrix;
3. validate the solution against dense QR and an RTS smoother using the same model and observations;
4. document the derivation, implementation, tests, and limitations.

This extends the project work previously checked on the public `main`: that work compared dense batch QR with a **forward-only** Kalman filter and included the UA-DETRAC/dropout experiment. The rebased runner now uses the shared XML loader and dropout module while adding the block solver, dense QR reference, RTS smoother, seeded noise, and configurable local paths. The M0703 study is a separate dataset experiment and is not detector evaluation.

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

**What is now addressed:** `rts_smoother` is implemented and tested against
batch QR and block Cholesky; the UA-DETRAC runner uses the shared XML loader
and dropout models; and four UAVDT tracks have been tested over three seeds.
Structured scaling, conditioning, and dtype behavior have also been measured.

**Technical scope notes:**

- At \(10^6\) frames, a dense trajectory matrix is not a practical
  experiment: with four states per frame, even one dense float64 square
  matrix would require about 128 TB, before factorization workspace. Do not
  attempt dense QR at that size. Benchmark dense QR only on small tracks;
  benchmark the block solver and RTS on increasing sizes before attempting
  a million-frame structured case. This project has completed that measured
  structured run; dense QR remains limited to small cases.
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

### M0703 multi-track accuracy

The study used tracks 1, 4, 8, and 44 with seeds 42, 43, and 44 (12
track/seed runs per dropout mode), 30 fps, 5 px measurement noise, and a 30%
target missing rate:

| Dropout | Offline methods | Center RMSE all (px) | Center RMSE dropped (px) | Mean IoU all | Mean IoU dropped |
|---|---|---:|---:|---:|---:|
| Random | Block Cholesky / dense QR / RTS | 3.028 | 3.096 | 0.8791 | 0.8776 |
| Bursty | Block Cholesky / dense QR / RTS | 2.959 | 2.981 | 0.8794 | 0.8760 |

The visible noisy-detection baseline had center RMSE 7.003 px and IoU 0.7276
for random dropout, and 7.059 px / 0.7249 for bursty dropout. Block Cholesky,
dense QR, and RTS agree to a maximum state difference of \(2.46\times10^{-8}\)
for random and \(1.96\times10^{-8}\) for bursty dropout. This tests
equivalence under the chosen model, not estimator accuracy rankings. The
annotations are ground truth with simulated corruption, not detector output.
The results are under `~/Downloads/LA_DS_UAVDT_study/`.

### UA-DETRAC MVI_39031 experiment

The downloaded `MVI_39031.mat` file contains `gtInfo` arrays with one column
per 1-based target ID; `X` and `Y` are box centers, `W` and `H` are box sizes,
and zero-sized entries mean the target is absent in that frame. The loader
retains annotated frame numbers and the existing XML path remains supported.
Targets 2, 21, and 25 (101, 248, and 262 annotated frames) were tested at
25 fps with 5 px measurement noise, process density 50, 30% missing
measurements, seeds 42/43/44, and both random and bursty missingness.

Each table entry is a mean over nine target/seed runs; the offline methods
solve the same noisy observations and missing-frame mask:

| Dropout | Method | Center RMSE all (px) | Center RMSE dropped (px) | Mean IoU all | Mean IoU dropped | Runtime for two channels (ms) |
|---|---|---:|---:|---:|---:|---:|
| Random | Block Cholesky | 5.942 | 6.190 | 0.8080 | 0.8031 | 26.19 |
| Random | Dense QR | 5.942 | 6.190 | 0.8080 | 0.8031 | 170.72 |
| Random | RTS smoother | 5.942 | 6.190 | 0.8080 | 0.8031 | 16.99 |
| Random | Causal Kalman | 8.421 | 9.644 | 0.7071 | 0.6823 | 8.02 |
| Bursty | Block Cholesky | 6.694 | 8.857 | 0.8004 | 0.7290 | 26.28 |
| Bursty | Dense QR | 6.694 | 8.857 | 0.8004 | 0.7290 | 184.65 |
| Bursty | RTS smoother | 6.694 | 8.857 | 0.8004 | 0.7290 | 17.57 |
| Bursty | Causal Kalman | 15.027 | 25.985 | 0.6865 | 0.5304 | 8.30 |

Block Cholesky, dense QR, and RTS agree within \(1.41\times10^{-8}\) maximum
box-state difference. The causal filter is intentionally different because
it does not use future observations. These results validate the integrated
MAT loader and experiment on real annotated frames; noise and missing
detections are still simulated, not produced by an object detector. The
overlay videos and CSVs are in `~/Downloads/LA_DS_DETRAC_results/`; the
selected target-25 videos each contain 262 frames at 25 fps.

### Scaling and dtype/conditioning study

Peak memory below is Python/NumPy allocation traced with `tracemalloc`; it
excludes input arrays and is not process RSS. Dense QR was limited to at most
64 frames.

| Frames | Block Cholesky time / traced peak | RTS time / traced peak |
|---:|---:|---:|
| 100 | 5.63 ms / 0.08 MiB | 3.76 ms / 0.08 MiB |
| 1,000 | 54.80 ms / 0.77 MiB | 36.22 ms / 0.71 MiB |
| 10,000 | 538.78 ms / 6.48 MiB | 359.81 ms / 7.03 MiB |
| 50,000 | 2,684.41 ms / 32.11 MiB | 1,891.90 ms / 35.10 MiB |
| 1,000,000 | 54,265.26 ms / 640.94 MiB | 38,395.91 ms / 701.91 MiB |

On the 32-frame dtype case, the whitened residual design matrix condition
number was about \(1.95\times10^3\). Float32 dense QR was supported, with
maximum absolute difference about \(2.55\times10^{-5}\) from float64.
Float16 and float128 were unsupported by the installed NumPy/LAPACK backend.
Integer QR was accepted after input quantization but had error about
\(4.79\times10^{15}\), so integer arithmetic is not meaningful. The block
solver explicitly promotes inputs to float64. The million-frame run confirms
the approximately linear runtime and memory trend for both structured
methods. Dense QR is not attempted at that size because one dense float64
`4T × 4T` matrix alone would need about 128 TB.
The benchmark CSVs and run notes are in
`~/Downloads/LA_DS_solver_benchmark_million/`.

## 10. Readiness and remaining project work

The core implementation and both dataset experiments are now in place. The
main remaining work is the final course report/reflection, classmate review,
and final submission preparation; the UA-DETRAC runner has now been exercised
on the downloaded sequence rather than only on synthetic XML fixtures.

**Implementation readiness: about 90%; submission readiness: about 75%.**
The remaining gap is course-specific writing/citations and peer review, not
the numerical implementation or dataset integration.

Verified on Python 3.14.6 after rebasing:

- 32 tests pass.
- Ruff passes on changed Python source and tests, including the MAT loader.
- `uv sync --locked`, `uv lock --check`, and `uv build` pass.
- The integrated UA-DETRAC runner passes end-to-end XML and MAT fixture tests
  and produced 72 result rows on the downloaded MVI_39031 data.
- Both target-25 overlay videos decode as 262-frame, 960x540, 25-fps videos.
- The M0703 study used actual annotated video frames but simulated noise and
  dropouts; it did not use detector-generated boxes.
- A repository-wide `uv run ruff check` also lints the existing notebook and
  reports import-order findings in `01_data_loading_and_dropout.ipynb`. The
  changed Python files pass targeted Ruff checks; that unrelated notebook was
  not reformatted.

Remaining steps:

1. Ask the classmate to confirm the model/noise settings, dropout protocol,
   and Python 3.14 compatibility, then review the integrated branch.
2. Add course-required textbook/survey citations and write the lab/LLM
   reflection in the student's own words. Do not claim a detector experiment.
3. Run `uv sync --locked`, all tests, targeted Ruff checks, and `uv build`;
   inspect the worktree and make focused commits.
4. Push/open a PR only after classmate review.

Suggested references to check against the course bibliography:

- S. Särkkä and L. Svensson, *Bayesian Filtering and Smoothing*, 2nd ed.,
  Cambridge University Press, 2023 (Kalman filtering and RTS smoothing).
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns
  Hopkins University Press, 2013 (QR, Cholesky, and numerical conditioning).

Confirm the required citation style and whether the instructor expects a
different course text. The feature branch is rebased onto fetched `origin/main`
at `a182326`; check for any later classmate commits before pushing or submitting.

### Commit/review state

The initial Python environment, block solver/RTS, M0703 pilot, cleanup,
UA-DETRAC integration, repeated UAVDT study, and scaling tool are committed in
focused commits. The current UA-DETRAC MAT-loader support, its focused test,
and documentation/results update are uncommitted. Keep datasets and generated
media/results outside Git and stage only the intended source/docs.

The branch is `feature/block-cholesky`, rebased onto the fetched
`origin/main` commit `a182326`. The branch has not been pushed. Before pushing,
ask the classmate to confirm there are no newer unpushed changes and review
the integration.

Python 3.14.6 is the configured project runtime. The test suite, targeted lint,
lock consistency, and package build have passed after the MAT-loader change.
Repeat the validation after any further edits before submission.

This guide reflects the fetched public branch and local integration at
`a182326`; check for any later classmate commits before pushing or submitting.
