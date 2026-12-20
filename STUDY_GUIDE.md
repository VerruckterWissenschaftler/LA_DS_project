# Study guide: trajectory reconstruction

This is a practical explanation of the project for learning and presenting it.
It is a reconstruction study for **one already-identified object**: given
noisy bounding boxes with some observations withheld, estimate a smooth box
trajectory. It does not detect objects or solve identity assignment.

## 1. The project in one minute

At each frame, a box is `[cx, cy, width, height]`. We solve two independent
two-coordinate problems:

1. position: `(cx, cy)`;
2. size: `(width, height)`.

For either pair, the hidden state also contains its two velocities:

```text
x_t = [position_1, position_2, velocity_1, velocity_2]
```

The constant-velocity model predicts the next state; measurements observe only
the first two entries. Missing measurements remove the observation at that
frame, but not the motion model. Because this is an **offline** smoother, a
gap can be reconstructed using observations both before and after it.

The main contribution is exploiting the batch least-squares system's
block-tridiagonal structure. Block Cholesky solves it without building a
large dense trajectory matrix. Dense QR and RTS smoothing provide independent
ways to solve the same linear-Gaussian problem.

## 2. Follow the code

- [`src/trajectory/models.py`](src/trajectory/models.py): transition,
  observation, and process-noise matrices.
- [`src/trajectory/reconstruction.py`](src/trajectory/reconstruction.py):
  validates inputs, builds weighted block normal equations, runs dense QR,
  and implements the forward Kalman / backward RTS smoother.
- [`src/trajectory/block_cholesky.py`](src/trajectory/block_cholesky.py):
  factors the block-tridiagonal matrix and solves it with forward/back
  substitution.
- [`src/detrac_test.py`](src/detrac_test.py): loads one target from XML or
  MATLAB `gtInfo`; can replay its reconstruction over video frames.
- [`src/kf_vs_qr.py`](src/kf_vs_qr.py): runs controlled UA-DETRAC comparisons,
  computes metrics, saves CSVs, and renders overlay videos.
- [`src/trajectory/run_uavdt_study.py`](src/trajectory/run_uavdt_study.py)
  and [`src/trajectory/uavdt_demo.py`](src/trajectory/uavdt_demo.py): the
  separate UAVDT M0703 analysis and one-track demo.
- [`src/trajectory/scaling_benchmark.py`](src/trajectory/scaling_benchmark.py):
  measures structured-solver scaling, memory, dtype support, and conditioning.
- [`tests/`](tests/): numerical equivalence, missing-data, loader, pipeline,
  benchmark, and demo checks.

The fuller equation-by-equation specification is in [`math.md`](math.md);
[`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) records detailed derivation, experiment
tables, and submission readiness.

## 3. The mathematical model

For a selected pair of box quantities, let

\[
p_t = [p_{1,t},p_{2,t}]^\mathsf{T}, \qquad
x_t = [p_{1,t},p_{2,t},v_{1,t},v_{2,t}]^\mathsf{T}.
\]

With time between frames \(\Delta t_t\),

\[
x_t = A_t x_{t-1} + w_t,\qquad
A_t =
\begin{bmatrix}
1&0&\Delta t_t&0\\
0&1&0&\Delta t_t\\
0&0&1&0\\
0&0&0&1
\end{bmatrix},\qquad w_t\sim\mathcal N(0,Q_t).
\]

Measurements observe position, not velocity:

\[
y_t = Hx_t+v_t,\qquad
H=\begin{bmatrix}1&0&0&0\\0&1&0&0\end{bmatrix},\qquad
v_t\sim\mathcal N(0,R).
\]

The process covariance \(Q_t\) comes from continuous white acceleration;
measurement covariance is \(R=\operatorname{diag}(\sigma_1^2,\sigma_2^2)\).
The settings \(\sigma\), acceleration spectral density \(q\), and initial
velocity uncertainty are modeling assumptions, not parameters learned from a
detector in these experiments.

The batch estimate minimizes the negative log posterior, up to a constant:

\[
J(X)=
\lVert x_0-\mu_0\rVert^2_{P_0^{-1}}+
\sum_{t=1}^{T-1}\lVert x_t-A_tx_{t-1}\rVert^2_{Q_t^{-1}}+
\sum_{\substack{t\ge1\\\text{measurement exists}}}
\lVert y_t-Hx_t\rVert^2_{R^{-1}}.
\]

Here \(\lVert r\rVert^2_M=r^\mathsf{T}Mr\). The first observed frame sets
\(\mu_0=[y_0,0,0]\) and its position covariance is \(R\); it is represented
**once** as the initial prior and is not added again as another measurement.
For later missing frames, omit only the final measurement term. Keep the
motion term, so neighboring states still constrain the missing state.

## 4. Why the normal matrix is block tridiagonal

Stack all states into \(X=[x_0^\mathsf{T},\ldots,x_{T-1}^\mathsf{T}]^\mathsf{T}\).
Each weighted residual touches either one state (prior/measurement) or two
adjacent states (motion). Therefore the normal equations

\[
\Lambda X=g
\]

have only diagonal blocks \(D_t\) and neighboring lower/upper blocks \(E_t\):

```text
[ D0   E1ᵀ    0     0   ... ]
[ E1    D1   E2ᵀ   0   ... ]
[  0    E2    D2   E3ᵀ ... ]
```

Every block is only \(4\times4\), independent of how many frames there are.
With fixed state size \(d=4\), block Cholesky takes \(O(Td^3)=O(T)\) time and
stores \(O(Td^2)=O(T)\) values. Dense QR is useful as a small reference, but
it materializes a matrix whose size grows with the full trajectory.

## 5. Block Cholesky, in plain language

We factor the normal matrix as \(\Lambda=LL^\mathsf{T}\), where \(L\) is
lower block-bidiagonal. At frame \(t\), eliminating earlier states leaves a
small Schur complement:

\[
C_0C_0^\mathsf{T}=D_0,\qquad
B_tC_{t-1}^\mathsf{T}=E_t,\qquad
C_tC_t^\mathsf{T}=D_t-B_tB_t^\mathsf{T}.
\]

`C_t` is the diagonal factor and `B_t` is the lower factor. Once the factors
are built, solve \(Lz=g\) forward and \(L^\mathsf{T}X=z\) backward. The
implementation uses `np.linalg.solve` for these small systems rather than
forming matrix inverses. Forming normal equations can worsen conditioning
compared with solving the least-squares problem directly by QR; block Cholesky
is used here to exploit the sparse structure, while dense QR remains a
numerically independent reference for small cases.

The solver expects a symmetric positive-definite block-tridiagonal matrix. It
checks shapes, finite values, diagonal symmetry, and reports which Schur block
fails Cholesky. A positive-definite initial prior and positive process-noise
covariances keep the trajectory constrained even through a long measurement
gap.

## 6. A runnable solver example

Save this as `example.py` in the repository root, then run
`uv run python example.py`:

```python
import numpy as np
from trajectory import (
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)

# Two coordinates observed at 25 fps; the third observation is missing.
observations = np.array([
    [100.0, 80.0],
    [102.0, 80.5],
    [np.nan, np.nan],
    [106.0, 81.5],
])
dt = np.full(len(observations) - 1, 1 / 25)
settings = dict(
    measurement_std=(2.0, 2.0),
    acceleration_spectral_density=(20.0, 20.0),
    initial_velocity_std=50.0,
)

block = solve_batch_block_cholesky(observations, dt, **settings)
qr = solve_batch_dense_qr(observations, dt, **settings)
rts = rts_smoother(observations, dt, **settings)

np.testing.assert_allclose(block, qr, rtol=1e-8, atol=1e-8)
np.testing.assert_allclose(block, rts, rtol=1e-8, atol=1e-8)
print("Estimated positions:", block[:, :2])
print("Estimated velocities:", block[:, 2:])
```

Each return value has shape `(number_of_frames, 4)` for **one** channel:
two estimated positions followed by two velocities. The application runs it
once for center and once for width/height, then combines the positions into
`[cx, cy, width, height]`.

## 7. Why three offline methods match

- **Dense QR** solves the whitened least-squares objective directly.
- **Block Cholesky** solves its normal equations while exploiting their
  block-tridiagonal structure.
- **RTS** computes the same Gaussian posterior by filtering forward and
  smoothing backward.

For the same linear-Gaussian model, prior, covariance settings, observations,
and missing mask, the posterior is Gaussian: its mean and MAP estimate are
the same solution. The methods should therefore agree up to floating-point
roundoff. This agreement is evidence that the implementations solve the
same stated problem; it does not prove that the assumed model is realistic.

The **causal Kalman filter** is different by design: it estimates each frame
using only observations up to that frame. It cannot use a later observation
to revise an earlier estimate, so larger errors around gaps are expected.

## 8. What the experiments found

### UA-DETRAC MVI_39031

The local annotation file is
`~/Downloads/DETRAC-Test-Annotations-MAT/MVI_39031.mat`; frames are in
`~/Downloads/DETRAC-Images/MVI_39031/`. Its `gtInfo` arrays are frame-by-target:
`X/Y` are box centers, `W/H` are sizes, target IDs index columns starting at
1, and zero-sized boxes mean no annotation. The example runner command is:

```bash
uv run python src/kf_vs_qr.py \
  --annotations ~/Downloads/DETRAC-Test-Annotations-MAT/MVI_39031.mat \
  --images ~/Downloads/DETRAC-Images/MVI_39031 \
  --targets 2 21 25 --seeds 42 43 44 \
  --modes random bursty --render-target 25
```

This run used 25 fps, 5 px measurement noise, acceleration density 50,
initial velocity standard deviation 50 px/s, and a 30% missing target rate.
It made 72 method/run rows: 3 targets × 3 seeds × 2 missingness modes × 4
methods. There are nine target/seed runs per mode.

| Missingness | Method | Center RMSE all (px) | Center RMSE on withheld GT (px) | Mean IoU all | Mean IoU withheld |
|---|---|---:|---:|---:|---:|
| Random | Block Cholesky | 5.942 | 6.190 | 0.8080 | 0.8031 |
| Random | Dense QR | 5.942 | 6.190 | 0.8080 | 0.8031 |
| Random | RTS | 5.942 | 6.190 | 0.8080 | 0.8031 |
| Random | Causal Kalman | 8.421 | 9.644 | 0.7071 | 0.6823 |
| Bursty | Block Cholesky | 6.694 | 8.857 | 0.8004 | 0.7290 |
| Bursty | Dense QR | 6.694 | 8.857 | 0.8004 | 0.7290 |
| Bursty | RTS | 6.694 | 8.857 | 0.8004 | 0.7290 |
| Bursty | Causal Kalman | 15.027 | 25.985 | 0.6865 | 0.5304 |

Block Cholesky, dense QR, and RTS agree within \(1.41\times10^{-8}\) in
maximum box-state difference. The videos and CSVs are in
`~/Downloads/LA_DS_DETRAC_results/`; target 25's two videos each have 262
frames at 25 fps.

**Important experimental limitation:** these are real annotated video boxes
treated as ground truth, then corrupted with simulated Gaussian noise and
simulated missing detections. No detector was run. The measured accuracy is
not a claim about a real detector's errors.

### Other findings

- On the separate UAVDT M0703 study, block Cholesky, dense QR, and RTS had
  center RMSE 3.028 px (random) and 2.959 px (bursty), averaged over tracks
  1/4/8/44 and three seeds. Their max state differences were below
  \(2.5\times10^{-8}\). This is also controlled corruption of annotations.
- On the million-frame benchmark, block Cholesky took about 54.3 s with
  640.94 MiB traced peak allocation; RTS took about 38.4 s with 701.91 MiB.
  `tracemalloc` excludes input arrays and is not process RSS. Dense QR was
  not attempted at this length: a single dense float64 \(4T\times4T\) matrix
  would need about 128 TB.
- For one 32-frame dtype/conditioning case, the whitened design matrix
  condition number was about \(1.95\times10^3\). Float32 QR ran with maximum
  difference about \(2.55\times10^{-5}\) from float64. Float16 and float128
  were unsupported by the installed NumPy/LAPACK backend. The production
  block solver promotes to float64; integer inputs are not meaningful
  floating-point precision.

Runtime numbers are for these particular local runs, not universal hardware
benchmarks. The data show scaling and numerical behavior under the chosen
model and parameter settings.

## 9. Common defence questions

**Why Cholesky instead of a generic sparse matrix?** The model creates a
known, narrow block-tridiagonal structure. Directly factoring its small
blocks avoids storing zeros or paying generic sparse-indexing overhead.
Block Cholesky relies on positive definiteness; dense QR remains a useful,
more numerically robust small-case reference.

**Why are Cholesky, QR, and RTS results the same?** They compute the same
posterior estimate from the same model and data, using different algorithms.
Small differences are floating-point rounding; agreement is an equivalence
check, not three independent accuracy wins.

**Why does the causal filter have worse gap errors?** It cannot use future
measurements. The offline smoother can use both sides of the gap.

**Does this test detection?** No. It tests reconstruction after controlled
noise and dropouts are applied to annotated boxes. A detector-based study
would need actual detector output and a separate evaluation protocol.

**What assumptions should I name?** Constant velocity with white-acceleration
process noise; Gaussian measurement noise; fixed positive covariance
settings; one pre-associated object; the first annotation initializes the
prior once; missing annotations omit measurement terms; boxes are not
constrained to positive width/height by the solver.

**What remains before submission?** Confirm settings and claims with the
classmate, add the instructor-required citations, and write the lab/LLM
reflection in your own words. Do not present synthetic detector noise as
real detector output.

## 10. Useful checks to run

```bash
uv run pytest -q
uv run ruff check src/detrac_test.py src/kf_vs_qr.py tests/test_detrac_pipeline.py
uv lock --check
uv build
```

The current full suite has 32 tests. The project guide and README contain
dataset paths, plotting commands, and more detailed run instructions.
