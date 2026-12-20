# Mathematical specification: offline bounding-box reconstruction

## 1. Data

For each frame \(t=0,\dots,T-1\), the ground-truth bounding box is

\[
b_t = [c_{x,t}, c_{y,t}, w_t, h_t]^T.
\]

The project reconstructs this as two independent 2D channels:

- centre channel: \(p_t=[c_{x,t},c_{y,t}]^T\);
- size channel: \(p_t=[w_t,h_t]^T\).

Each channel uses the same model and is solved separately.

Observed detections are

\[
y_t=p_t+v_t,
\qquad v_t\sim\mathcal N(0,R).
\]

A missing detection is represented by a mask \(m_t=0\). For those frames, there is no \(y_t\) and no measurement term in the objective.

## 2. State

For either channel, use a constant-velocity state

\[
x_t =
\begin{bmatrix}
p_{1,t}\\
p_{2,t}\\
v_{1,t}\\
v_{2,t}
\end{bmatrix}
\in\mathbb R^4.
\]

For the centre channel, the first two values are \((c_x,c_y)\). For the size channel, they are \((w,h)\).

## 3. Dynamic model

Between frames separated by \(\Delta t_t\),

\[
x_t=A_t x_{t-1}+w_t,
\qquad w_t\sim\mathcal N(0,Q_t),
\]

where

\[
A_t =
\begin{bmatrix}
1&0&\Delta t_t&0\\
0&1&0&\Delta t_t\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}.
\]

This says the position at the next frame equals the old position plus velocity times elapsed time. The process-noise term \(w_t\) allows a vehicle to accelerate, turn, or change apparent box size.

For independent acceleration noise in the two coordinates,

\[
Q_t =
\begin{bmatrix}
\frac{\Delta t^3}{3}q_1&0&\frac{\Delta t^2}{2}q_1&0\\
0&\frac{\Delta t^3}{3}q_2&0&\frac{\Delta t^2}{2}q_2\\
\frac{\Delta t^2}{2}q_1&0&\Delta t q_1&0\\
0&\frac{\Delta t^2}{2}q_2&0&\Delta t q_2
\end{bmatrix}.
\]

## 4. Measurement model

A detector observes position/size but not velocity:

\[
y_t=Cx_t+v_t,
\qquad
C=
\begin{bmatrix}
1&0&0&0\\
0&1&0&0
\end{bmatrix}.
\]

Use independent noise per coordinate,

\[
R=\operatorname{diag}(\sigma_1^2,\sigma_2^2),
\]

where \(\sigma_i\) is the assumed detector-noise standard deviation in pixels. If both coordinates use the same noise level, this reduces to \(R=\sigma^2 I_2\).

## 5. Initial prior

The first state has a Gaussian prior:

\[
x_0\sim\mathcal N(\mu_0,P_0).
\]

Use the first observed location or size for \(\mu_0\), zero initial velocity, position covariance \(R\), and a large velocity variance. This communicates: “we approximately know where the object starts, but are initially uncertain about its velocity.” Since that first observation is already represented by the initialization prior, do not add it again as a separate measurement factor. The remaining observed frames contribute measurement factors as usual.

## 6. Offline weighted least-squares objective

Estimate all states \(X=(x_0,\dots,x_{T-1})\) together by minimizing

\[
\begin{aligned}
J(X)=&
\lVert x_0-\mu_0\rVert_{P_0^{-1}}^2\\
&+\sum_{t=1}^{T-1}
\lVert x_t-A_tx_{t-1}\rVert_{Q_t^{-1}}^2\\
&+\sum_{\substack{t\ge1\\m_t=1}}
\lVert y_t-Cx_t\rVert_{R^{-1}}^2.
\end{aligned}
\]

The notation is

\[
\lVert a\rVert_{M}^2=a^TMa.
\]

The three parts mean:

1. begin near the initial estimate;
2. prefer smooth constant-velocity motion;
3. stay close to valid observed detections.

For a missing frame after initialization, omit only the final measurement term. The dynamic terms remain, so measurements before and after the gap infer the missing state. The first frame is assumed observed and is used once to initialize the prior.

## 7. Sparse block structure

When all states are stacked into one vector,

\[
X=
\begin{bmatrix}
x_0\\x_1\\\vdots\\x_{T-1}
\end{bmatrix}
\in\mathbb R^{4T},
\]

each dynamic residual touches only two neighbouring states: \(x_{t-1}\) and \(x_t\). Therefore, the normal-equation matrix is block tridiagonal:

\[
\begin{bmatrix}
D_0&E_1^T&0&\cdots\\
E_1&D_1&E_2^T&\cdots\\
0&E_2&D_2&\cdots\\
\vdots&\vdots&\vdots&\ddots
\end{bmatrix}X=g,
\]

where every \(D_t\) is \(4\times4\), and only neighbouring blocks interact.

This structure is the reason a custom block-Cholesky solver can solve the batch problem in approximately \(O(T)\) time and memory for fixed 4D state size.

## 8. Solver comparison

All three methods must receive identical observations, noise assumptions, masks, and initial prior:

- Dense QR: reference batch least-squares solution; simple but expensive.
- Block Cholesky: structured batch solution; should match dense QR.
- RTS smoother: forward Kalman filter followed by a backward smoothing pass; should match the batch solution under the same linear-Gaussian model.

Expected numerical check:

\[
\max_t\lVert x_t^{\mathrm{block}}-x_t^{\mathrm{RTS}}\rVert
\]

should be near floating-point precision on controlled synthetic data.

## 9. Evaluation

For synthetic data, compare reconstructed boxes with known ground truth:

- centre RMSE;
- width/height MAE or RMSE;
- IoU;
- error specifically on missing frames;
- runtime against trajectory length.

Run experiments across noise level, dropout rate, and random versus bursty missingness.