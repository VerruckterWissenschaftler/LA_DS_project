"""Constant-velocity Kalman filter for state [x, y, vx, vy].

Model and noise come from la_utils: A(dt) and Q(dt, Qc) for the dynamics,
and position measurements (x, y) with variance sigma**2 each.
"""

import numpy as np

from la_utils import I4, construct_A, construct_Q


class KalmanFilter:
    def __init__(self, x0, sigma, qc, prior_vel_sd=50.0):
        """x0: first measured position (x, y). sigma: measurement std (px).
        qc: 2x2 diagonal process-noise matrix. prior_vel_sd: std of the unmeasured velocity."""
        self.x = np.array([x0[0], x0[1], 0.0, 0.0], dtype=float)
        self.P = np.diag([sigma**2, sigma**2, prior_vel_sd**2, prior_vel_sd**2])
        self.H = np.eye(2, 4)                 # measurement picks out (x, y)
        self.R = sigma**2 * np.eye(2)
        self.qc = np.asarray(qc, dtype=float)

    def predict(self, dt):
        """Propagate one step of length dt without a measurement."""
        A = construct_A(dt)
        self.x = A @ self.x
        self.P = A @ self.P @ A.T + construct_Q(dt, self.qc)
        return self.x, self.P

    def update(self, z):
        """Correct with measurement z = (x, y). If z is None, nothing is corrected."""
        if z is None:
            return self.x, self.P
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, dtype=float) - self.H @ self.x)
        self.P = (I4 - K @ self.H) @ self.P
        return self.x, self.P

    def run(self, measurements, dts):
        """Filter a whole track.

        measurements: list of (x, y) or None, one per frame; the first frame is the prior.
        dts: time steps between consecutive frames (len(measurements) - 1).
        Returns states (N, 4) and covariances (N, 4, 4).
        """
        xs = [self.x.copy()]
        Ps = [self.P.copy()]
        for k in range(1, len(measurements)):
            self.predict(dts[k - 1])
            self.update(measurements[k])
            xs.append(self.x.copy())
            Ps.append(self.P.copy())
        return np.array(xs), np.array(Ps)
