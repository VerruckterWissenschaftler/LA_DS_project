"""Linear motion and observation models for one two-coordinate trajectory."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def constant_velocity_model(dt: float) -> tuple[FloatArray, FloatArray]:
    """Return the transition and position-observation matrices.

    The state is ``[position_1, position_2, velocity_1, velocity_2]``.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    transition = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    observation = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )
    return transition, observation


def continuous_acceleration_covariance(
    dt: float,
    spectral_density: ArrayLike,
) -> FloatArray:
    """Return Q for independent continuous white acceleration in both axes.

    ``spectral_density`` contains one positive acceleration-noise density
    per position coordinate. The state ordering matches
    :func:`constant_velocity_model`.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    density = np.asarray(spectral_density, dtype=np.float64)
    if density.ndim == 0:
        density = np.repeat(density, 2)
    if density.shape != (2,) or not np.isfinite(density).all() or np.any(density <= 0):
        raise ValueError("spectral_density must contain two finite positive values")

    q1, q2 = density
    return np.array(
        [
            [dt**3 / 3 * q1, 0.0, dt**2 / 2 * q1, 0.0],
            [0.0, dt**3 / 3 * q2, 0.0, dt**2 / 2 * q2],
            [dt**2 / 2 * q1, 0.0, dt * q1, 0.0],
            [0.0, dt**2 / 2 * q2, 0.0, dt * q2],
        ]
    )
