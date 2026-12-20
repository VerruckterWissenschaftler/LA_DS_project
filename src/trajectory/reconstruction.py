"""Batch least squares and RTS smoothing for one two-coordinate trajectory."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .block_cholesky import solve_block_tridiagonal_cholesky
from .models import constant_velocity_model, continuous_acceleration_covariance

FloatArray = NDArray[np.float64]
ResidualFactor = tuple[
    tuple[tuple[int, FloatArray], ...],
    FloatArray,
    FloatArray,
]


@dataclass(frozen=True)
class BlockTridiagonalSystem:
    """Normal equations for a trajectory, stored as neighboring dense blocks."""

    diagonal_blocks: FloatArray
    lower_blocks: FloatArray
    rhs: FloatArray


@dataclass(frozen=True)
class _PreparedTrajectory:
    observations: FloatArray
    transitions: FloatArray
    process_covariances: FloatArray
    observation_matrix: FloatArray
    measurement_covariance: FloatArray
    initial_mean: FloatArray
    initial_covariance: FloatArray


def _positive_pair(name: str, values: ArrayLike) -> FloatArray:
    pair = np.asarray(values, dtype=np.float64)
    if pair.ndim == 0:
        pair = np.repeat(pair, 2)
    if pair.shape != (2,) or not np.isfinite(pair).all() or np.any(pair <= 0):
        raise ValueError(f"{name} must be a scalar or two finite positive values")
    return pair


def _prepare_trajectory(
    observations: ArrayLike,
    time_steps: ArrayLike,
    measurement_std: ArrayLike,
    acceleration_spectral_density: ArrayLike,
    initial_velocity_std: float,
) -> _PreparedTrajectory:
    values = np.asarray(observations, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 2:
        raise ValueError("observations must have shape (n_frames, 2) with n_frames > 0")
    if np.isinf(values).any():
        raise ValueError("observations must not contain infinite values")

    missing = np.isnan(values)
    if np.any(missing.any(axis=1) & ~missing.all(axis=1)):
        raise ValueError("a frame must have either two observed coordinates or two NaNs")
    if missing[0].any():
        raise ValueError("the first frame must be observed to initialize the prior")

    dts = np.asarray(time_steps, dtype=np.float64)
    if dts.shape != (values.shape[0] - 1,):
        raise ValueError("time_steps must have one positive interval between each pair of frames")
    if not np.isfinite(dts).all() or np.any(dts <= 0):
        raise ValueError("time_steps must contain only finite positive values")

    measurement_sigmas = _positive_pair("measurement_std", measurement_std)
    acceleration_density = _positive_pair(
        "acceleration_spectral_density",
        acceleration_spectral_density,
    )
    if not np.isfinite(initial_velocity_std) or initial_velocity_std <= 0:
        raise ValueError("initial_velocity_std must be finite and positive")

    n_frames = values.shape[0]
    transitions = np.empty((n_frames - 1, 4, 4))
    process_covariances = np.empty_like(transitions)
    for t, dt in enumerate(dts):
        transitions[t], _ = constant_velocity_model(float(dt))
        process_covariances[t] = continuous_acceleration_covariance(
            float(dt),
            acceleration_density,
        )

    _, observation_matrix = constant_velocity_model(1.0)
    measurement_covariance = np.diag(measurement_sigmas**2)
    initial_mean = np.r_[values[0], 0.0, 0.0]
    initial_covariance = np.diag(
        [
            measurement_sigmas[0] ** 2,
            measurement_sigmas[1] ** 2,
            initial_velocity_std**2,
            initial_velocity_std**2,
        ]
    )
    return _PreparedTrajectory(
        observations=values,
        transitions=transitions,
        process_covariances=process_covariances,
        observation_matrix=observation_matrix,
        measurement_covariance=measurement_covariance,
        initial_mean=initial_mean,
        initial_covariance=initial_covariance,
    )


def _residual_factors(problem: _PreparedTrajectory) -> Iterator[ResidualFactor]:
    """Yield (frame coefficients, target, covariance) for each objective term."""
    identity = np.eye(4)
    yield ((0, identity),), problem.initial_mean, problem.initial_covariance

    for t, (transition, covariance) in enumerate(
        zip(problem.transitions, problem.process_covariances),
        start=1,
    ):
        yield (
            ((t - 1, -transition), (t, identity)),
            np.zeros(4),
            covariance,
        )

    for t in range(1, problem.observations.shape[0]):
        if not np.isnan(problem.observations[t]).any():
            yield (
                ((t, problem.observation_matrix),),
                problem.observations[t],
                problem.measurement_covariance,
            )


def build_block_normal_equations(
    observations: ArrayLike,
    time_steps: ArrayLike,
    measurement_std: ArrayLike,
    acceleration_spectral_density: ArrayLike,
    initial_velocity_std: float = 50.0,
) -> BlockTridiagonalSystem:
    """Build the block normal equations for one two-coordinate trajectory.

    ``observations`` has shape ``(T, 2)``; an entirely missing frame is
    represented by ``[nan, nan]``. The first frame must be observed and
    initializes the prior, so it is not also added as a measurement factor.
    """
    problem = _prepare_trajectory(
        observations,
        time_steps,
        measurement_std,
        acceleration_spectral_density,
        initial_velocity_std,
    )
    n_frames = problem.observations.shape[0]
    diagonal = np.zeros((n_frames, 4, 4))
    lower = np.zeros((n_frames - 1, 4, 4))
    rhs = np.zeros((n_frames, 4))

    for frame_blocks, target, covariance in _residual_factors(problem):
        precision = np.linalg.solve(covariance, np.eye(target.size))
        for row_frame, row_block in frame_blocks:
            rhs[row_frame] += row_block.T @ precision @ target
            for col_frame, col_block in frame_blocks:
                contribution = row_block.T @ precision @ col_block
                if row_frame == col_frame:
                    diagonal[row_frame] += contribution
                elif row_frame == col_frame + 1:
                    lower[row_frame - 1] += contribution

    diagonal = 0.5 * (diagonal + diagonal.swapaxes(1, 2))
    return BlockTridiagonalSystem(diagonal, lower, rhs)


def solve_batch_block_cholesky(
    observations: ArrayLike,
    time_steps: ArrayLike,
    measurement_std: ArrayLike,
    acceleration_spectral_density: ArrayLike,
    initial_velocity_std: float = 50.0,
) -> FloatArray:
    """Estimate every state using block-tridiagonal Cholesky."""
    system = build_block_normal_equations(
        observations,
        time_steps,
        measurement_std,
        acceleration_spectral_density,
        initial_velocity_std,
    )
    return solve_block_tridiagonal_cholesky(
        system.diagonal_blocks,
        system.lower_blocks,
        system.rhs,
    )


def solve_batch_dense_qr(
    observations: ArrayLike,
    time_steps: ArrayLike,
    measurement_std: ArrayLike,
    acceleration_spectral_density: ArrayLike,
    initial_velocity_std: float = 50.0,
) -> FloatArray:
    """Solve the same weighted least-squares objective using dense QR.

    This intentionally forms the full whitened design matrix and is intended
    as a small-problem reference, not the scalable implementation.
    """
    problem = _prepare_trajectory(
        observations,
        time_steps,
        measurement_std,
        acceleration_spectral_density,
        initial_velocity_std,
    )
    n_frames = problem.observations.shape[0]
    whitened_rows = []
    whitened_targets = []

    for frame_blocks, target, covariance in _residual_factors(problem):
        design = np.zeros((target.size, n_frames * 4))
        for frame, block in frame_blocks:
            start = frame * 4
            design[:, start : start + 4] = block
        noise_cholesky = np.linalg.cholesky(covariance)
        whitened_rows.append(np.linalg.solve(noise_cholesky, design))
        whitened_targets.append(np.linalg.solve(noise_cholesky, target))

    design_matrix = np.vstack(whitened_rows)
    target_vector = np.concatenate(whitened_targets)
    orthogonal, upper = np.linalg.qr(design_matrix, mode="reduced")
    estimate = np.linalg.solve(upper, orthogonal.T @ target_vector)
    return estimate.reshape(n_frames, 4)


def rts_smoother(
    observations: ArrayLike,
    time_steps: ArrayLike,
    measurement_std: ArrayLike,
    acceleration_spectral_density: ArrayLike,
    initial_velocity_std: float = 50.0,
) -> FloatArray:
    """Estimate all states with a Kalman filter followed by RTS smoothing."""
    problem = _prepare_trajectory(
        observations,
        time_steps,
        measurement_std,
        acceleration_spectral_density,
        initial_velocity_std,
    )
    n_frames = problem.observations.shape[0]
    observation_matrix = problem.observation_matrix
    identity = np.eye(4)

    predicted_states = np.empty((n_frames, 4))
    predicted_covariances = np.empty((n_frames, 4, 4))
    filtered_states = np.empty_like(predicted_states)
    filtered_covariances = np.empty_like(predicted_covariances)

    predicted_states[0] = problem.initial_mean
    predicted_covariances[0] = problem.initial_covariance
    filtered_states[0] = problem.initial_mean
    filtered_covariances[0] = problem.initial_covariance

    for t in range(1, n_frames):
        transition = problem.transitions[t - 1]
        predicted_states[t] = transition @ filtered_states[t - 1]
        predicted_covariances[t] = (
            transition
            @ filtered_covariances[t - 1]
            @ transition.T
            + problem.process_covariances[t - 1]
        )

        if np.isnan(problem.observations[t]).any():
            filtered_states[t] = predicted_states[t]
            filtered_covariances[t] = predicted_covariances[t]
            continue

        innovation_covariance = (
            observation_matrix
            @ predicted_covariances[t]
            @ observation_matrix.T
            + problem.measurement_covariance
        )
        gain = np.linalg.solve(
            innovation_covariance,
            observation_matrix @ predicted_covariances[t],
        ).T
        innovation = (
            problem.observations[t] - observation_matrix @ predicted_states[t]
        )
        filtered_states[t] = predicted_states[t] + gain @ innovation

        residual_map = identity - gain @ observation_matrix
        filtered_covariances[t] = (
            residual_map
            @ predicted_covariances[t]
            @ residual_map.T
            + gain @ problem.measurement_covariance @ gain.T
        )
        filtered_covariances[t] = 0.5 * (
            filtered_covariances[t] + filtered_covariances[t].T
        )

    smoothed_states = filtered_states.copy()
    smoothed_covariances = filtered_covariances.copy()
    for t in range(n_frames - 2, -1, -1):
        transition = problem.transitions[t]
        cross_covariance = filtered_covariances[t] @ transition.T
        smoother_gain = np.linalg.solve(
            predicted_covariances[t + 1],
            cross_covariance.T,
        ).T
        smoothed_states[t] = filtered_states[t] + smoother_gain @ (
            smoothed_states[t + 1] - predicted_states[t + 1]
        )
        smoothed_covariances[t] = filtered_covariances[t] + smoother_gain @ (
            smoothed_covariances[t + 1] - predicted_covariances[t + 1]
        ) @ smoother_gain.T
        smoothed_covariances[t] = 0.5 * (
            smoothed_covariances[t] + smoothed_covariances[t].T
        )

    return smoothed_states
