import numpy as np
import pytest
from numpy.typing import NDArray

from trajectory import constant_velocity_model, solve_block_tridiagonal_cholesky

FloatArray = NDArray[np.float64]


def _process_covariance(dt: float) -> FloatArray:
    q1, q2 = 0.4, 0.25
    return np.array(
        [
            [dt**3 / 3 * q1, 0, dt**2 / 2 * q1, 0],
            [0, dt**3 / 3 * q2, 0, dt**2 / 2 * q2],
            [dt**2 / 2 * q1, 0, dt * q1, 0],
            [0, dt**2 / 2 * q2, 0, dt * q2],
        ]
    )


def _weighted_trajectory_system(
    mask: tuple[bool, ...],
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Build block normal equations and an independent whitened-QR reference."""
    rng = np.random.default_rng(23)
    n_frames = len(mask)
    state_size = 4
    transitions = [
        constant_velocity_model(dt)[0]
        for dt in (0.5, 1.0, 1.5, 0.75, 1.25, 0.6)[: n_frames - 1]
    ]
    process_covariances = [
        _process_covariance(dt)
        for dt in (0.5, 1.0, 1.5, 0.75, 1.25, 0.6)[: n_frames - 1]
    ]

    truth = np.empty((n_frames, state_size))
    truth[0] = [12.0, -4.0, 0.8, 0.2]
    for t, (transition, covariance) in enumerate(
        zip(transitions, process_covariances), start=1
    ):
        truth[t] = transition @ truth[t - 1] + np.linalg.cholesky(
            covariance
        ) @ rng.standard_normal(state_size)

    observation_matrix = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    )
    measurement_covariance = np.diag([1.5**2, 2.0**2])
    observations = np.array(
        [
            observation_matrix @ state
            + rng.multivariate_normal(np.zeros(2), measurement_covariance)
            for state in truth
        ]
    )

    # Frame 0 is represented by this initialization prior; do not add it again
    # as a separate measurement factor.
    prior_mean = np.r_[observations[0], 0.0, 0.0]
    prior_covariance = np.diag([1.5**2, 2.0**2, 25.0**2, 25.0**2])

    diagonal = np.zeros((n_frames, state_size, state_size))
    lower = np.zeros((n_frames - 1, state_size, state_size))
    rhs = np.zeros((n_frames, state_size))
    whitened_rows = []
    whitened_targets = []

    def add_factor(
        time_blocks: list[tuple[int, FloatArray]],
        target: FloatArray,
        covariance: FloatArray,
    ) -> None:
        design = np.zeros((target.size, n_frames * state_size))
        for frame, block in time_blocks:
            start = frame * state_size
            design[:, start : start + state_size] = block

        cholesky = np.linalg.cholesky(covariance)
        whitened_rows.append(np.linalg.solve(cholesky, design))
        whitened_targets.append(np.linalg.solve(cholesky, target))
        precision = np.linalg.solve(covariance, np.eye(target.size))

        for row_frame, row_block in time_blocks:
            rhs[row_frame] += row_block.T @ precision @ target
            for col_frame, col_block in time_blocks:
                contribution = row_block.T @ precision @ col_block
                if row_frame == col_frame:
                    diagonal[row_frame] += contribution
                elif row_frame == col_frame + 1:
                    lower[row_frame - 1] += contribution

    identity = np.eye(state_size)
    add_factor([(0, identity)], prior_mean, prior_covariance)
    for t, (transition, covariance) in enumerate(
        zip(transitions, process_covariances), start=1
    ):
        add_factor(
            [(t - 1, -transition), (t, identity)],
            np.zeros(state_size),
            covariance,
        )
    for t, observed in enumerate(mask):
        if t > 0 and observed:
            add_factor(
                [(t, observation_matrix)],
                observations[t],
                measurement_covariance,
            )

    diagonal = 0.5 * (diagonal + diagonal.swapaxes(1, 2))
    design = np.vstack(whitened_rows)
    target = np.concatenate(whitened_targets)
    return diagonal, lower, rhs, design, target


def _dense_from_blocks(diagonal: FloatArray, lower: FloatArray) -> FloatArray:
    n_blocks, block_size, _ = diagonal.shape
    matrix = np.zeros((n_blocks * block_size, n_blocks * block_size))
    for i, block in enumerate(diagonal):
        start = i * block_size
        matrix[start : start + block_size, start : start + block_size] = block
    for i, block in enumerate(lower, start=1):
        row = slice(i * block_size, (i + 1) * block_size)
        col = slice((i - 1) * block_size, i * block_size)
        matrix[row, col] = block
        matrix[col, row] = block.T
    return matrix


@pytest.mark.parametrize(
    "mask",
    [
        (True, True, True, True, True, True, True),
        (True, False, True, False, False, True, True),
        (True, True, False, True, False, False, True),
    ],
)
def test_matches_dense_qr_for_weighted_trajectory(mask):
    diagonal, lower, rhs, design, target = _weighted_trajectory_system(mask)

    actual = solve_block_tridiagonal_cholesky(diagonal, lower, rhs)
    orthogonal, upper = np.linalg.qr(design, mode="reduced")
    expected = np.linalg.solve(upper, orthogonal.T @ target).reshape(rhs.shape)
    dense_normal_matrix = _dense_from_blocks(diagonal, lower)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        dense_normal_matrix @ actual.reshape(-1),
        rhs.reshape(-1),
        rtol=1e-9,
        atol=1e-9,
    )


def test_single_block_accepts_flat_rhs():
    diagonal = np.array([[[4.0, 1.0], [1.0, 3.0]]])
    lower = np.empty((0, 2, 2))
    rhs = np.array([2.0, -1.0])

    actual = solve_block_tridiagonal_cholesky(diagonal, lower, rhs)

    np.testing.assert_allclose(actual, np.linalg.solve(diagonal[0], rhs))
    assert actual.shape == rhs.shape


def test_rejects_inconsistent_block_shapes():
    with pytest.raises(ValueError, match="lower_blocks"):
        solve_block_tridiagonal_cholesky(
            np.tile(np.eye(2), (3, 1, 1)),
            np.zeros((1, 2, 2)),
            np.zeros((3, 2)),
        )


def test_reports_non_positive_definite_system():
    diagonal = np.array([[[1.0, 0.0], [0.0, -1.0]]])

    with pytest.raises(np.linalg.LinAlgError, match="block 0"):
        solve_block_tridiagonal_cholesky(
            diagonal,
            np.empty((0, 2, 2)),
            np.ones((1, 2)),
        )
