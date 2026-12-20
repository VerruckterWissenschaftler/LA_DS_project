import numpy as np
import pytest

from trajectory import (
    build_block_normal_equations,
    constant_velocity_model,
    continuous_acceleration_covariance,
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)


def _noisy_observations(mask):
    rng = np.random.default_rng(108)
    n_frames = len(mask)
    time_steps = np.linspace(0.6, 1.4, n_frames - 1)
    spectral_density = np.array([0.08, 0.05])
    measurement_std = np.array([1.5, 2.0])
    transitions = [constant_velocity_model(float(dt))[0] for dt in time_steps]
    process_covariances = [
        continuous_acceleration_covariance(float(dt), spectral_density)
        for dt in time_steps
    ]

    states = np.empty((n_frames, 4))
    states[0] = [120.0, 80.0, 1.5, -0.3]
    for t, (transition, covariance) in enumerate(
        zip(transitions, process_covariances),
        start=1,
    ):
        states[t] = (
            transition @ states[t - 1]
            + np.linalg.cholesky(covariance) @ rng.standard_normal(4)
        )

    observations = states[:, :2] + rng.normal(
        scale=measurement_std,
        size=(n_frames, 2),
    )
    observations[~np.asarray(mask)] = np.nan
    return observations, time_steps, measurement_std, spectral_density


def _dense_from_blocks(system):
    n_frames, block_size, _ = system.diagonal_blocks.shape
    dense = np.zeros((n_frames * block_size, n_frames * block_size))
    for t, block in enumerate(system.diagonal_blocks):
        start = t * block_size
        dense[start : start + block_size, start : start + block_size] = block
    for t, block in enumerate(system.lower_blocks, start=1):
        row = slice(t * block_size, (t + 1) * block_size)
        col = slice((t - 1) * block_size, t * block_size)
        dense[row, col] = block
        dense[col, row] = block.T
    return dense


@pytest.mark.parametrize(
    "mask",
    [
        (True,) * 14,
        (True, False, True, True, False, True, False, True, True, True, False, True, True, True),
        (True, True, True, False, False, False, False, True, True, False, False, True, True, True),
    ],
)
def test_block_qr_and_rts_agree_for_identical_observations(mask):
    observations, dts, measurement_std, spectral_density = _noisy_observations(mask)
    options = {
        "measurement_std": measurement_std,
        "acceleration_spectral_density": spectral_density,
        "initial_velocity_std": 12.0,
    }

    block = solve_batch_block_cholesky(observations, dts, **options)
    dense_qr = solve_batch_dense_qr(observations, dts, **options)
    rts = rts_smoother(observations, dts, **options)
    system = build_block_normal_equations(observations, dts, **options)

    np.testing.assert_allclose(block, dense_qr, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(block, rts, rtol=1e-8, atol=1e-8)
    normal_residual = (
        _dense_from_blocks(system) @ block.reshape(-1) - system.rhs.reshape(-1)
    )
    assert np.linalg.norm(normal_residual, ord=np.inf) < 1e-8
    assert np.isfinite(block).all()


def test_single_frame_uses_initial_detection_once():
    observations = np.array([[10.0, -3.0]])
    measurement_std = np.array([2.0, 4.0])
    options = {
        "measurement_std": measurement_std,
        "acceleration_spectral_density": (0.2, 0.1),
        "initial_velocity_std": 20.0,
    }
    system = build_block_normal_equations(observations, np.empty(0), **options)
    expected_precision = np.diag([1 / 4.0, 1 / 16.0, 1 / 400.0, 1 / 400.0])
    expected_state = np.array([10.0, -3.0, 0.0, 0.0])

    np.testing.assert_allclose(system.diagonal_blocks[0], expected_precision)
    np.testing.assert_allclose(system.rhs[0], expected_precision @ expected_state)
    np.testing.assert_allclose(
        solve_batch_block_cholesky(observations, np.empty(0), **options)[0],
        expected_state,
    )
    np.testing.assert_allclose(
        rts_smoother(observations, np.empty(0), **options)[0],
        expected_state,
    )


def test_estimators_agree_at_video_frame_rate():
    observations = np.array(
        [
            [100.0, 80.0],
            [np.nan, np.nan],
            [104.0, 79.0],
            [106.0, 79.5],
        ]
    )
    dts = np.full(len(observations) - 1, 1 / 25)
    options = {
        "measurement_std": (2.0, 2.0),
        "acceleration_spectral_density": (20.0, 20.0),
        "initial_velocity_std": 50.0,
    }

    block = solve_batch_block_cholesky(observations, dts, **options)
    dense_qr = solve_batch_dense_qr(observations, dts, **options)
    rts = rts_smoother(observations, dts, **options)

    np.testing.assert_allclose(block, dense_qr, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(block, rts, rtol=1e-8, atol=1e-8)


def test_requires_observed_initial_frame():
    observations = np.array([[np.nan, np.nan], [2.0, 3.0]])

    with pytest.raises(ValueError, match="first frame"):
        solve_batch_block_cholesky(
            observations,
            [1.0],
            measurement_std=1.0,
            acceleration_spectral_density=1.0,
        )


def test_rejects_partially_missing_observation():
    observations = np.array([[1.0, 2.0], [np.nan, 3.0]])

    with pytest.raises(ValueError, match="two observed coordinates"):
        rts_smoother(
            observations,
            [1.0],
            measurement_std=1.0,
            acceleration_spectral_density=1.0,
        )


def test_rejects_invalid_time_steps():
    observations = np.array([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="finite positive"):
        solve_batch_dense_qr(
            observations,
            [0.0],
            measurement_std=1.0,
            acceleration_spectral_density=1.0,
        )
