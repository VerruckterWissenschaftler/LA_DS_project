
import numpy as np
import pytest

from trajectory import constant_velocity_model


def test_transition_matrix():
    F, H = constant_velocity_model(1.0)

    assert F.shape == (4, 4)
    assert H.shape == (2, 4)


def test_position_update():
    F, _ = constant_velocity_model(1.0)

    x = np.array([0, 0, 2, 3], dtype=float)

    next_state = F @ x

    np.testing.assert_allclose(
        next_state,
        [2, 3, 2, 3]
    )


def test_invalid_dt():
    with pytest.raises(ValueError):
        constant_velocity_model(0)
