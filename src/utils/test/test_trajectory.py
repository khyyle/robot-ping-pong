"""Check the boundary conditions promised by the trajectory helpers."""

import numpy as np
import pytest

from utils.TrajectoryUtils import spline5


@pytest.mark.parametrize('duration', [0.25, 0.55, 2.0])
def test_quintic_matches_position_velocity_and_acceleration(duration):
    p0, pf = np.array([0.2, -0.4]), np.array([0.8, 0.1])
    v0, vf = np.array([0.3, -0.2]), np.array([-0.1, 0.5])
    a0, af = np.array([1.2, -0.7]), np.array([-0.4, 0.9])

    def sample(t):
        return spline5(t, duration, p0, pf, v0, vf, a0, af)

    for t, position, velocity, acceleration in (
        (0.0, p0, v0, a0), (duration, pf, vf, af)
    ):
        p, v = sample(t)
        np.testing.assert_allclose(p, position, atol=1e-10)
        np.testing.assert_allclose(v, velocity, atol=1e-10)
        h = duration * 1e-5
        # One-sided differences keep every sample within the segment.
        if t == 0.0:
            measured_a = (-3*v + 4*sample(h)[1] - sample(2*h)[1]) / (2*h)
        else:
            measured_a = (3*v - 4*sample(t-h)[1] + sample(t-2*h)[1]) / (2*h)
        np.testing.assert_allclose(measured_a, acceleration, atol=1e-5)
