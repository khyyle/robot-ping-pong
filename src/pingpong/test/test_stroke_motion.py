"""Check the commanded motion across stroke segment boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
from rclpy.time import Time

from pingpong.robot_node import RECOVERY_TIME, RobotNode


@pytest.fixture
def robot():
    """Capture commands without starting ROS publishers or timers."""
    joint_messages = []
    chain = SimpleNamespace(fkin=lambda q: (
        np.zeros(3), np.eye(3), np.zeros((3, 7)), np.zeros((3, 7))
    ))
    discard = SimpleNamespace(publish=lambda msg: None)
    return SimpleNamespace(
        q_0=np.array([0.0, -0.65, 0.0, -2.15, 0.0, 1.5, 0.78]),
        q_h=np.array([0.1, -0.4, 0.1, -1.9, 0.2, 1.3, 0.6]),
        q_hdot=np.array([0.1, 3.7, -0.7, 5.2, 0.8, -0.9, -1.4]),
        t_h=0.25, t=0.0, dt=0.01, now=Time(),
        joint_names=[f'panda_joint{i}' for i in range(1, 8)],
        front_chain=chain, back_chain=chain,
        pubjoint=SimpleNamespace(publish=joint_messages.append),
        pub_front=discard, pub_back=discard,
        tfbroad=SimpleNamespace(sendTransform=lambda msg: None),
        joint_messages=joint_messages,
    )


def sample(robot, t):
    robot.t = t - robot.dt
    RobotNode.update(robot)
    msg = robot.joint_messages[-1]
    return np.array(msg.position), np.array(msg.velocity)


@pytest.mark.parametrize('boundary', ['start', 'impact', 'home'])
def test_stroke_matches_position_velocity_and_acceleration(robot, boundary):
    t = {'start': 0.0, 'impact': robot.t_h, 'home': robot.t_h + RECOVERY_TIME}[boundary]
    p, v = sample(robot, t)
    expected_p = robot.q_h if boundary == 'impact' else robot.q_0
    expected_v = robot.q_hdot if boundary == 'impact' else np.zeros(7)
    np.testing.assert_allclose(p, expected_p, atol=1e-10)
    np.testing.assert_allclose(v, expected_v, atol=1e-10)

    h = 1e-6
    p_before, v_before = sample(robot, t - h)
    p_after, v_after = sample(robot, t + h)
    np.testing.assert_allclose(p_before, p - h*v, atol=1e-8)
    np.testing.assert_allclose(p_after, p + h*v, atol=1e-8)
    # Both sides must join with zero acceleration, including the stationary holds.
    np.testing.assert_allclose((v - v_before) / h, 0.0, atol=0.005)
    np.testing.assert_allclose((v_after - v) / h, 0.0, atol=0.005)


def test_unplanned_stroke_holds_home(robot):
    robot.t_h = None
    p, v = sample(robot, 10.0)
    np.testing.assert_array_equal(p, robot.q_0)
    np.testing.assert_array_equal(v, np.zeros(7))
