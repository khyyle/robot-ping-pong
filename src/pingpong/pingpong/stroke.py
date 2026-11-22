import numpy as np

from .KinematicChain import KinematicChain
from .simulation.environment import BALL_RADIUS
from .simulation.physics import Ball, GRAVITY, PADDLE_RESTITUTION, step_ball


HIT_PLANE_X = 0.55  # ball-center x at impact, in panda_link0 (m)
FLIGHT_TIME = 0.70  # impact to landing (s)


def plan_stroke(ball: Ball, target_pos: np.ndarray, q_0: np.ndarray,
                front: KinematicChain, back: KinematicChain) -> tuple[float, np.ndarray, np.ndarray]:
    """
    TODO: plan a hit at a specified plane

    Parameters
    ----------
    ball: Ball
        Position and velocity at release in panda_link0.
    target_pos: np.ndarray
        Target center on the tabletop
    q_0: np.ndarray
        Initial joint configuration.
    front, back: KinematicChain
        Kinematic chains for front and back paddle.

    Returns
    -------
    t_h: float
        Time from release to impact (s)
    q_h: np.ndarray
        Joint positions at impact (rad) 
    q_hdot: np.ndarray
        Joint velocities at impact (rad/s)

    Raises
    ------
    ValueError
        If no feasible shot exists (ex: ball out of robot workspace)
    """
    raise NotImplementedError()