import numpy as np

from utils.TransformHelpers import Rotn, eR, ep

from .KinematicChain import KinematicChain
from .simulation.environment import BALL_RADIUS
from .simulation.physics import Ball, GRAVITY, PADDLE_RESTITUTION


HIT_PLANE_X = 0.55  # ball-center x at impact, in panda_link0 (m)
FLIGHT_TIME = 0.70  # impact to landing (s)

IK_TOLERANCE = 1e-6   # stacked position (m) / orientation (rad) error norm
IK_MAX_ITERS = 200
IK_STEP = 1.0         # Newton-Raphson step scale c, 0 < c <= 1


def _align_normal(R: np.ndarray, n_d: np.ndarray) -> np.ndarray:
    """Return the smallest rotation of R whose z axis (face normal) points along n_d."""
    n = R[:, 2]
    axis = np.cross(n, n_d)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return R
    return Rotn(axis / s, np.arctan2(s, n @ n_d)) @ R


def _task(chain: KinematicChain, q: np.ndarray, p_d: np.ndarray, n_d: np.ndarray):
    """
    5-DOF task error and Jacobian for a face-center position and normal direction.

    The two orientation rows are the x/y components in the paddle face frame, so
    spin about the face normal (paddle z) is left free.
    """
    p, R, Jv, Jw = chain.fkin(q)
    e = np.concatenate([ep(p_d, p), (R.T @ eR(_align_normal(R, n_d), R))[:2]])
    J = np.vstack([Jv, (R.T @ Jw)[:2]])
    return e, J


def plan_stroke(ball: Ball, target_pos: np.ndarray, q_0: np.ndarray,
                front: KinematicChain, back: KinematicChain) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Plan a hit with the ball center on the fixed plane x = HIT_PLANE_X so the ball
    lands on the target FLIGHT_TIME seconds later. See robot_control.md.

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
    # 1. when and where the ball crosses the hitting plane
    if abs(ball.v[0]) < 1e-9:
        raise ValueError("Ball has no x velocity, so it never reaches the hitting plane.")
    t_h = (HIT_PLANE_X - ball.p[0]) / ball.v[0]
    if t_h <= 0:
        raise ValueError("Ball is moving away from the hitting plane.")
    p_h = ball.p + ball.v * t_h + 0.5 * GRAVITY * t_h**2
    v_in = ball.v + GRAVITY * t_h

    # 2. outgoing velocity that lands the ball center one radius above the target
    p_land = np.asarray(target_pos, dtype=float) + np.array([0.0, 0.0, BALL_RADIUS])
    v_out = (p_land - p_h) / FLIGHT_TIME - 0.5 * GRAVITY * FLIGHT_TIME

    # 3. paddle normal, face-center position and velocity at impact
    dv = v_out - v_in
    dv_norm = np.linalg.norm(dv)
    if dv_norm < 1e-9:
        raise ValueError("Ball already has the outgoing velocity; nothing to hit.")
    n_p = dv / dv_norm
    p_paddle = p_h - BALL_RADIUS * n_p
    v_paddle = (v_in @ n_p + dv_norm / (1 + PADDLE_RESTITUTION)) * n_p

    # 4. strike with whichever face already points closest to n_p at home
    chain = max((front, back), key=lambda c: c.fkin(q_0)[1][:, 2] @ n_p)

    # 5. Newton-Raphson for the impact configuration
    q = np.array(q_0, dtype=float)
    for _ in range(IK_MAX_ITERS):
        e, J = _task(chain, q, p_paddle, n_p)
        if np.linalg.norm(e) < IK_TOLERANCE:
            break
        q = q + IK_STEP * np.linalg.pinv(J) @ e
    else:
        raise ValueError(
            f"No arm configuration reaches the paddle pose at {np.round(p_paddle, 3)} "
            f"(residual {np.linalg.norm(e):.2e})."
        )
    q_h = q

    # 6. joint velocities: face center moves at v_paddle, no tilting of the normal
    xdot_d = np.concatenate([v_paddle, [0.0, 0.0]])
    q_hdot = np.linalg.pinv(J) @ xdot_d
    return t_h, q_h, q_hdot
