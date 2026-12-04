"""physics.py
    
    ping-pong ball flight and collision detection.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .environment import BALL_RADIUS, FLOOR_Z, NET_HEIGHT, NET_OVERHANG, TABLE

GRAVITY_ACCEL = 9.81 # m/s2
GRAVITY = np.array([0.0, 0.0, -GRAVITY_ACCEL])
PADDLE_RESTITUTION = 0.8  # assumed fraction of relative normal speed after impact

IMPACT_TIME_RESOLUTION = 1e-9 # one nanosecond
PADDLE_SEARCH_INTERVALS = 20 

@dataclass
class Ball:
    p: np.ndarray  # center (m)
    v: np.ndarray  # velocity (m/s)


@dataclass
class Paddle:
    center: np.ndarray      # center of the striking face (m)
    normal: np.ndarray      # unit normal vector along tip +Z
    velocity: np.ndarray    # velocity of the center (m/s)
    omega: np.ndarray       # angular velocity in panda_link0 (rad/s)
    radius: float = 0.09    # m, from paddle.xacro


@dataclass
class BallStep:
    """Ball state at first contact, or at the end of the interval in free flight"""
    ball: Ball
    elapsed: float
    contact_surface: str | None = None


#########
# helpers


def _ball_position_at(p0: np.ndarray, v0: np.ndarray, t: float) -> np.ndarray:
    """Return the ball center after t seconds of free flight"""
    return p0 + v0 * t + 0.5 * GRAVITY * t**2


def _paddle_at(start: Paddle, end: Paddle, s: float) -> Paddle:
    # interpolate a paddle face a fraction `s` through one short robot sample interval
    def lin_interp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (1 - s) * a + s * b

    center = lin_interp(start.center, end.center)
    normal = lin_interp(start.normal, end.normal)
    normal = normal / np.linalg.norm(normal)
    velocity = lin_interp(start.velocity, end.velocity)
    omega = lin_interp(start.omega, end.omega)
    return Paddle(center, normal, velocity, omega, start.radius)


def _inward_crossing_time(a, b, c, dt) -> float | None:
    # Find when a*t2 + b*t + c reaches zero
    for root in np.roots([a, b, c]):
        if np.isreal(root):
            t = float(root.real)

            # crossing must happen during this tick and
            # need h'(t) <= 0 for the ball to be landing on a surface
            if -1e-12 <= t <= dt + 1e-12 and 2 * a * t + b <= 0:
                return float(np.clip(t, 0, dt))
    return None


def _paddle_plane_crossing_times(ball: Ball, paddle_start: Paddle, paddle_end: Paddle, dt: float) -> Iterable[float]:
    """Yield candidate times when the ball's surface crosses the paddle face's infinite plane."""
    if np.array_equal(paddle_start.normal, paddle_end.normal):
        # With a fixed normal, the signed gap is quadratic even if the face translates.
        n = paddle_start.normal
        center_velocity = (paddle_end.center - paddle_start.center) / dt
        
        # p(t) = 1/2 g t^2 + v0*t + p0
        # h(t) = (p(t) - c(t))^T n_zpaddle - r
        t = _inward_crossing_time(0.5 * (GRAVITY @ n), (ball.v - center_velocity) @ n,
                             (ball.p - paddle_start.center) @ n - BALL_RADIUS, dt)
        if t is not None:
            yield t
        return

    def signed_gap(t: float) -> float:
        paddle_face = _paddle_at(paddle_start, paddle_end, t / dt)
        ball_position = _ball_position_at(ball.p, ball.v, t)
        return float((ball_position - paddle_face.center) @ paddle_face.normal - BALL_RADIUS)

    # Search PADDLE_SEARCH_INTERVALS within a size `dt` interval for a ball crossing
    # the paddle plane, then refine the impact time
    interval_start = 0.0
    start_gap = signed_gap(interval_start)
    for interval_index in range(1, PADDLE_SEARCH_INTERVALS + 1):
        interval_end = dt * interval_index / PADDLE_SEARCH_INTERVALS
        end_gap = signed_gap(interval_end)

        # if a crossing occurs, tighten the interval via bisection to resolution
        if start_gap >= -1e-12 and end_gap <= 1e-12 and end_gap < start_gap:
            time_lo, time_hi = interval_start, interval_end
            while time_hi - time_lo > IMPACT_TIME_RESOLUTION:
                mid_time = (time_lo + time_hi) / 2
                if signed_gap(mid_time) > 0:
                    time_lo = mid_time
                else:
                    time_hi = mid_time
            yield time_hi
        interval_start, start_gap = interval_end, end_gap


def _check_paddle_collision(ball: Ball, start: Paddle, end: Paddle, dt: float) -> BallStep | None:
    """Find the first approaching hit inside the paddle bounds over dt seconds"""
    for t in _paddle_plane_crossing_times(ball, start, end, dt):
        paddle_face = _paddle_at(start, end, t / dt)
        ball_position = _ball_position_at(ball.p, ball.v, t)

        
        offset_at_hit = ball_position - paddle_face.center
        ball_center_to_plane = offset_at_hit @ paddle_face.normal # project along paddle face normal
        
        # subtract off the ball's height along the normal to get offset in the paddle plane
        contact_offset = offset_at_hit - ball_center_to_plane * paddle_face.normal
        
        # ball must be on the paddle face
        if np.linalg.norm(contact_offset) > paddle_face.radius:
            continue
        
        # v- = v0 + gt
        ball_incoming_velocity = ball.v + t * GRAVITY
        
        # paddle_vel = v_face + w x radial
        paddle_surface_velocity = paddle_face.velocity + np.cross(paddle_face.omega, contact_offset)
        
        # compute velocity of ball along paddle normal in the paddle frame
        normal_speed = (ball_incoming_velocity - paddle_surface_velocity) @ paddle_face.normal
        
        # ball must be approaching the paddle
        if normal_speed < 0:
            # let n be the outward unit normal, u the paddle velocity at contact point,
            # s the incoming normal speed. 
            # 
            #   (v+ - u) @ n = -e * s
            # 
            # With no friction, the ball's velocity only changes along n so we can write
            # v+ = v- + change * n. Substitute into the restitution equation:
            #
            #   (v- - u) @ n + change * (n @ n) = -e * s
            #   s + change = -e * s
            #   change = -(1 + e)s
            outgoing = (
                ball_incoming_velocity - 
                (1 + PADDLE_RESTITUTION) * normal_speed * paddle_face.normal
            )
            return BallStep(Ball(ball_position, outgoing), t, "paddle")
    return None



##################
# public functions

def check_net_collision(ball: Ball, dt: float) -> BallStep | None:
    """
    Find contact with the net during free flight.

    Parameters
    ----------
    ball: Ball
        Ball state at the start of the interval.
    dt: float
        Duration to check in seconds.

    Returns
    -------
    BallStep | None
        The ball state at net contact, or None if no contact occurs.
    """
    # require the ball to actually be traveling towards the net
    if ball.v[0] == 0:
        return None
    # restrict to the current time interval, also avoiding negative times
    t = (TABLE.center_x - ball.p[0]) / ball.v[0]
    if not 0 < t <= dt:
        return None

    position = _ball_position_at(ball.p, ball.v, t)
    _, y, z = position
    within_width = abs(y - TABLE.center_y) <= TABLE.width / 2 + NET_OVERHANG
    overlaps_height = TABLE.top_z - BALL_RADIUS <= z <= TABLE.top_z + NET_HEIGHT + BALL_RADIUS
    if within_width and overlaps_height:
        return BallStep(Ball(position, ball.v + t * GRAVITY), t, "net")
    return None


def step_ball(
    ball: Ball, dt: float, paddle_intervals: Iterable[tuple[Paddle, Paddle]] = (),
) -> BallStep:
    """Advance to the earliest contact during a robot sample interval.

    Parameters
    ----------
    ball: Ball
        ball
    dt: float
        Step duration in seconds.
    paddle_intervals: Iterable[Paddle, Paddle], default=()
        Previous and current samples for the front and back of the paddle. Collisions
        are checked between these positions.

    Returns
    -------
    BallStep
        The ball's resultant state.
    """
    if dt == 0:
        return BallStep(ball, 0.0)
    
    collisions = []
    
    # check table or floor collisions
    for surface, height in (("table", TABLE.top_z), ("floor", FLOOR_Z)):
        t = _inward_crossing_time(0.5 * GRAVITY[2], ball.v[2], ball.p[2] - BALL_RADIUS - height, dt)
        if t is not None:
            ball_position = _ball_position_at(ball.p, ball.v, t)
            if surface == "floor" or TABLE.contains_xy(*ball_position[:2]):
                collision = BallStep(
                    Ball(ball_position, ball.v + t * GRAVITY), 
                    elapsed=t, contact_surface=surface
                )
                collisions.append(collision)

    collision = check_net_collision(ball, dt)
    if collision is not None:
        collisions.append(collision)
    
    # check paddle collision
    for start_paddle, end_paddle in paddle_intervals:
        collision = _check_paddle_collision(ball, start_paddle, end_paddle, dt)
        if collision is not None:
            collisions.append(collision)

    # return the collision that happens earliest within this step
    if collisions:
        return min(collisions, key=lambda contact: contact.elapsed)
    return BallStep( # return ball position over the full interval
        Ball(_ball_position_at(ball.p, ball.v, dt), ball.v + dt * GRAVITY), 
        elapsed=dt, 
        contact_surface=None
    )
