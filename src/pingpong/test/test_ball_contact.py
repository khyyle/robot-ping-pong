"""test_ball_contact.py
    Test module for ball contact detection and collision physics.

    To run the tests:
        PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src/pingpong python -m pytest -q \
        src/pingpong/test/test_ball_contact.py
"""

import numpy as np
from pingpong.simulation.physics import Ball, GRAVITY, Paddle, PADDLE_RESTITUTION, step_ball
from pingpong.simulation.environment import BALL_RADIUS, FLOOR_Z, TABLE
import pytest


DT = 0.01  # seconds
FACE_HEIGHT = 0.8  # meters above the robot base


def _paddle_face(
    center: tuple[float, float, float],
    normal: tuple[float, float, float],
    *,
    velocity: tuple[float, float, float] = (0, 0, 0),
    omega: tuple[float, float, float] = (0, 0, 0),
) -> Paddle:
    return Paddle(
        center=np.array(center, dtype=float),
        normal=np.array(normal, dtype=float),
        velocity=np.array(velocity, dtype=float),
        omega=np.array(omega, dtype=float),
    )


@pytest.mark.parametrize('from_front', [True, False], ids=['front-hit', 'back-hit'])
@pytest.mark.parametrize('far_face_first', [True, False], ids=['far-first', 'near-first'])
def test_fast_ball_bounces_off_the_first_face(from_front: bool, far_face_first: bool) -> None:
    front = _paddle_face((0, 0, FACE_HEIGHT), (1, 0, 0))
    back = _paddle_face((-0.015, 0, FACE_HEIGHT), (-1, 0, 0))
    near, far = (front, back) if from_front else (back, front)
    faces = (far, near) if far_face_first else (near, far)
    center_distance = 0.10
    incoming_speed = 20.0
    ball = Ball(near.center + center_distance * near.normal, -incoming_speed * near.normal)

    # the ball must not count a collision with the far face of the paddle
    assert step_ball(ball, DT, [(far, far)]).contact_surface is None

    hit = step_ball(ball, DT, [(face, face) for face in faces])

    impact_time = (center_distance - BALL_RADIUS) / incoming_speed
    rebound_speed = PADDLE_RESTITUTION * incoming_speed
    assert hit.contact_surface == 'paddle'
    assert hit.elapsed == pytest.approx(impact_time, abs=1e-8)
    assert hit.ball.v == pytest.approx(rebound_speed * near.normal + GRAVITY * impact_time)

    remaining = DT - hit.elapsed
    returned = step_ball(hit.ball, remaining)
    expected_x = near.center[0] + near.normal[0] * (BALL_RADIUS + rebound_speed * remaining)
    assert returned.ball.p[0] == pytest.approx(expected_x)


def test_off_center_hit_uses_the_velocity_at_the_contact_point() -> None:
    center_speed = 4.0
    angular_speed = 10.0
    contact_y = 0.05
    impact_time = DT / 2
    half_angle = angular_speed * impact_time

    def make_paddle_sample(x: float, angle: float) -> Paddle:
        return _paddle_face(
            (x, 0, FACE_HEIGHT),
            # Rot_z(theta)n_x = [cos(angle), sin(angle), 0]
            (np.cos(angle), np.sin(angle), 0),
            velocity=(center_speed, 0, 0),
            omega=(0, 0, angular_speed),
        )

    # The two angles straddle zero, so the normal points along +X at impact.
    start = make_paddle_sample(0, -half_angle)
    end = make_paddle_sample(center_speed * DT, half_angle)
    ball_x = center_speed * impact_time + BALL_RADIUS
    ball = Ball(np.array([ball_x, contact_y, FACE_HEIGHT]), np.zeros(3))

    hit = step_ball(ball, DT, [(start, end)])

    # At a point offset along +Y, rotation about +Z contributes velocity along -X.
    surface_speed_x = center_speed - angular_speed * contact_y
    assert hit.contact_surface == 'paddle'
    assert hit.elapsed == pytest.approx(impact_time, abs=1e-8)
    assert hit.ball.v[0] == pytest.approx((1 + PADDLE_RESTITUTION) * surface_speed_x)


@pytest.mark.parametrize(
    'x, y, velocity_x',
    [
        pytest.param(0.06, 0.12, -10.0, id='crosses-plane-outside-disk'),
        pytest.param(BALL_RADIUS, 0.0, 10.0, id='touching-and-moving-away'),
    ],
)
def test_paddle_miss(x: float, y: float, velocity_x: float) -> None:
    front = _paddle_face((0, 0, FACE_HEIGHT), (1, 0, 0))
    ball = Ball(np.array([x, y, FACE_HEIGHT]), np.array([velocity_x, 0, 0]))

    assert step_ball(ball, DT, [(front, front)]).contact_surface is None


def test_rotating_face_rejects_a_ball_crossing_from_behind() -> None:
    angle = 0.02
    omega = (0.0, 0.0, angle / DT)
    center = (0.0, 0.0, FACE_HEIGHT)
    start = _paddle_face(center, (1, 0, 0), omega=omega)
    end = _paddle_face(center, (np.cos(angle), np.sin(angle), 0), omega=omega)
    
    # a ball traveling from x = -0.03 to 0.05, crossing the face on its way out.
    ball = Ball(np.array([-0.03, 0, FACE_HEIGHT]), np.array([8.0, 0, 0]))

    assert step_ball(ball, DT, [(start, end)]).contact_surface is None


def test_finds_brief_contact_with_a_downward_facing_paddle() -> None:
    paddle = _paddle_face((0, 0, FACE_HEIGHT), (0, 0, -1))
    entry_time, exit_time = 0.0001, 0.0004
    contact_z = FACE_HEIGHT - BALL_RADIUS
    
    # choose a path so that the ball starts and ends below the paddle but reaches
    # the paddle on the ascent. We can write the kinematic equation in factored form
    # z(t) - contact_z = g_z/2 * (t - entry) * (t - exit). Expanding gives: 
    #   z(t) = [contact_z + 1/2 g_z * entry_time * exit_time] 
    #          + [-1/2g_z*(entry_time + exit_time)] + 1/2g_z*t^2
    initial_z = contact_z + 0.5 * GRAVITY[2] * entry_time * exit_time
    initial_vz = -0.5 * GRAVITY[2] * (entry_time + exit_time)
    ball = Ball(np.array([0, 0, initial_z]), np.array([0, 0, initial_vz]))

    hit = step_ball(ball, DT, [(paddle, paddle)])

    assert hit.contact_surface == 'paddle'
    assert hit.elapsed == pytest.approx(entry_time, abs=1e-10)


def test_table_ends_shot_before_later_paddle_contact() -> None:
    paddle = _paddle_face((1, 0, TABLE.top_z - 0.01), (0, 0, 1))
    contact_z = TABLE.top_z + BALL_RADIUS
    ball = Ball(np.array([1, 0, contact_z + 0.01]), np.array([0, 0, -3.0]))

    hit = step_ball(ball, DT, [(paddle, paddle)])

    assert hit.contact_surface == 'table'
    assert hit.ball.p[2] == pytest.approx(contact_z)


def test_ball_hits_net_when_crossing_below_net_height() -> None:
    position = np.array([TABLE.center_x - 0.01, TABLE.center_y, TABLE.top_z + 0.08])
    ball = Ball(position, np.array([2.0, 0, 0]))

    assert step_ball(ball, DT).contact_surface == 'net'


def test_ball_beyond_far_edge_lands_on_floor() -> None:
    position = np.array([TABLE.far_x + 1, TABLE.center_y, FLOOR_Z + BALL_RADIUS + 0.01])
    ball = Ball(position, np.array([0, 0, -2.0]))

    assert step_ball(ball, DT).contact_surface == 'floor'


def test_ball_leaving_table_lands_on_its_return() -> None:
    upward_speed = 1.0
    ball = Ball(np.array([1, 0, TABLE.top_z + BALL_RADIUS]), np.array([0, 0, upward_speed]))

    landing = step_ball(ball, 0.25)

    assert landing.contact_surface == 'table'
    assert landing.elapsed == pytest.approx(-2 * upward_speed / GRAVITY[2])
