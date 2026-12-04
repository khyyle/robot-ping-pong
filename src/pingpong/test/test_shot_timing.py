"""Replay timing-search regressions through the shot service and simulator ticks."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from pingpong import KinematicChain
from pingpong.simulation.environment import BALL_RADIUS, TABLE, TARGET_RADIUS
from pingpong.simulation.physics import Ball, step_ball
from pingpong.simulation.sim_node import SimNode, SimStage
import pytest
import rclpy
from rclpy.task import Future
from std_srvs.srv import Trigger


MODEL_PATH = Path(__file__).resolve().parents[1] / 'urdf' / 'panda_paddle.urdf'


@pytest.fixture
def sim(monkeypatch, request):
    """Load the launch model directly so the test can run without RViz or a publisher."""
    monkeypatch.setattr(KinematicChain, 'read_HTML', lambda node: MODEL_PATH.read_text())
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'OFF')
    rclpy.init()
    request.addfinalizer(rclpy.shutdown)
    node = SimNode('test_shot_timing', Future())
    request.addfinalizer(node.shutdown)
    return node


def play_return(sim):
    """Require paddle contact and a descending target hit. Return flight time to one tick."""
    reply = sim.start_shot(Trigger.Request(), Trigger.Response())
    assert reply.success, reply.message
    impact_tick = None
    for _ in range(round(3 / sim.dt)):
        sim.update()
        if impact_tick is None and sim.stage == SimStage.RETURNING:
            impact_tick = sim.stroke_time
        if sim.stage == SimStage.CHOOSING:
            break

    assert impact_tick is not None, 'The ball missed the paddle'
    assert sim.stage == SimStage.CHOOSING, 'The shot did not finish'
    assert sim.ball.v[2] < 0
    assert sim.ball.p[2] == pytest.approx(TABLE.top_z + BALL_RADIUS)
    assert np.linalg.norm(sim.ball.p[:2] - sim.scene.target[:2]) <= TARGET_RADIUS
    return sim.stroke_time - impact_tick


def test_default_shot_hits_target(sim):
    play_return(sim)


def test_plane_crossing_between_ticks_hits_target(sim):
    # The old 0.075 s crossing lies halfway between two paddle samples.
    sim.scene.release.p = np.array([0.70, 0.0, 0.40])
    play_return(sim)
    tick = sim.robot.t_h / sim.dt
    assert tick == pytest.approx(round(tick))


@pytest.mark.parametrize('release', [(1.35, 0.0, 1.20), (1.05, 0.85, 0.60)])
def test_impact_angles_respect_arm_model(sim, release):
    sim.scene.release.p = np.array(release)
    play_return(sim)
    model = ElementTree.parse(MODEL_PATH)
    for name, angle in zip(sim.robot.joint_names, sim.robot.q_h, strict=True):
        limit = model.find(f"joint[@name='{name}']/limit")
        assert float(limit.attrib['lower']) <= angle <= float(limit.attrib['upper']), name


def test_short_feed_hit_before_first_table_contact(sim):
    sim.scene.release.p = np.array([1.35, 0.0, 0.40])
    # The old plane crossing was at 0.40 s, after the feed landed.
    first_contact = step_ball(sim.scene.release, 0.40)
    assert first_contact.contact_surface == 'table'
    play_return(sim)
    assert 0 < sim.robot.t_h < first_contact.elapsed < 0.40


def test_near_net_target_requires_a_longer_return(sim):
    # A vertical drop fixes x. Even from its highest point the 0.70 s arc clips the net.
    sim.scene.release = Ball(np.array([0.55, 0.0, 0.50]), np.zeros(3))
    sim.scene.target = np.array([TABLE.center_x + TARGET_RADIUS, 0.0, TABLE.top_z])
    flight_time = play_return(sim)
    assert flight_time > 0.70 + sim.dt


def test_successful_candidate_leaves_selected_stroke_intact(sim):
    robot = sim.robot
    robot.plan_stroke(sim.scene.release, sim.scene.target)
    selected_time = robot.t_h
    selected_angles = robot.q_h.copy()
    selected_speeds = robot.q_hdot.copy()

    short_feed = Ball(np.array([1.35, 0.0, 0.40]), sim.scene.release.v)
    incoming = step_ball(short_feed, 0.34).ball
    angles, speeds = robot._solve_impact(incoming, sim.scene.target, 0.70)
    assert angles.shape == speeds.shape == (7,)
    assert robot.t_h == selected_time
    np.testing.assert_array_equal(robot.q_h, selected_angles)
    np.testing.assert_array_equal(robot.q_hdot, selected_speeds)


def test_unreachable_feed_rejected_without_replacing_previous_stroke(sim):
    robot = sim.robot
    robot.plan_stroke(sim.scene.release, sim.scene.target)
    previous = robot.t_h, robot.q_h.copy(), robot.q_hdot.copy()
    sim.scene.release.p[1] = 5.0  # Outside the arm's reach for the entire incoming path.
    reply = sim.start_shot(Trigger.Request(), Trigger.Response())
    assert not reply.success
    assert sim.stage == SimStage.CHOOSING
    assert robot.t_h == previous[0]
    np.testing.assert_array_equal(robot.q_h, previous[1])
    np.testing.assert_array_equal(robot.q_hdot, previous[2])
