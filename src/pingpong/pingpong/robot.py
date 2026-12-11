'''robot.py
    
    Plan and executes a stroke for the 7DOF Franka Panda with a paddle attachment
    (`urdf/panda_paddle.urdf.xacro).

    Publish:    /joint_states           sensor_msgs/msg/JointState
                    commanded joint positions and velocities
                /tf                     /tf2_msgs/msg/TFMessage
                    'desired' frame visualization in RViz
'''

from geometry_msgs.msg import TransformStamped
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
import tf2_ros

from .simulation.physics import Ball, Paddle, GRAVITY, PADDLE_RESTITUTION, step_ball
from .simulation.environment import BALL_RADIUS, SIM_DT, TABLE

from .KinematicChain import KinematicChain

from utils.TrajectoryUtils import spline5
from utils.TransformHelpers import ep, pxyz, Transform_from_Rp

RECOVERY_TIME = 2  # impact to rest at home (s)

ANGLE_OVERSHOOT_WEIGHT = 2

MIN_HIT_X = 0.10
MAX_HIT_X = 0.80
MAX_HIT_TIME_SAMPLES = 20

MIN_FLIGHT_TIME = 0.30
MAX_FLIGHT_TIME = 4.00
FLIGHT_TIME_SAMPLES = 20

IK_POSITION_TOLERANCE = 1e-6  # m
IK_ANGLE_TOLERANCE = 1e-6     # rad
IK_MAX_ITERS = 300
IK_STEP = 1.0         # Newton-Raphson step scale c, 0 < c <= 1

LAMBDA_SECONDARY = 0.05 # initial midpoint gain
SECONDARY_FADE_ITERS = 200

SLIDE_WEIGHT = 0.04
MAX_CONTACT_OFFSET = 0.08

_ShotCandidate = tuple[float, np.ndarray, np.ndarray]  # (t_h, q_h, q_hdot)


def _sample_joint_spline(duration, q_start, q_end, qdot_start, qdot_end) -> tuple[np.ndarray, np.ndarray]:
    sample_dt = SIM_DT / 2
    times = np.arange(round(duration / sample_dt))[:, None] * sample_dt
    return spline5(times, duration, q_start, q_end, qdot_start, qdot_end, 0, 0)


def _candidate_hit_times(ball: Ball) -> list[float]:
    """
    Sample times on the incoming ball's path before its first table, net, or floor contact.

    Parameters
    ----------
    ball: Ball
        Initial state of the ball at release

    Returns
    -------
    list[float]
        Times in seconds after release, earliest first
    """
    # search over the full interval by passing np.inf
    first_contact_time = step_ball(ball, np.inf).elapsed

    last_tick = int(first_contact_time / SIM_DT)

    # paddle must hit strictly before first surface contact.
    if last_tick * SIM_DT >= first_contact_time:
        last_tick -= 1

    # if there are more ticks than samples, return an evenly spaced list of times
    if last_tick > MAX_HIT_TIME_SAMPLES:
        ticks = np.linspace(1, last_tick, MAX_HIT_TIME_SAMPLES)
        return [round(tick) * SIM_DT for tick in ticks]

    # otherwise, return times with their nominal increments
    return [tick * SIM_DT for tick in range(1, last_tick + 1)]


def _outgoing_velocity(hit_pos: np.ndarray, target_pos: np.ndarray, flight_time: float) -> np.ndarray:
    """Return the ball velocity needed to land on the target after flight_time seconds."""
    landing_center = np.asarray(target_pos, dtype=float) + np.array([0.0, 0.0, BALL_RADIUS])
    return (landing_center - hit_pos) / flight_time - 0.5 * GRAVITY * flight_time


def _candidate_flight_times(ball_at_hit: Ball, target_pos: np.ndarray) -> list[float]:
    """
    Find flight times from the ball's position at a candidate hit time to the target.

    Parameters
    ----------
    ball_at_hit: Ball
        Incoming ball state at a chosen paddle impact time.
    target_pos: np.ndarray
        Center of the target on the tabletop.

    Returns
    -------
    list[float]
        Flight times in seconds for which the ball clears the net and first
        touches the table at the target while descending.
    """
    p_h = ball_at_hit.p
    if not p_h[0] < TABLE.center_x < target_pos[0]:
        return []

    flight_times = []
    for flight_time in np.linspace(MIN_FLIGHT_TIME, MAX_FLIGHT_TIME, FLIGHT_TIME_SAMPLES):
        v_out = _outgoing_velocity(p_h, target_pos, flight_time)
        landing = step_ball(Ball(p_h, v_out), flight_time)

        if (landing.contact_surface == "table"
            and landing.ball.v[2] < 0
            and abs(landing.elapsed - flight_time) <= 1e-8):
            flight_times.append(flight_time)
    return flight_times


class Robot:

    def __init__(self, node: Node) -> None:
        self.clock = node.get_clock()  # ROS time for RViz message headers

        #####################################################################
        # these match the joints declared in `franka_description/robots/panda_arm.urdf`
        self.joint_names = [f"panda_joint{i}" for i in range(1, 8)]

        self.front_chain = KinematicChain(node, "panda_link0", "paddle_front_face", self.joint_names)
        self.back_chain = KinematicChain(node, "panda_link0", "paddle_back_face", self.joint_names)

        self.front_contact_chain = KinematicChain(node, "panda_link0", "front_contact", self.joint_names + ["front_contact_x", "front_contact_y"])
        self.back_contact_chain = KinematicChain(node, "panda_link0", "back_contact", self.joint_names + ["back_contact_x", "back_contact_y"])
        
        self.q_0 = np.array([0.0, -0.65, 0.0, -2.15, 0.0, 1.5, 0.78]) # manually tested home configuration
        self.t_h: float | None = None                                 # time of contact
        self._check_fallback_speed = False

        self.lower_joint_bounds, self.upper_joint_bounds = self.front_chain.position_bounds.T
        self.q_mid = (self.lower_joint_bounds + self.upper_joint_bounds) / 2

        #####################################################################
        # Publish the joints and the desired frame through the sim node for RViz.
        self.pubjoint = node.create_publisher(JointState, '/joint_states', 10)
        self.tfbroad = tf2_ros.TransformBroadcaster(node)

    def plan_stroke(self, ball: Ball, target_pos: np.ndarray) -> None:
        """
        Prepares the Robot class for update() by computing and updating 
        its hitting time, joint configuration, and joint velocity.

        This function handles the following:
        1) Grid search over hit times and return flight times for both off center and
        on center contact
        2) For each candidate shot, solve robot IK via newton raphson
        3) Select the lowest-cost converged stroke, or the closest IK attempt if none converged

        Parameters
        ----------
        ball: Ball
            Position and velocity at release in panda_link0.
        target_pos: np.ndarray
            Target center on the tabletop

        Raises
        ------
        ValueError
            If no IK attempt converges, after storing the closest stroke for playback.
        """
        self.t_h = None
        candidate_strokes = []
        converged = []

        for t_h in _candidate_hit_times(ball):
            ball_at_hit = step_ball(ball, t_h).ball
            for flight_time in _candidate_flight_times(ball_at_hit, target_pos):
                q_h, q_hdot, error, pose_converged = self._solve_impact(ball_at_hit, target_pos, flight_time)
                stroke = (t_h, q_h, q_hdot)
                candidate_strokes.append((error, stroke))
                if pose_converged:
                    converged.append(stroke)

        if not candidate_strokes:
            # No impact/return time pair to try. Hold home while the ball plays out.
            return

        if not converged:
            min_error, closest_stroke = min(candidate_strokes, key=lambda candidate: candidate[0])

            t_h, q_h, q_hdot = closest_stroke
            _, swing_rates = _sample_joint_spline(t_h, self.q_0, q_h, 0, q_hdot)
            _, recovery_rates = _sample_joint_spline(RECOVERY_TIME, q_h, self.q_0, q_hdot, 0)
            speed_ratio = np.max(np.abs(np.vstack((swing_rates, recovery_rates))) / self.front_chain.speed_limits)
            if speed_ratio <= 3:
                self.t_h, self.q_h, self.q_hdot = closest_stroke
                raise ValueError(f"Impact IK did not converge (residual {min_error:.2e}).")

        if converged:
            self.t_h, self.q_h, self.q_hdot = self._select_shot_candidate(converged)

    def _solve_impact(
        self, ball_at_hit: Ball, target_pos: np.ndarray, flight_time: float,
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """
        Solve for the arm's q_h and q_hdot.

        This method makes some simplifying choices:
        - the paddle's tilt rate at impact is zero
        - the contact point is fixed at the center unless off_center allows it to slide

        Returns
        -------
        tuple[np.ndarray, np.ndarray, float, bool]
            Arm angles, joint rates, sum of position and angle errors for
            fallback ranking, and whether both pose tolerances were met.
        """
        p_h, v_in = ball_at_hit.p, ball_at_hit.v
        v_out = _outgoing_velocity(p_h, target_pos, flight_time)

        # Paddle normal, contact position and velocity at impact.
        dv = v_out - v_in
        dv_norm = np.linalg.norm(dv)
        if dv_norm < 1e-9:
            # we dont need to move the paddle, the ball will hit the target
            return self.q_0, np.zeros_like(self.q_0), 0.0, True
        n_d = dv / dv_norm
        p_paddle = p_h - BALL_RADIUS * n_d
        v_paddle = (v_in @ n_d + dv_norm / (1 + PADDLE_RESTITUTION)) * n_d

        # Strike with whichever face already points closest to n_d at home.
        chain = max((self.front_chain, self.back_chain), key=lambda c: c.fkin(self.q_0)[1][:, 2] @ n_d)

        # Newton-Raphson for the impact configuration.
        q_h = np.concatenate((self.q_0, [0.0, 0.0])) # start at paddle center
        panda_movement_magnitude = self.upper_joint_bounds - self.lower_joint_bounds
        weights = np.concatenate((panda_movement_magnitude, [SLIDE_WEIGHT, SLIDE_WEIGHT]))
        W = np.diag(weights)

        if chain is self.front_chain:
            chain = self.front_contact_chain
        else:
            chain = self.back_contact_chain

        best_error = np.inf
        best_pose = None

        for i in range(IK_MAX_ITERS):
            p, R, Jv, Jw = chain.fkin(q_h)

            pos_err = ep(p_paddle, p)

            # NOTE: we propagate error/jac paddle frame so rotation about paddle normal is free
            n = R[:, 2] # current paddle orientation in world frame
            normal_cross = np.cross(n, n_d)
            rot_err = (R.T @ normal_cross)[:2] # error propagated to paddle frame
            
            #### 
            # primary task
            error = np.concatenate([pos_err, rot_err])
            J_p = np.vstack([Jv, (R.T @ Jw)[:2]]) # propagate to paddle frame too
            J_p_weighted = J_p @ W
            J_p_inv = W @ np.linalg.pinv(J_p_weighted)

            ####
            # secondary task
            N = np.eye(q_h.size) - J_p_inv @ J_p # weighted null projector
            
            # the gradient for cost function C(q) = 1/2 ||q - q_mid||^2
            cost_grad = np.concatenate((q_h[:7] - self.q_mid, [0.0, 0.0]))
            
            ####
            # newton raphson update
            position_error = np.linalg.norm(pos_err)

            # ||n_1 x n_2|| = sin(theta), n_1^T n_2 = cos(theta)
            angle_error = np.arctan2(np.linalg.norm(normal_cross), n @ n_d)
            converged = position_error <= IK_POSITION_TOLERANCE and angle_error <= IK_ANGLE_TOLERANCE
            residual = position_error + angle_error
            if converged or residual < best_error:
                best_error = residual
                best_pose = q_h[:7], J_p[:, :7]
            if converged:
                break

            # linear schedule from LAMBDA_SECONDARY to 0 over SECONDARY_FADE_ITERS
            # for large secondary task errors, higher order terms can change the primary contact pose
            # this also helps near the endpoints where secondary error can be > primary error causing
            # it to fail to converge.
            secondary_gain = LAMBDA_SECONDARY * max(0.0, 1.0 - i / (SECONDARY_FADE_ITERS - 1))
            q_h = q_h + IK_STEP * (J_p_inv @ error - secondary_gain * N @ (weights**2 * cost_grad))
        
            # require virtual joints to be on the paddle
            paddle_offset = q_h[7:]
            radius = np.linalg.norm(paddle_offset)
            if radius > MAX_CONTACT_OFFSET:
                # clamp to MAX_CONTACT_OFFSET
                paddle_offset *= MAX_CONTACT_OFFSET / radius

            # require joints to be within URDF limits
            q_h[:7] = np.clip(q_h[:7], self.lower_joint_bounds, self.upper_joint_bounds)

        arm_angles, arm_J = best_pose
        q_hdot = np.linalg.pinv(arm_J[:3]) @ v_paddle

        return arm_angles, q_hdot, best_error, converged

    def _select_shot_candidate(self, candidates: list[_ShotCandidate]) -> _ShotCandidate:
        """
        Of the positions that the robot arm can reach, select the most optimal shot.
        """

        def score(t_h, q_h, q_hdot):
            swing_angles, swing_rates = _sample_joint_spline(t_h, self.q_0, q_h, 0, q_hdot)
            recovery_angles, recovery_rates = _sample_joint_spline(RECOVERY_TIME, q_h, self.q_0, q_hdot, 0)
            
            stroke_angles = np.vstack((swing_angles, recovery_angles))
            stroke_rates = np.vstack((swing_rates, recovery_rates))

            max_angle_overshoot = max(
                0.0,
                np.max(self.lower_joint_bounds - stroke_angles),
                np.max(stroke_angles - self.upper_joint_bounds),
            )
            peak_speed_ratio = np.max(np.abs(stroke_rates) / self.front_chain.speed_limits)

            cost = peak_speed_ratio + ANGLE_OVERSHOOT_WEIGHT * max_angle_overshoot

            return cost, -t_h

        return min(candidates, key=lambda shot: score(*shot))

    def update(self, t: float) -> tuple[Paddle, Paddle]:
        """Publish the robot pose and return both paddle faces at t seconds since release."""
        rest = np.zeros_like(self.q_0)
        
        if self.t_h is None or t < 0 or t >= self.t_h + RECOVERY_TIME:
            # stay in the home position while no shot is requested or after a shot has
            # completed
            qc, qcdot = self.q_0, rest
        elif t <= self.t_h:
            # swing from the home position to planned impact configuration
            qc, qcdot = spline5(
                t, self.t_h, self.q_0, self.q_h, rest, self.q_hdot, rest, rest)
        else:
            # return from hitting position to home position
            qc, qcdot = spline5(
                t - self.t_h, RECOVERY_TIME, self.q_h, self.q_0,
                self.q_hdot, rest, rest, rest)

        # Compute the position and velocity of each paddle face for the sim.
        pd_front, Rd_front, Jv_front, Jw_front = self.front_chain.fkin(qc)
        vd_front = Jv_front @ qcdot
        wd_front = Jw_front @ qcdot

        p_back, R_back, Jv_back, Jw_back = self.back_chain.fkin(qc)
        vd_back = Jv_back @ qcdot
        wd_back = Jw_back @ qcdot

        ##############################################################
        # Publish the joint commands for robot_state_publisher.
        header = Header(stamp=self.clock.now().to_msg(), frame_id='panda_link0')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.joint_names,
            position=qc,
            velocity=qcdot,
        ))
        front = Paddle(pd_front, Rd_front[:, 2], vd_front, wd_front)
        back = Paddle(p_back, R_back[:, 2], vd_back, wd_back)
        
        # this will show a specified "target" orientation in RViz and is illustrated by 
        # adding a small delta to the supplied position / rotation
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rd_front, pd_front + pxyz(0.05, 0.0, 0.0))
        ))
        return front, back







