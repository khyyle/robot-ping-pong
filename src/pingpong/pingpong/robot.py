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
MAX_HIT_TIME_SAMPLES = 15

MIN_FLIGHT_TIME = 0.30
MAX_FLIGHT_TIME = 4.00
FLIGHT_TIME_SAMPLES = 15

IK_TOLERANCE = 1e-6   # stacked position (m) / orientation (rad) error norm
IK_MAX_ITERS = 200
IK_STEP = 1.0         # Newton-Raphson step scale c, 0 < c <= 1

LAMBDA_SECONDARY = 0.05 # secondary task weighting
COST_DAMPING = 0.1      # keeps the posture cost finite at a singularity

SLIDE_WEIGHT = 0.1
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

        for t_h in _candidate_hit_times(ball):
            ball_at_hit = step_ball(ball, t_h).ball
            for flight_time in _candidate_flight_times(ball_at_hit, target_pos):
                q_h, q_hdot, error = self._solve_impact(ball_at_hit, target_pos, flight_time)
                candidate_strokes.append((error, (t_h, q_h, q_hdot)))

        if not candidate_strokes:
            # No impact/return time pair to try. Hold home while the ball plays out.
            return

        converged = [stroke for error, stroke in candidate_strokes if error < IK_TOLERANCE]
        if not converged:
            min_error, closest_stroke = min(candidate_strokes, key=lambda candidate: candidate[0])
            self.t_h, self.q_h, self.q_hdot = closest_stroke
            raise ValueError(f"Impact IK did not converge (residual {min_error:.2e}).")

        self.t_h, self.q_h, self.q_hdot = self._select_shot_candidate(converged)

    def _solve_impact(
        self, ball_at_hit: Ball, target_pos: np.ndarray, flight_time: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Solve for the arm's q_h and q_hdot.

        This method makes some simplifying choices:
        - the paddle's tilt rate at impact is zero
        - the contact point is fixed at the center unless off_center allows it to slide

        Returns
        -------
        tuple[np.ndarray, np.ndarray, float]
            Joint angles within the model's position limits and joint rates
            for the desired outgoing ball velocity, and the remaining IK error.
        """
        p_h, v_in = ball_at_hit.p, ball_at_hit.v
        v_out = _outgoing_velocity(p_h, target_pos, flight_time)

        # Paddle normal, contact position and velocity at impact.
        dv = v_out - v_in
        dv_norm = np.linalg.norm(dv)
        if dv_norm < 1e-9:
            # we dont need to move the paddle, the ball will hit the target
            return self.q_0, np.zeros_like(self.q_0), 0.0
        n_d = dv / dv_norm
        p_paddle = p_h - BALL_RADIUS * n_d
        v_paddle = (v_in @ n_d + dv_norm / (1 + PADDLE_RESTITUTION)) * n_d

        # Strike with whichever face already points closest to n_d at home.
        chain = max((self.front_chain, self.back_chain), key=lambda c: c.fkin(self.q_0)[1][:, 2] @ n_d)

        # Newton-Raphson for the impact configuration.
        q_h = np.concatenate((self.q_0, [0.0, 0.0])) # start at paddle center
        weights = np.concatenate((self.front_chain.speed_limits, [SLIDE_WEIGHT, SLIDE_WEIGHT]))
        
        if chain is self.front_chain:
            chain = self.front_contact_chain
        else:
            chain = self.back_contact_chain

        
        W = np.diag(weights)

        lower, upper = chain.position_bounds.T
        best_error = np.inf
        best_pose = None

        for _ in range(IK_MAX_ITERS):
            p, R, Jv, Jw = chain.fkin(q_h)

            pos_err = ep(p_paddle, p)

            # NOTE: we propagate error/jac paddle frame so rotation about paddle normal is free
            n = R[:, 2] # current paddle orientation in world frame
            rot_err = (R.T @ np.cross(n, n_d))[:2] # error propagated to paddle frame
            
            #### 
            # primary task
            error = np.concatenate([pos_err, rot_err])
            J_p = np.vstack([Jv, (R.T @ Jw)[:2]]) # propagate to paddle frame too
            J_p_weighted = J_p @ W

            # invert the weighted primary jacobian
            U, s, Vt = np.linalg.svd(J_p_weighted, full_matrices=False)
            
            # compute Moore-Penrose inverse
            s_inv = np.where(s > 1e-12, 1/s, 0)
            J_p_inv = W @ (Vt.T * s_inv) @ U.T

            ####
            # secondary task
            N = np.eye(q_h.size) - J_p_inv @ J_p # weighted null projector
            cost_grad = self._cost_gradient(chain, q_h, W, U, s, Vt)
            

            ####
            # newton raphson update
            residual = np.linalg.norm(error)
            if residual < best_error:
                best_error = residual
                best_pose = q_h[:7], J_p[:, :7]
            if residual < IK_TOLERANCE:
                break
            
            q_h = q_h + IK_STEP * (J_p_inv @ error - LAMBDA_SECONDARY * N @ (weights**2 * cost_grad))
        
            # require virtual joints to be on the paddle
            paddle_offset = q_h[7:]
            radius = np.linalg.norm(paddle_offset)
            if radius > MAX_CONTACT_OFFSET:
                # clamp to MAX_CONTACT_OFFSET
                paddle_offset *= MAX_CONTACT_OFFSET / radius

            # require joints to be within URDF limits
            q_h[:7] = np.clip(q_h[:7], lower[:7], upper[:7])

        arm_angles, arm_J = best_pose
        xdot_d = np.concatenate([v_paddle, [0.0, 0.0]])
        q_hdot = np.linalg.pinv(arm_J) @ xdot_d  # sliders stay fixed

        return arm_angles, q_hdot, best_error
    
    def _cost_gradient(self, chain: KinematicChain, q, W, U, s, Vt):
        """compute the gradient of C(q) = mean(1 / (s^2 + damping^2))"""
        def weighted_J_at(pose):
            _, R, Jv, Jw = chain.fkin(pose)
            return np.vstack([Jv, (R.T @ Jw)[:2]]) @ W

        # compute sigma_i' = u_i^T (dJ/dq_k) v_i using central differences
        # for the jacobian gradient.
        # recall central differences can be computed as 
        # dJ/dq ~ ( (f(x + h) - f(x - h) ) / 2h
        h = 1e-5
        sigma_grad = np.empty_like(q)
        for k in range(q.size):
            offset = np.zeros_like(q)
            offset[k] = h

            dJ_dq = (weighted_J_at(q + offset) - weighted_J_at(q - offset)) / (2*h)

            d_sigma = np.diag(U.T @ dJ_dq @ Vt.T) # pick out entries where u_i, v_i match
            sigma_grad[k] = -2 * np.mean(s * d_sigma / (s**2 + COST_DAMPING**2)**2)

        return sigma_grad

    def _select_shot_candidate(self, candidates: list[_ShotCandidate]) -> _ShotCandidate:
        """
        Of the positions that the robot arm can reach, select the most optimal shot.
        """
        lower_angle_limits, upper_angle_limits = self.front_chain.position_bounds.T

        def score(t_h, q_h, q_hdot):
            swing_angles, swing_rates = _sample_joint_spline(t_h, self.q_0, q_h, 0, q_hdot)
            recovery_angles, recovery_rates = _sample_joint_spline(RECOVERY_TIME, q_h, self.q_0, q_hdot, 0)
            
            stroke_angles = np.vstack((swing_angles, recovery_angles))
            stroke_rates = np.vstack((swing_rates, recovery_rates))

            max_angle_overshoot = max(
                0.0,
                np.max(lower_angle_limits - stroke_angles),
                np.max(stroke_angles - upper_angle_limits),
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







