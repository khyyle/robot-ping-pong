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
from .simulation.environment import BALL_RADIUS, FLOOR_Z, NET_HEIGHT, SIM_DT, TABLE

from .KinematicChain import KinematicChain

from utils.TrajectoryUtils import spline5
from utils.TransformHelpers import Rotn, eR, ep, pxyz, Transform_from_Rp

RECOVERY_TIME = 0.55  # impact to rest at home (s)

PREFERRED_HIT_X = 0.55  # prefer impact ticks near the original hitting plane (m)
HIT_TIME_SAMPLES = 8
FLIGHT_TIMES = (0.70, 0.50, 0.90, 0.30, 1.10)  # impact to landing (s), preferred first

IK_TOLERANCE = 1e-6   # stacked position (m) / orientation (rad) error norm
IK_MAX_ITERS = 200
IK_STEP = 1.0         # Newton-Raphson step scale c, 0 < c <= 1

SLIDE_WEIGHT = 0.03        # below 1, IK prefers moving the arm over the contact point
MAX_CONTACT_OFFSET = 0.08  # keep contact 1 cm inside the paddle's edge (m)


def _candidate_hit_times(ball: Ball) -> list[float]:
    """Sample the airborne interval, preferring impacts near the original plane."""
    # The time to the floor bounds the search. A table or net contact can end it earlier.
    height = max(0.0, ball.p[2] - BALL_RADIUS - FLOOR_Z)
    g = -GRAVITY[2]
    vz = ball.v[2]
    floor_time = (vz + np.sqrt(vz**2 + 2 * g * height)) / g
    deadline = step_ball(ball, floor_time).elapsed

    last_tick = int(np.ceil(deadline / SIM_DT)) - 1
    if last_tick < 1:
        return []
    ticks = {round(tick) for tick in np.linspace(1, last_tick, min(last_tick, HIT_TIME_SAMPLES))}
    if ball.v[0] != 0:
        crossing = (PREFERRED_HIT_X - ball.p[0]) / ball.v[0]
        if 0 < crossing < deadline:
            # The simulator samples the spline on ticks and interpolates between them.
            ticks.add(min(last_tick, max(1, round(crossing / SIM_DT))))

    # If x stays constant, later times give the arm longer to reach the ball.
    times = [tick * SIM_DT for tick in ticks]
    return sorted(times, key=lambda t: (abs(ball.p[0] + ball.v[0] * t - PREFERRED_HIT_X), -t))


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

        This method makes some simplifying choices:
        - impact time is sampled before the first table, net, or floor contact
        - return durations are sampled until a clear arc and an impact pose are found
        - the paddle's tilt rate at impact is zero
        - the ball is hit with the center of the paddle unless no center hit is possible
        
        See robot_control.md.

        Parameters
        ----------
        ball: Ball
            Position and velocity at release in panda_link0.
        target_pos: np.ndarray
            Target center on the tabletop

        Raises
        ------
        ValueError
            If no feasible shot exists (ex: ball out of robot workspace)
        """
        for off_center in (False, True):
            for t_h in _candidate_hit_times(ball):
                for flight_time in FLIGHT_TIMES:
                    try:
                        q_h, q_hdot = self._plan_stroke_at_time(
                            ball, target_pos, t_h, flight_time, off_center)
                    except ValueError:
                        continue
                    self.t_h, self.q_h, self.q_hdot = t_h, q_h, q_hdot
                    return
        raise ValueError("No sampled impact and flight times give a clear, reachable return.")

    def _plan_stroke_at_time(
        self, ball: Ball, target_pos: np.ndarray, t_h: float, flight_time: float, off_center: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return impact joint angles and velocities for this pair of times."""
        approach = step_ball(ball, t_h)
        if approach.contact_surface is not None:
            raise ValueError(f"Ball hits the {approach.contact_surface} before the planned stroke.")
        p_h = approach.ball.p
        v_in = approach.ball.v

        # 2. outgoing velocity that lands the ball center one radius above the target
        p_land = np.asarray(target_pos, dtype=float) + np.array([0.0, 0.0, BALL_RADIUS])
        v_out = (p_land - p_h) / flight_time - 0.5 * GRAVITY * flight_time

        # Check the bottom of the ball as it crosses the net.
        if not p_h[0] < TABLE.center_x < p_land[0]:
            raise ValueError("The return must cross the net toward the target.")
        t_net = (TABLE.center_x - p_h[0]) / v_out[0]
        z_net = p_h[2] + v_out[2] * t_net + 0.5 * GRAVITY[2] * t_net**2
        if z_net - BALL_RADIUS <= TABLE.top_z + NET_HEIGHT:
            raise ValueError("The return would hit the net.")

        landing = step_ball(Ball(p_h, v_out), flight_time)
        if (landing.contact_surface != "table" or landing.ball.v[2] >= 0
                or abs(landing.elapsed - flight_time) > 1e-8):
            raise ValueError("The return must land on the target while descending.")

        # 3. paddle normal, face-center position and velocity at impact
        dv = v_out - v_in
        dv_norm = np.linalg.norm(dv)
        if dv_norm < 1e-9:
            raise ValueError("This arc would reach the target without a paddle strike.")
        n_d = dv / dv_norm
        p_paddle = p_h - BALL_RADIUS * n_d
        v_paddle = (v_in @ n_d + dv_norm / (1 + PADDLE_RESTITUTION)) * n_d

        # 4. strike with whichever face already points closest to n_d at home
        chain = max((self.front_chain, self.back_chain), key=lambda c: c.fkin(self.q_0)[1][:, 2] @ n_d)

        # 5. Newton-Raphson for the impact configuration
        q_h = np.array(self.q_0, dtype=float)

        weights = np.ones(7)
        if off_center:
            if chain is self.front_chain:
                chain = self.front_contact_chain
            else:
                chain = self.back_contact_chain

            q_h = np.append(q_h, [0.0, 0.0])  # start at the paddle center
            weights = np.append(weights, [SLIDE_WEIGHT, SLIDE_WEIGHT])

        for _ in range(IK_MAX_ITERS):
            p, R, Jv, Jw = chain.fkin(q_h)

            pos_err = ep(p_paddle, p)

            # NOTE: we propagate error/jac paddle frame so rotation about paddle normal is free
            n = R[:, 2] # current paddle orientation in world frame
            rot_err = (R.T @ np.cross(n, n_d))[:2] # error propagated to paddle frame
            
            error = np.concatenate([pos_err, rot_err])
            J = np.vstack([Jv, (R.T @ Jw)[:2]]) # propagate to paddle frame too

            if np.linalg.norm(error) < IK_TOLERANCE:
                break
            q_h = q_h + IK_STEP * weights * (np.linalg.pinv(J * weights) @ error)
        else:
            raise ValueError(
                f"No arm configuration reaches the paddle pose at {np.round(p_paddle, 3)} "
                f"(residual {np.linalg.norm(error):.2e})."
            )

        lower, upper = chain.position_bounds.T
        if not np.all((lower <= q_h) & (q_h <= upper)):
            raise ValueError("Impact configuration exceeds the model's joint position limits.")

        if off_center and np.linalg.norm(q_h[7:]) > MAX_CONTACT_OFFSET:
            raise ValueError("Contact point is off the paddle.")

        # 6. joint velocities: contact point moves at v_paddle, no tilting of the normal
        xdot_d = np.concatenate([v_paddle, [0.0, 0.0]])
        q_hdot = np.linalg.pinv(J[:, :7]) @ xdot_d  # sliders stay fixed

        return q_h[:7], q_hdot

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







