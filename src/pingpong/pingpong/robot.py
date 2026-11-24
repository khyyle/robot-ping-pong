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

from .simulation.physics import Ball, Paddle, GRAVITY, PADDLE_RESTITUTION
from .simulation.environment import BALL_RADIUS

from .KinematicChain import KinematicChain

from utils.TrajectoryUtils import spline5
from utils.TransformHelpers import Rotn, eR, ep, pxyz, Transform_from_Rp

RECOVERY_TIME = 0.55  # impact to rest at home (s)

HIT_PLANE_X = 0.55  # ball-center x at impact, in panda_link0 (m)
FLIGHT_TIME = 0.70  # impact to landing (s)

IK_TOLERANCE = 1e-6   # stacked position (m) / orientation (rad) error norm
IK_MAX_ITERS = 200
IK_STEP = 1.0         # Newton-Raphson step scale c, 0 < c <= 1

def _orientation_for_normal(R: np.ndarray, n_p: np.ndarray) -> np.ndarray:
    """Tilt the current paddle frame toward the desired face normal without adding twist."""
    n = R[:, 2]
    axis = np.cross(n, n_p)
    sin_theta = np.linalg.norm(axis)
    if sin_theta < 1e-12:
        return R
    theta = np.arctan2(sin_theta, n @ n_p)
    return Rotn(axis / sin_theta, theta) @ R

class Robot:

    def __init__(self, node: Node) -> None:
        self.clock = node.get_clock()  # ROS time for RViz message headers

        #####################################################################
        # these match the joints declared in `franka_description/robots/panda_arm.urdf`
        self.joint_names = [f"panda_joint{i}" for i in range(1, 8)]

        self.front_chain = KinematicChain(node, "panda_link0", "paddle_front_face", self.joint_names)
        self.back_chain = KinematicChain(node, "panda_link0", "paddle_back_face", self.joint_names)
        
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
        - the ball is always struck on the fixed plane x = HIT_PLANE_X 
        - the ball lands on the target in FLIGHT_TIME seconds
        - the impact angular velocity is 0 
        - the ball is hit with the center of the paddle
        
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
        # 1. when and where the ball crosses the hitting plane
        dx = HIT_PLANE_X - ball.p[0]
        if dx * ball.v[0] <= 0:
            raise ValueError("The ball is not traveling towards the hitting plane.")
        t_h = dx / ball.v[0]
        p_h = ball.p + ball.v * t_h + 0.5 * GRAVITY * t_h**2
        v_in = ball.v + GRAVITY * t_h

        # 2. outgoing velocity that lands the ball center one radius above the target
        p_land = np.asarray(target_pos, dtype=float) + np.array([0.0, 0.0, BALL_RADIUS])
        v_out = (p_land - p_h) / FLIGHT_TIME - 0.5 * GRAVITY * FLIGHT_TIME

        # 3. paddle normal, face-center position and velocity at impact
        dv = v_out - v_in
        dv_norm = np.linalg.norm(dv)
        if dv_norm < 1e-9:
            # the ball is already going to hit the target with its current trajectory
            self.t_h = t_h
            self.q_h = self.q_0.copy()
            self.q_hdot = np.zeros_like(self.q_h)
            return
        n_p = dv / dv_norm
        p_paddle = p_h - BALL_RADIUS * n_p
        v_paddle = (v_in @ n_p + dv_norm / (1 + PADDLE_RESTITUTION)) * n_p

        # 4. strike with whichever face already points closest to n_p at home
        chain = max((self.front_chain, self.back_chain), key=lambda c: c.fkin(self.q_0)[1][:, 2] @ n_p)

        # 5. Newton-Raphson for the impact configuration
        q_h = np.array(self.q_0, dtype=float)
        for _ in range(IK_MAX_ITERS):
            p, R, Jv, Jw = chain.fkin(q_h)
            R_d = _orientation_for_normal(R, n_p)
            
            pos_err = ep(p_paddle, p)
            rot_err = (R.T @ eR(R_d, R))[:2] # tilt about paddle Z-axis is free
            error = np.concatenate([pos_err, rot_err])
            J = np.vstack([Jv, (R.T @ Jw)[:2]])

            if np.linalg.norm(error) < IK_TOLERANCE:
                break
            q_h = q_h + IK_STEP * np.linalg.pinv(J) @ error
        else:
            raise ValueError(
                f"No arm configuration reaches the paddle pose at {np.round(p_paddle, 3)} "
                f"(residual {np.linalg.norm(error):.2e})."
            )

        # 6. joint velocities: face center moves at v_paddle, no tilting of the normal
        xdot_d = np.concatenate([v_paddle, [0.0, 0.0]])
        q_hdot = np.linalg.pinv(J) @ xdot_d

        # update trajectory variables
        self.t_h, self.q_h, self.q_hdot = t_h, q_h, q_hdot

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







