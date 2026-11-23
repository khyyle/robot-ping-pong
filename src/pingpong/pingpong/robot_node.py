'''robot_node.py
    
    This node controls the pose of the 7DOF Franka Panda with a paddle attachment
    (`urdf/panda_paddle.urdf.xacro).

    Node:       /robot
    Service:    /pingpong/start_stroke  pingpong_interfaces/srv/StartStroke
                    plan a stroke and start at home on the next paddle sample

    Publish:    /joint_states           sensor_msgs/JointState
                    commanded joint positions and velocities
                /pingpong/paddle/front  pingpong_interfaces/msg/PaddleFaceState
                /pingpong/paddle/back   pingpong_interfaces/msg/PaddleFaceState
                    Header, pose and twist for each paddle face center
                /tf                     /tf2_msgs/msg/TFMessage
                    'desired' frame visualization in RViz
'''

from asyncio import Future

from geometry_msgs.msg import TransformStamped
import numpy as np
from pingpong_interfaces.msg import PaddleFaceState
from pingpong_interfaces.srv import StartStroke
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
import tf2_ros
import utils.TransformHelpers as th
from utils.TrajectoryUtils import spline5

from .KinematicChain import KinematicChain
from .simulation.physics import Ball
from .stroke import plan_stroke


RECOVERY_TIME = 0.55  # impact to rest at home (s)
RELEASE_LEAD = 0.20   # time between the stroke request and ball release (s)


class RobotNode(Node):

    def __init__(self, name, future):
        # init the node and store the future object (to end)
        super().__init__(name)
        self.future = future

        #####################################################################
        # these match the joints declared in `franka_description/robots/panda_arm.urdf`
        self.joint_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.n_joints = len(self.joint_names)

        self.front_chain = KinematicChain(self, "panda_link0", "paddle_front_face", self.joint_names)
        self.back_chain = KinematicChain(self, "panda_link0", "paddle_back_face", self.joint_names)
        
        self.q_0 = np.array([0.0, -0.65, 0.0, -2.15, 0.0, 1.5, 0.78]) # manually tested home configuration
        self.t_h: float | None = None                                 # time of contact

        #####################################################################
        # Setup node logistics
        # add publishers to send joint and task commands. Also add a TF 
        # broadcaster so the desired pose appears in RVIZ
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pub_front = self.create_publisher(PaddleFaceState, '/pingpong/paddle/front', 10)
        self.pub_back = self.create_publisher(PaddleFaceState, '/pingpong/paddle/back', 10)
        self.tfbroad = tf2_ros.TransformBroadcaster(self)

        # wait for a connection to ensure we don't start until full system ready
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while not self.count_subscribers('/joint_states'):
            pass

        # Set up the timer to update at 100Hz, with t=0 on the first update.
        self.dt = 0.01                       # 100Hz
        self.t = -self.dt                    # Seconds since start (reset for each shot)
        self.now = self.get_clock().now()    # ROS time for message headers
        self.create_service(StartStroke, '/pingpong/start_stroke', self.start_stroke)
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))


    def shutdown(self):
        # destroy the timer, then shut down the node
        self.timer.destroy()
        self.destroy_node()

    
    def start_stroke(self, request: StartStroke.Request,
                     response: StartStroke.Response) -> StartStroke.Response:
        """Start the planned stroke at rest on the next published sample."""
        ball = Ball(th.p_from_Point(request.ball_position),
                    th.p_from_Vector3(request.ball_velocity))
        
        try:
            self.t_h, self.q_h, self.q_hdot = plan_stroke(
                ball, th.p_from_Point(request.target), self.q_0,
                self.front_chain, self.back_chain)
        except ValueError as exc:
            self.t_h = None
            self.get_logger().warning(f"Stroke planning failed: {exc}")
            response.message = str(exc)
            return response

        # Schedule the release RELEASE_LEAD seconds ahead (held at home until then) so the
        # sim has received this reply before the release sample is published. Releasing
        # on the very next sample let the sim start the ball late, after the swing began.
        lead = round(RELEASE_LEAD / self.dt) * self.dt
        self.t = -lead - self.dt
        response.release_stamp = (self.now + Duration(seconds=lead + self.dt)).to_msg()
        response.success = True
        return response

    def update(self) -> None:
        self.t += self.dt
        self.now += Duration(seconds=self.dt)
        rest = np.zeros_like(self.q_0)
        
        if self.t_h is None or self.t < 0 or self.t >= self.t_h + RECOVERY_TIME:
            # stay in home position
            qc, qcdot = self.q_0, rest
        elif self.t <= self.t_h:
            # Zero acceleration at home and impact keeps the segments smooth at the joins.
            qc, qcdot = spline5(
                self.t, self.t_h, self.q_0, self.q_h, rest, self.q_hdot, rest, rest)
        else:
            # return from hitting position to home position
            qc, qcdot = spline5(
                self.t - self.t_h, RECOVERY_TIME, self.q_h, self.q_0,
                self.q_hdot, rest, rest, rest)

        # scaffold to populate pose, twist and transform nodes
        pd, Rd, Jv, Jw = self.front_chain.fkin(qc)
        vd = Jv @ qcdot
        wd = Jw @ qcdot
        p_back, R_back, Jv_back, Jw_back = self.back_chain.fkin(qc)

        ##############################################################
        # finish by publishing the data (joint and task commands)
        #   qc, qcdot = Joint Commands  as /joint_states to view/plot
        #   pd, Rd    = Task pos/orient as /pose & TF    to view/plot
        #   vd, wd    = Task velocities as /twist        to plot
        header = Header(stamp=self.now.to_msg(), frame_id='panda_link0')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.joint_names,
            position=qc,
            velocity=qcdot,
        ))
        front = PaddleFaceState(
            header=header, pose=th.Pose_from_Rp(Rd, pd), twist=th.Twist_from_vw(vd, wd),
        )
        back = PaddleFaceState(
            header=header, pose=th.Pose_from_Rp(R_back, p_back),
            twist=th.Twist_from_vw(Jv_back @ qcdot, Jw_back @ qcdot),
        )
        self.pub_front.publish(front)
        self.pub_back.publish(back)
        
        # this will show a specified "target" orientation in RViz and is illustrated by 
        # adding a small delta to the supplied position / rotation
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=th.Transform_from_Rp(Rd, pd + th.pxyz(0.05, 0.0, 0.0))
        ))



def main(args=None):
    # initialize ROS
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the node
    robot_node = RobotNode('robot', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(robot_node, future)

    # Report the reason for shutting down.
    if future.done():
        robot_node.get_logger().info("Stopping: " + future.result())
    else:
        robot_node.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    robot_node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
