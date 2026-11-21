'''robot_node.py
    This node controls the pose of the 7DOF Franka Panda with a paddle attachment
    (`urdf/panda_paddle.urdf.xacro).

    Node:       /trajectory
    Publish:    /joint_states       sensor_msgs/JointState
                    commanded positions and velocities of the arm joints
                /pose               geometry_msgs.msg/PoseStamped
                    position of the front face center and orientation of paddle_front_face
                /twist              geometry_msgs.msg/TwistStamped
                    linear velocity of the front face center and angular velocity of the paddle
                /pingpong/paddle/front, /pingpong/paddle/back
                    pingpong_interfaces/msg/PaddleFaceState for each face in panda_link0
                    both samples share a timestamp, and each face's +Z points out of the paddle
'''

import rclpy
import numpy as np
import tf2_ros

from asyncio import Future
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TwistStamped
from geometry_msgs.msg import TransformStamped
from pingpong_interfaces.msg import PaddleFaceState
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

import utils.TransformHelpers as th
import utils.TrajectoryUtils as tu

from .KinematicChain import KinematicChain

class TrajectoryNode(Node):

    def __init__(self, name, future):
        # init the node and store the future object (to end)
        super().__init__(name)
        self.future = future

        #####################################################################
        # TODO: initialize trajectory data
        
        # these match the joints declared in `franka_description/robots/panda_arm.urdf`
        self.joint_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.n_joints = len(self.joint_names)

        self.front_chain = KinematicChain(self, "panda_link0", "paddle_front_face", self.joint_names)
        self.back_chain = KinematicChain(self, "panda_link0", "paddle_back_face", self.joint_names)
        
        self.q_home = np.array([0.0, -0.65, 0.0, -2.15, 0.0, 1.5, 0.78]) # manually tested home configuration

        #####################################################################
        # Setup node logistics
        # add publishers to send joint and task commands. Also add a TF 
        # broadcaster so the desired pose appears in RVIZ
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.pub_front = self.create_publisher(PaddleFaceState, '/pingpong/paddle/front', 10)
        self.pub_back = self.create_publisher(PaddleFaceState, '/pingpong/paddle/back', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # wait for a connection to ensure we don't start until full system ready
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt = 0.01                       # 100Hz.
        self.t = -self.dt                    # Seconds since start
        self.now = self.get_clock().now()    # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))


    def shutdown(self):
        # destroy the timer, then shut down the node
        self.timer.destroy()
        self.destroy_node()

    
    def update(self):
        """
        TODO: send a new joint command every time step. for now, this function sets the 
        pose to a specified home orientation. In the future, this function will need to 
        coordinate with a simulation node and trajectory planning utilities to execute
        a proper stroke
        """

        self.t = self.t + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        

        qc = self.q_home                # constant pose (for now)
        qcdot = np.zeros(self.n_joints) # no movement (for now) 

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
        # Keep the front pose and twist available to the course plotting tools.
        self.pubpose.publish(PoseStamped(header=header, pose=front.pose))
        self.pubtwist.publish(TwistStamped(header=header, twist=front.twist))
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

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('trajectory', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
