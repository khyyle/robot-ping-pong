"""sim_node.py

    This node simulates one ping-pong shot at a time, managing the physics and scene.

    Node:           /sim
    
    Service server: /pingpong/run           std_srvs/srv/Trigger
                    Start a shot with the current feed and target

    Subscribe:      /clicked_point          geometry_msgs/msg/PointStamped
                        select target position
                    /pingpong/paddle/front  pingpong_interfaces/msg/PaddleFaceState
                    /pingpong/paddle/back   pingpong_interfaces/msg/PaddleFaceState
                        paddle faces used to detect and resolve ball contact
                    
    Publish         /pingpong/scene         visualization_msgs/msg/MarkerArray
                        Table, net, target, and ball markers for RViz
                    /pingpong/shot_result   std_msgs/msg/String
                        Shot outcome.
"""

from enum import Enum
from asyncio import Future

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped, Vector3
from message_filters import Subscriber, TimeSynchronizer
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from utils.TransformHelpers import (
    p_from_Point, p_from_Vector3, Point_from_p, R_from_Quaternion, Vector3_from_v,
)

from pingpong_interfaces.msg import PaddleFaceState
from pingpong_interfaces.srv import StartStroke
from .physics import Ball, Paddle, step_ball
from .environment import (
    TABLE, NET_HEIGHT, NET_OVERHANG, TARGET_RADIUS,
    BALL_RADIUS, FRAME_ID, can_place_target
)


class SimStage(Enum):
    CHOOSING = 0 # the user is configuring the simulation (TODO)
    
    # the simulation has started and the ball is enroute to the paddle
    # event: ball hits the paddle. result: apply impact, set RETURNING
    # event: ball hits table, net, or floor. result: set CHOOSING
    INCOMING = 1 

    # the ball has been hit by the paddle
    # event: ball lands on the table. result: determine if hit target, set CHOOSING
    # event: ball hits the net or floor. result: missed, set CHOOSING
    RETURNING = 2


class SimNode(Node):
    def __init__(self, name, future) -> None:
        super().__init__(name)
        self.future = future

        #####################################################
        # Initialize simulation environment
        
        self.stage = SimStage.CHOOSING
        
        table = TABLE
        
        # default target position
        self.default_target_xy = np.array([table.center_x + table.length / 4, table.center_y])
        
        # tracked target position
        self.target_xy = self.default_target_xy 

        # default ball position and velocity parameters (TODO: make variable?)
        self.default_ball_position = np.array([table.near_x + 0.55, table.center_y, table.top_z + 0.35])
        self.default_ball_velocity = np.array([-2.0, 0.0, 1.3])  # toward the robot, slightly upward.

        # tracked ball position and velocity
        self.ball = Ball(np.array(self.default_ball_position), np.zeros(3))

        # so we can detect collisions over an update interval
        self.previous_paddle: tuple[Paddle, Paddle] | None = None
        self.previous_stamp: Time | None = None
        self.release_stamp: Time | None = None

        ################
        # visual assets
        thickness = 0.025
        tabletop = _marker(
            "table", Marker.CUBE,
            (table.center_x, table.center_y, table.top_z - thickness / 2),
            (table.length, table.width, thickness), (0.10, 0.32, 0.45, 1.0),
        )
        net = _marker(
            "net", Marker.CUBE,
            (table.center_x, table.center_y, table.top_z + NET_HEIGHT / 2),
            (0.006, table.width + 2 * NET_OVERHANG, NET_HEIGHT),
            (0.85, 0.85, 0.85, 0.65),
        )
        # TODO: make this variable?
        target_diameter = 2 * TARGET_RADIUS
        self.target_marker = _marker(
            "target", Marker.CYLINDER, (*self.target_xy, table.top_z + 0.001),
            (target_diameter, target_diameter, 0.002), (1.0, 0.65, 0.10, 1.0),
        )
        # TODO: make this variable?
        self.ball_marker = _marker(
            "ball", Marker.SPHERE, self.default_ball_position,
            (2*BALL_RADIUS, 2*BALL_RADIUS, 2*BALL_RADIUS), (1.0, 1.0, 1.0, 1.0),
        )
        
        # put everything toegther in one scene
        self.scene = MarkerArray(markers=[tabletop, net, self.target_marker, self.ball_marker])

        #####################################################
        # setup node logistics
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.scene_pub = self.create_publisher(MarkerArray, "/pingpong/scene", qos)
        self.shot_result_pub = self.create_publisher(String, "/pingpong/shot_result", 1)
        self.create_subscription(PointStamped, "/clicked_point", self.select_target, 10)
        self.create_service(Trigger, "/pingpong/run", self.start_shot)
        # The robot's reply must run while the trigger callback awaits it.
        self.stroke_client = self.create_client(StartStroke, '/pingpong/start_stroke',
                                                callback_group=MutuallyExclusiveCallbackGroup())

        paddle_front = Subscriber(self, PaddleFaceState, "/pingpong/paddle/front")
        paddle_back = Subscriber(self, PaddleFaceState, "/pingpong/paddle/back")
        self.paddle_sync = TimeSynchronizer([paddle_front, paddle_back], queue_size=10)
        self.paddle_sync.registerCallback(self.update)

    def select_target(self, msg: PointStamped) -> None:
        """
        Set the XY coordinates of the target to the XY coordinates of
        a valid RViz Publish Point click.

        Parameters
        ----------
        msg: PointStamped
            The 3D point published by RViz
        """
        if self.stage != SimStage.CHOOSING:
            self.get_logger().info("Simulation not complete. Wait until the next shot to place the target")
            return
        if msg.header.frame_id != FRAME_ID:
            self.get_logger().warning(f"Select the target in the {FRAME_ID} frame.")
            return
        x, y = msg.point.x, msg.point.y
        if not can_place_target(x, y):
            self.get_logger().info("Invalid target placement. Place the target fully on the opponent's side of the table.")
            return
        self.target_xy = (x, y)

    async def start_shot(self, _request: Trigger.Request,
                         response: Trigger.Response) -> Trigger.Response:
        """
        Start a shot with the configured release position and velocity.

        Parameters
        ----------
        _request: Trigger.Request
            The message ROS delivers when /pingpong/run is called. Empty by default.
        response: Trigger.Response
            A blank reply supplied by ROS. This function populates its success flag
            and message.
        
        Returns
        -------
        Trigger.Response
            Result of the call

        """
        if self.stage != SimStage.CHOOSING:
            response.success = False
            response.message = "A shot is already running."
            return response

        if self.previous_paddle is None or not self.stroke_client.service_is_ready():
            response.message = 'Waiting for the robot to be ready.'
            return response

        target = Point(x=self.target_xy[0], y=self.target_xy[1], z=TABLE.top_z)
        request = StartStroke.Request(
            ball_position=Point_from_p(self.default_ball_position),
            ball_velocity=Vector3_from_v(self.default_ball_velocity),
            target=target,
        )
        pending = self.stroke_client.call_async(request)
        timeout = self.create_timer(2.0, pending.cancel,
                                    callback_group=self.stroke_client.callback_group)
        try:
            stroke = await pending
        finally:
            self.destroy_timer(timeout)
        if stroke is None or not stroke.success:
            response.message = stroke.message if stroke is not None else 'Robot did not reply.'
            return response

        self.ball = Ball(self.default_ball_position.copy(), self.default_ball_velocity.copy())
        self.release_stamp = Time.from_msg(stroke.release_stamp)
        self.previous_paddle = None
        self.previous_stamp = None
        self.stage = SimStage.INCOMING

        # let the caller know the shot started
        response.success = True
        response.message = "Shot started."
        return response

    def update(self, paddle_front_msg, paddle_back_msg) -> None:
        stamp = Time.from_msg(paddle_front_msg.header.stamp)

        # ignore paddle poses published before this shot's release time
        if self.release_stamp is not None and stamp < self.release_stamp:
            return  

        front_face = Paddle(
            center=p_from_Point(paddle_front_msg.pose.position),
            normal=R_from_Quaternion(paddle_front_msg.pose.orientation)[:, 2],
            velocity=p_from_Vector3(paddle_front_msg.twist.linear),
            omega=p_from_Vector3(paddle_front_msg.twist.angular),
        )
        back_face = Paddle(
            center=p_from_Point(paddle_back_msg.pose.position),
            normal=R_from_Quaternion(paddle_back_msg.pose.orientation)[:, 2],
            velocity=p_from_Vector3(paddle_back_msg.twist.linear),
            omega=p_from_Vector3(paddle_back_msg.twist.angular),
        )

        if self.stage != SimStage.CHOOSING and self.previous_paddle is not None:
            
            # compute the time advanced by looking at the robot_node's messages
            # this avoids the need to maintain duplicate a timer here
            dt = (stamp - self.previous_stamp).nanoseconds * 1e-9
            previous_front, previous_back = self.previous_paddle # grab previous face

            # intervals we'll look over for a collision
            face_intervals = (
                (previous_front, front_face),
                (previous_back, back_face)
            )

            # advance physics, checking for contact
            if self.stage == SimStage.INCOMING:
                step = step_ball(self.ball, dt, face_intervals)
            else:
                step = step_ball(self.ball, dt)  # no paddle to detect on return stroke

            if step.contact_surface == "paddle":
                self.stage = SimStage.RETURNING
                self.get_logger().info(f"Paddle contact detected")

                # advance the ball for the remainder of the interval 
                step = step_ball(step.ball, dt - step.elapsed)
            
            # update state
            self.ball = step.ball
            
            if step.contact_surface is not None:
                if self.stage == SimStage.RETURNING and step.contact_surface == "table":
                    target_error = np.linalg.norm(self.ball.p[:2] - self.target_xy)
                    outcome = "Target hit" if target_error <= TARGET_RADIUS else "Target missed"
                    result = f"{outcome}. Landing was {target_error:.3f} m from target center."
                else:
                    result = f"Shot missed. Ball hit the {step.contact_surface}."

                self.finish_shot(result)

        # update markers
        ball = self.ball_marker.pose.position
        ball.x, ball.y, ball.z = self.ball.p
        
        target = self.target_marker.pose.position
        target.x, target.y = self.target_xy

        # update state
        self.previous_paddle = (front_face, back_face)
        self.previous_stamp = stamp

        ############################################
        # publish update
        stamp = paddle_front_msg.header.stamp
        for marker in self.scene.markers:
            marker.header.stamp = stamp
        self.scene_pub.publish(self.scene)

    def finish_shot(self, result: str) -> None:
        """Report the final contact and reset the ball for the next run."""
        self.get_logger().info(result)
        self.shot_result_pub.publish(String(data=result))
        self.stage = SimStage.CHOOSING
        self.release_stamp = None
        self.ball = Ball(self.default_ball_position.copy(), np.zeros(3))
        
    def shutdown(self):
        self.destroy_node()


def _marker(
    name: str, kind: int, center: tuple[float, float, float],
    size: tuple[float, float, float], rgba: tuple[float, float, float, float],
) -> Marker:
    marker = Marker()
    marker.header.frame_id = FRAME_ID
    marker.ns = name
    marker.id = 0
    marker.type = kind
    marker.action = Marker.ADD
    marker.pose.position = Point(x=center[0], y=center[1], z=center[2])
    marker.pose.orientation.w = 1.0
    marker.scale = Vector3(x=size[0], y=size[1], z=size[2])
    marker.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
    return marker


def main(args: list[str] | None = None) -> None:
    # initialize ROS
    rclpy.init(args=args)
    
    # create a future object to signal when the node neds
    future = Future()

    node = SimNode('sim', future)

    # keep running until interrupted or node is complete
    rclpy.spin_until_future_complete(node, future)
    if future.done():
        node.get_logger().info("Stopping: " + future.result())
    else:
        node.get_logger().info("Stopping: Interrupted")

    # shutdown node and ROS
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
