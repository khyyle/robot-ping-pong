"""sim_node.py

    This node simulates one ping-pong shot at a time, managing the physics and scene.

    Node:           /sim
    
    Service server: /pingpong/run           std_srvs/srv/Trigger
                    Start a shot with the current feed and target

    Shot setup:     /pingpong/scene         RViz interactive marker server
                        Drag the release position, velocity tip, and landing target.

    Subscribe:      /pingpong/paddle/front  pingpong_interfaces/msg/PaddleFaceState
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
from message_filters import Subscriber, TimeSynchronizer
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from utils.TransformHelpers import (
    p_from_Point, p_from_Vector3, Point_from_p, R_from_Quaternion, Vector3_from_v,
)

from pingpong_interfaces.msg import PaddleFaceState
from pingpong_interfaces.srv import StartStroke
from .physics import Ball, Paddle, step_ball
from .environment import TARGET_RADIUS
from .shot_scene import ShotScene


class SimStage(Enum):
    CHOOSING = 0  # The shot can be edited in RViz.
    
    # the simulation has started and the ball is enroute to the paddle
    # event: ball hits the paddle. result: apply impact, set RETURNING
    # event: ball hits table, net, or floor. result: set CHOOSING
    INCOMING = 1 

    # the ball has been hit by the paddle
    # event: ball lands on the table. result: determine if hit target, set CHOOSING
    # event: ball hits the net or floor. result: missed, set CHOOSING
    RETURNING = 2


class SimNode(Node):
    def __init__(self, name: str, future: Future) -> None:
        super().__init__(name)
        self.future = future

        #####################################################
        # Initialize simulation environment
        
        self.stage = SimStage.CHOOSING
        
        self.scene = ShotScene(self)
        
        self.ball: Ball  # Set at release and advanced during flight.

        # so we can detect collisions over an update interval
        self.previous_paddle: tuple[Paddle, Paddle] | None = None
        self.previous_stamp: Time | None = None
        self.release_stamp: Time | None = None

        self.shot_result_pub = self.create_publisher(String, "/pingpong/shot_result", 1)
        self.create_service(Trigger, "/pingpong/run", self.start_shot)
        self.stroke_client = self.create_client(StartStroke, '/pingpong/start_stroke',
                                                callback_group=MutuallyExclusiveCallbackGroup())

        paddle_front = Subscriber(self, PaddleFaceState, "/pingpong/paddle/front")
        paddle_back = Subscriber(self, PaddleFaceState, "/pingpong/paddle/back")
        self.paddle_sync = TimeSynchronizer([paddle_front, paddle_back], queue_size=10)
        self.paddle_sync.registerCallback(self.update)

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

        release = self.scene.release
        shot = Ball(release.p.copy(), release.v.copy())
        request = StartStroke.Request(
            ball_position=Point_from_p(shot.p),
            ball_velocity=Vector3_from_v(shot.v),
            target=Point_from_p(self.scene.target),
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

        self.ball = shot
        self.scene.start_flight(shot.p)
        self.release_stamp = Time.from_msg(stroke.release_stamp)
        self.previous_paddle = None
        self.previous_stamp = None
        self.stage = SimStage.INCOMING

        # let the caller know the shot started
        response.success = True
        response.message = "Shot started."
        return response

    def update(self, paddle_front_msg: PaddleFaceState, paddle_back_msg: PaddleFaceState) -> None:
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

            # collision other than paddle was detected, with the table or ground
            if step.contact_surface is not None:
                if self.stage == SimStage.RETURNING and step.contact_surface == "table":
                    target_error = np.linalg.norm(self.ball.p[:2] - self.scene.target[:2])
                    outcome = "Target hit" if target_error <= TARGET_RADIUS else "Target missed"
                    result = f"{outcome}. Landing was {target_error:.3f} m from target center."
                else:
                    result = f"Shot missed. Ball hit the {step.contact_surface}."

                self.finish_shot(result)
            else:
                self.scene.show_ball(self.ball.p)

        self.previous_paddle = (front_face, back_face)
        self.previous_stamp = stamp

    def finish_shot(self, result: str) -> None:
        """Report the final contact and reset the ball for the next run."""
        self.get_logger().info(result)
        self.shot_result_pub.publish(String(data=result))
        self.stage = SimStage.CHOOSING
        self.release_stamp = None
        self.scene.enable_shot_editing()

    def shutdown(self) -> None:
        self.scene.shutdown()
        self.destroy_node()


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
