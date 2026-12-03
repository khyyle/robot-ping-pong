"""sim_node.py

    This node simulates one ping-pong shot at a time. Every dt seconds, the sim updates
    the robot (robot.py), steps ball physics, and updates the scene (shot_scene) RViz.
    
    Node:           /sim
    
    Service server: /pingpong/run           std_srvs/srv/Trigger
                    Start a shot with the current feed and target
                    
    Publish:        /pingpong/shot_result   std_msgs/msg/String
                        Shot outcome.
"""

from enum import Enum
from asyncio import Future

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from ..robot import Robot
from .physics import Ball, Paddle, step_ball
from .environment import SIM_DT, TARGET_RADIUS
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
        
        self.robot = Robot(self)
        self.scene = ShotScene(self)
        
        self.ball: Ball  # Set at release and advanced during flight.

        # so we can detect collisions over an update interval
        self.previous_paddle: tuple[Paddle, Paddle]
        self.stroke_time = 0.0  # seconds since release

        self.shot_result_pub = self.create_publisher(String, "/pingpong/shot_result", 1)
        self.create_service(Trigger, "/pingpong/run", self.start_shot)
        self.dt = SIM_DT
        self.timer = self.create_timer(self.dt, self.update)

    def start_shot(self, _request: Trigger.Request,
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

        release = self.scene.release
        shot = Ball(release.p.copy(), release.v.copy())
        try:
            self.robot.plan_stroke(shot, self.scene.target)
        except ValueError as exc:
            self.get_logger().warning(f"Stroke planning failed: {exc}")
            response.success = False
            response.message = str(exc)
            return response

        # The first tick needs the paddle at both ends of the interval [0, dt].
        self.stroke_time = 0.0
        self.previous_paddle = self.robot.update(self.stroke_time)
        self.ball = shot
        self.scene.start_flight(shot.p)
        self.stage = SimStage.INCOMING

        # let the caller know the shot started
        response.success = True
        response.message = "Shot started."
        return response

    def update(self) -> None:
        # Keep sampling the robot through its recovery even if the ball has landed.
        dt = self.dt
        self.stroke_time += dt
        front_face, back_face = self.robot.update(self.stroke_time)

        if self.stage != SimStage.CHOOSING:
            if self.stage == SimStage.INCOMING:
                previous_front, previous_back = self.previous_paddle
                # intervals we'll look over for a collision
                face_intervals = (
                    (previous_front, front_face),
                    (previous_back, back_face)
                )
                step = step_ball(self.ball, dt, face_intervals)
                self.previous_paddle = (front_face, back_face)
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

    def finish_shot(self, result: str) -> None:
        """Report the final contact and reset the ball for the next run."""
        self.get_logger().info(result)
        self.shot_result_pub.publish(String(data=result))
        self.stage = SimStage.CHOOSING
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
