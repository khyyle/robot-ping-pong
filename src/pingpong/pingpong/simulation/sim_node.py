"""sim_node.py

    This node simulates one ping-pong shot at a time. Every dt seconds, the sim updates
    the robot (robot.py), steps ball physics, and updates the scene (shot_scene) RViz.
    
    Node:           /sim
    
    Service server: /pingpong/run           std_srvs/srv/SetBool
                    False runs the current feed, True runs the demo. Replies after the run.
                    
    Publish:        /pingpong/shot_result   std_msgs/msg/String
                        Planning progress and shot outcomes.
"""

from enum import Enum

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.task import Future
from std_msgs.msg import String
from std_srvs.srv import SetBool

from ..robot import RECOVERY_TIME, Robot
from .physics import Ball, Paddle, step_ball
from .environment import SIM_DT, TARGET_RADIUS
from .shot_scene import ShotScene
from .shot_library import DEMO_SHOTS, Shot


class SimStage(Enum):
    CHOOSING = 0  # The shot can be edited in RViz.
    
    # the simulation has started and the ball is enroute to the paddle
    # event: ball hits the paddle. result: apply impact, set RETURNING
    # event: ball hits table, net, or floor. result: set RECOVERING
    INCOMING = 1 

    # the ball has been hit by the paddle
    # event: ball lands on the table. result: determine if hit target, set RECOVERING
    # event: ball hits the net or floor. result: missed, set RECOVERING
    RETURNING = 2
    RECOVERING = 3  # The ball has landed and the arm is finishing its stroke.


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

        self.landed: Future
        self.recovered: Future | None = None
        self.shot_result_pub = self.create_publisher(String, "/pingpong/shot_result", 10)
        self.create_service(SetBool, "/pingpong/run", self.run_shots, callback_group=ReentrantCallbackGroup())
        self.dt = SIM_DT
        self.timer = self.create_timer(self.dt, self.update)

    async def run_shots(self, request: SetBool.Request, response: SetBool.Response) -> SetBool.Response:
        # an active run owns the arm until its last shot has finished
        if self.recovered is not None:
            response.message = "A shot is already running."
            return response

        
        # gui_node sends True for demo, False for interactive shots
        shots: tuple[Shot, ...]
        if request.data == True:
            shots = DEMO_SHOTS
        else:
            shots = (Shot("Interactive shot", tuple(self.scene.release.p),
                          tuple(self.scene.release.v), tuple(self.scene.target)),)

        def report(shot: Shot, completed: int, message: str) -> str:
            if request.data:
                message = f"{completed}/{len(shots)} completed | {shot.name}: {message}"
            self.shot_result_pub.publish(String(data=message))
            return message

        # save values so we can reset to old interactive state when the shot finishes
        interactive_release, interactive_target = self.scene.release, self.scene.target
        
        # initialize success: we'll flip this to false should the shot fail at any point
        response.success = True
        try:
            for completed, shot in enumerate(shots):
                self.recovered = Future()
                self.planning_error = ""
                report(shot, completed, "Planning...")

                try:
                    self._plan_shot(shot)
                except ValueError as exc:
                    response.success = False
                    self.planning_error = f"Stroke planning failed: {exc}"
                    if self.robot.t_h is None:
                        response.message = report(shot, completed + 1, self.planning_error)
                        self.get_logger().info(response.message)
                        continue

                self._start_flight(self.scene.release, self.scene.target)
                report(shot, completed, "Shot running...")
                result = await self.landed

                # show the result as soon as it's known, then wait for the arm to return home
                response.message = report(shot, completed + 1, result)
                self.get_logger().info(response.message)
                await self.recovered

        finally:
            # allow new requests and restore the RViz controls when the run ends
            self.recovered = None
            self.scene.release, self.scene.target = interactive_release, interactive_target
            self.scene.enable_shot_editing()
        return response

    def _plan_shot(self, shot: Shot) -> None:
        # show the selected release and target while the robot plans its stroke
        ball = Ball(np.array(shot.position), np.array(shot.velocity))
        target = np.array(shot.target)
        self.scene.release, self.scene.target = ball, target
        self.scene.enable_shot_editing() # so demo shots show ball velocity arrow during planning
        self.robot.plan_stroke(ball, target)

    def _start_flight(self, ball: Ball, target: np.ndarray) -> None:
        # run_shots waits on this future for the landing result from update()
        self.landed = Future()
        self.target = target

        # sample both paddle faces at release so the first tick can check for contact
        self.stroke_time = 0.0
        self.previous_paddle = self.robot.update(self.stroke_time)

        # the sim will update the 'self' parameters
        self.ball = ball
        self.scene.show_release(ball, target)
        self.stage = SimStage.INCOMING

    def update(self) -> None:
        # Keep sampling the robot through its recovery even if the ball has landed.
        dt = self.dt
        self.stroke_time += dt
        front_face, back_face = self.robot.update(self.stroke_time)

        if self.stage == SimStage.RECOVERING:
            if self.robot.t_h is None or self.stroke_time >= self.robot.t_h + RECOVERY_TIME:
                self.stage = SimStage.CHOOSING
                self.recovered.set_result(None)
            return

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
            self.scene.show_ball(self.ball.p)

            # collision other than paddle was detected, with the table or ground
            if step.contact_surface is not None:
                if self.stage == SimStage.RETURNING and step.contact_surface == "table":
                    target_error = np.linalg.norm(self.ball.p[:2] - self.target[:2])
                    outcome = "Target hit" if target_error <= TARGET_RADIUS else "Target missed"
                    result = f"{outcome}. Landing was {target_error:.3f} m from target center."
                else:
                    result = f"Shot missed. Ball hit the {step.contact_surface}."

                if self.planning_error:
                    result += f"\n{self.planning_error}"
                self.stage = SimStage.RECOVERING
                self.landed.set_result(result)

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
