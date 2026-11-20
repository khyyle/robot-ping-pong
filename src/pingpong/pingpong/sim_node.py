"""sim_node.py

    This node publishes the table, net, target and ball positions in RVIZ, orchestrating
    the overall simulation.
"""

from enum import Enum
from asyncio import Future

import rclpy
from geometry_msgs.msg import Point, PointStamped, Vector3
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from .sim_environment import (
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
        self.target_xy = (table.center_x + table.length / 4, table.center_y)
        self.ball_position = (table.near_x + 0.55, table.center_y, table.top_z + 0.35)

        # create the table marker
        thickness = 0.025
        tabletop = _marker(
            "table", Marker.CUBE,
            (table.center_x, table.center_y, table.top_z - thickness / 2),
            (table.length, table.width, thickness), (0.10, 0.32, 0.45, 1.0),
        )
        # create a net marker
        net = _marker(
            "net", Marker.CUBE,
            (table.center_x, table.center_y, table.top_z + NET_HEIGHT / 2),
            (0.006, table.width + 2 * NET_OVERHANG, NET_HEIGHT),
            (0.85, 0.85, 0.85, 0.65),
        )
        
        # draw a fixed target on top of the table (TODO: make this variable?)
        target_diameter = 2 * TARGET_RADIUS
        self.target_marker = _marker(
            "target", Marker.CYLINDER, (*self.target_xy, table.top_z + 0.001),
            (target_diameter, target_diameter, 0.002), (1.0, 0.65, 0.10, 1.0),
        )

        # draw the ball marker (TODO: make this variable?)
        self.ball_marker = _marker(
            "ball", Marker.SPHERE, self.ball_position,
            (2*BALL_RADIUS, 2*BALL_RADIUS, 2*BALL_RADIUS), (1.0, 1.0, 1.0, 1.0),
        )
        
        # put everything toegther in one scene
        self.scene = MarkerArray(markers=[tabletop, net, self.target_marker, self.ball_marker])

        #####################################################
        # setup node logistics
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.scene_pub = self.create_publisher(MarkerArray, "/pingpong/scene", qos)
        self.create_subscription(PointStamped, "/clicked_point", self.select_target, 10)

        
        self.dt = 0.01  # 100Hz
        self.t = -self.dt #seconds since start
        self.now = self.get_clock().now() # ROS time
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running simulation dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    def select_target(self, msg: PointStamped) -> None:
        """Accept the XY coordinates of an RViz Publish Point click between shots."""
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

    def update(self) -> None:
        """Publish the current shot state once per simulation tick."""
        # TODO: ball physics and collision handling + target checking
        # the following code currently publishes the same position over and over
        ball = self.ball_marker.pose.position
        ball.x, ball.y, ball.z = self.ball_position
        target = self.target_marker.pose.position
        target.x, target.y = self.target_xy

        stamp = self.get_clock().now().to_msg()
        for marker in self.scene.markers:
            marker.header.stamp = stamp
        self.scene_pub.publish(self.scene)

    def shutdown(self):
        self.timer.destroy()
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
