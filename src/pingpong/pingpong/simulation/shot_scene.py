"""shot_scene.py
    
    Displays the ping-pong table, net, ball, and landing target in RViz.
    The ball and targets are InteractiveMarker that can be dragged to re-position.
    The ball additionally has an interactive arrow that can be dragged to change
    its initial velocity vector.
"""

from geometry_msgs.msg import Pose, Vector3
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
import numpy as np
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA
from utils.TransformHelpers import p_from_Point, Point_from_p, Quaternion_from_R, Roty, Vector3_from_v
from visualization_msgs.msg import (
    InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback,
    Marker, MarkerArray,
)

from .environment import (
    BALL_RADIUS, FLOOR_Z, FRAME_ID, NET_HEIGHT, NET_OVERHANG, TABLE,
    TARGET_RADIUS,
)
from .physics import Ball


RELEASE_VELOCITY_TOPIC = '/pingpong/release_velocity'
DEFAULT_RELEASE_POSITION = (TABLE.near_x + 0.55, TABLE.center_y, TABLE.top_z + 0.35)
DEFAULT_RELEASE_VELOCITY = (-2.0, 0.0, 1.3)  # m/s, toward the robot and upward
DEFAULT_TARGET = (TABLE.center_x + TABLE.length / 4, TABLE.center_y, TABLE.top_z)

VELOCITY_ARROW_SECONDS = 0.1  # 1 m/s is drawn as 0.1 m
TABLE_THICKNESS = 0.025
TARGET_THICKNESS = 0.002
TIP_DIAMETER = 0.03


def _can_place_target(x: float, y: float) -> bool:
    """Return whether the entire target disk fits on the opponent's half."""
    return x >= TABLE.center_x + TARGET_RADIUS and TABLE.contains_xy(x, y, margin=TARGET_RADIUS)


class ShotScene:
    """Own the RViz markers and the release and target selected between shots."""

    def __init__(self, node: Node) -> None:
        self.release = Ball(np.array(DEFAULT_RELEASE_POSITION), np.array(DEFAULT_RELEASE_VELOCITY))
        self.target = np.array(DEFAULT_TARGET)

        # ping pong table marker
        tabletop = Marker()
        tabletop.ns = 'table'
        tabletop.type = Marker.CUBE
        tabletop.pose.position = Point_from_p(
            (TABLE.center_x, TABLE.center_y, TABLE.top_z - TABLE_THICKNESS / 2)
        )
        tabletop.scale = Vector3(x=TABLE.length, y=TABLE.width, z=TABLE_THICKNESS)
        tabletop.color = ColorRGBA(r=0.10, g=0.32, b=0.45, a=1.0)

        # ping pong net amrker
        net = Marker()
        net.ns = 'net'
        net.type = Marker.CUBE
        net.pose.position = Point_from_p(
            (TABLE.center_x, TABLE.center_y, TABLE.top_z + NET_HEIGHT / 2)
        )
        net.scale = Vector3(x=0.006, y=TABLE.width + 2 * NET_OVERHANG, z=NET_HEIGHT)
        net.color = ColorRGBA(r=0.85, g=0.85, b=0.85, a=0.65)

        # ping pong ball
        self._ball = Marker()
        self._ball.ns = 'ball'
        self._ball.type = Marker.SPHERE
        ball_diameter = 2 * BALL_RADIUS
        self._ball.scale = Vector3(x=ball_diameter, y=ball_diameter, z=ball_diameter)
        self._ball.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)

        # target marker
        self._target = Marker()
        self._target.ns = 'target'
        self._target.type = Marker.CYLINDER
        target_diameter = 2 * TARGET_RADIUS
        self._target.scale = Vector3(x=target_diameter, y=target_diameter, z=TARGET_THICKNESS)
        self._target.color = ColorRGBA(r=1.0, g=0.65, b=0.10, a=1.0)

        # velocity arrow tip marker
        self._tip = Marker()
        self._tip.ns = 'velocity_tip'
        self._tip.type = Marker.SPHERE
        self._tip.scale = Vector3(x=TIP_DIAMETER, y=TIP_DIAMETER, z=TIP_DIAMETER)
        self._tip.color = ColorRGBA(r=0.15, g=0.9, b=1.0, a=1.0)

        self._arrow = Marker()
        self._arrow.ns = 'velocity'
        self._arrow.type = Marker.ARROW
        # (shaft diameter, head diameter, head length) (m)
        self._arrow.scale = Vector3(x=0.012, y=0.028, z=0.045)
        self._arrow.color = self._tip.color

        # compile into a scene
        self._scene = MarkerArray(markers=[tabletop, net, self._ball, self._target, self._arrow])
        for marker in self._scene.markers:
            marker.header.frame_id = FRAME_ID

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._publisher = node.create_publisher(MarkerArray, '/pingpong/scene', qos)
        self._velocity_pub = node.create_publisher(Vector3, '/pingpong/release_velocity', qos)
        self._server = InteractiveMarkerServer(node, '/pingpong/scene')
        
        # publish the initial arrow and velocity, after publishers instantiated.
        self.enable_shot_editing()

    @property
    def _velocity_tip_position(self) -> np.ndarray:
        return self.release.p + VELOCITY_ARROW_SECONDS * self.release.v

    def enable_shot_editing(self) -> None:
        """Make the ball, velocity tip, and landing target draggable between shots."""
        self._ball.action = self._target.action = Marker.DELETE
        # Point the control's local X axis upward so its drag plane is parallel to the table.
        z_axis_orientation = Quaternion_from_R(Roty(-np.pi / 2))

        for scene_marker, position in (
            (self._ball, self.release.p),
            (self._tip, self._velocity_tip_position),
            (self._target, self.target),
        ):
            interactive_marker = InteractiveMarker()
            interactive_marker.name = scene_marker.ns
            interactive_marker.header.frame_id = FRAME_ID
            interactive_marker.pose.position = Point_from_p(position)
            interactive_marker.scale = 3 * scene_marker.scale.x

            drag_surface = Marker(
                type=scene_marker.type, scale=scene_marker.scale, color=scene_marker.color,
            )
            interactive_marker.controls.append(InteractiveMarkerControl(
                name='slide_xy', orientation=z_axis_orientation,
                orientation_mode=InteractiveMarkerControl.FIXED,
                interaction_mode=InteractiveMarkerControl.MOVE_PLANE,
                always_visible=True, markers=[drag_surface],
            ))

            if scene_marker is not self._target:
                interactive_marker.controls.append(InteractiveMarkerControl(
                    name='lift_z', orientation=z_axis_orientation,
                    orientation_mode=InteractiveMarkerControl.FIXED,
                    interaction_mode=InteractiveMarkerControl.MOVE_AXIS,
                ))
            self._server.insert(
                interactive_marker, feedback_callback=self._move_handle,
                feedback_type=InteractiveMarkerFeedback.POSE_UPDATE,
            )
        self._server.applyChanges()
        self._publish_arrow()

    def _publish_arrow(self) -> None:
        self._arrow.action = Marker.ADD if np.any(self.release.v) else Marker.DELETE
        self._arrow.points = [Point_from_p(self.release.p), Point_from_p(self._velocity_tip_position)]
        self._publisher.publish(self._scene)
        self._velocity_pub.publish(Vector3_from_v(self.release.v))

    def _move_handle(self, feedback: InteractiveMarkerFeedback) -> None:
        position = p_from_Point(feedback.pose.position)

        if feedback.marker_name == self._target.ns:
            if _can_place_target(*position[:2]):
                self.target[:2] = position[:2]
            position = self.target
        elif feedback.marker_name == self._ball.ns:
            surface_z = TABLE.top_z if TABLE.contains_xy(*position[:2]) else FLOOR_Z
            position[2] = max(position[2], surface_z + BALL_RADIUS)
            self.release.p = position
            self._server.setPose(self._tip.ns, Pose(position=Point_from_p(self._velocity_tip_position)))
            self._publish_arrow()
        else:  # velocity tip
            self.release.v = (position - self.release.p) / VELOCITY_ARROW_SECONDS
            self._publish_arrow()

        # RViz also sends unconstrained poses. Acknowledge the position the sim accepted.
        self._server.setPose(feedback.marker_name, Pose(position=Point_from_p(position)))
        self._server.applyChanges()

    def start_flight(self, position: np.ndarray) -> None:
        # ensure dragging cannot change a shot in progress.
        self._server.clear()
        self._server.applyChanges()

        # Show the ball at release and the chosen target, with the aiming arrow hidden.
        self._arrow.action = Marker.DELETE
        self._ball.action = self._target.action = Marker.ADD
        self._target.pose.position = Point_from_p(self.target)
        self.show_ball(position)

    def show_ball(self, position: np.ndarray) -> None:
        """Display the current ball center during flight."""
        self._ball.pose.position = Point_from_p(position)
        self._publisher.publish(self._scene)

    def shutdown(self) -> None:
        self._server.shutdown()
