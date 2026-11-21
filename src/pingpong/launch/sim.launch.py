'''sim.launch.py

    ros2 launch pingpong sim.launch.py

This file starts:
    1) RVIZ, to view the robot
    2) robot_state_publisher to broadcast the robot model
    3) robot_node.py to move the joints
    4) sim_node.py to publish the table, target, and ball
    5) sim_gui.py to start a shot
'''

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # locate RVIZ configuration file
    rviz_config = os.path.join(pkgdir("pingpong"), "rviz", "sim.rviz")

    # locate the panda urdf file
    urdf = os.path.join(pkgdir("pingpong"), "urdf", "panda_paddle.urdf")

    # Load the robot's URDF file (XML).
    with open(urdf, 'r') as file:
        robot_description = file.read()

    # configure node for robot_state_publisher
    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}]
    )

    # configure node for RVIZ
    node_rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        on_exit=Shutdown(),
    )

    # configure node for the joint trajectory
    node_trajectory = Node(
        package='pingpong',
        executable='robot_node',
        output='screen',
    )

    node_sim = Node(package='pingpong', executable='sim_node', output='screen')

    node_start_gui = Node(
        package='pingpong',
        executable='shot_gui',
        output='screen',
    )

    return LaunchDescription([
        node_robot_state_publisher,
        node_rviz,
        node_trajectory,
        node_sim,
        node_start_gui,
    ])
