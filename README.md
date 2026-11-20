# robot-ping-pong

TODO

## Build packages

```zsh
colcon build --symlink-install
source install/setup.zsh
```

ROS packages live directly or recursively beneath `src/`. Generated `.pixi/`, `build/`, `install/`, and `log/` directories and large ROS bag recordings are ignored by Git.

## Running a package

```zsh
ros2 run <package-name> <executable-name>
ros2 launch <package-name> <launch-file>
```

Package names are defined in `package.xml`. Python executable names are defined under `console_scripts` in the package's `setup.py`.

## Visualizing any URDF

URDF visualization normally needs three processes running in parallel:

1. RViz displays the robot.
2. `robot_state_publisher` loads the URDF and computes link transforms.
3. A joint-state publisher supplies angles for the movable joints.

Run each command in a separate terminal. Each terminal must be inside `pixi shell -e jazzy` and have `install/setup.zsh` sourced.

```zsh
# Terminal 1: Display robot data using an existing RViz configuration.
ros2 run rviz2 rviz2 -d <path-to-config.rviz>

# Terminal 2: Load an arbitrary URDF.
ros2 run robot_state_publisher robot_state_publisher <path-to-robot.urdf>

# Terminal 3, option A: Set joint angles with sliders.
ros2 run joint_state_publisher_gui joint_state_publisher_gui

# Terminal 3, option B: Publish joint angles from your own node.
ros2 run <package-name> <joint-publisher-executable>
```

Without an RViz configuration, run `ros2 run rviz2 rviz2`, add a `RobotModel` display, use `/robot_description` as its description topic, and set the fixed frame to the URDF's root link.

The custom publisher must send `sensor_msgs/JointState` messages on `/joint_states`. Its joint names must exactly match the movable joint names in the URDF. Run only one joint-state publisher at a time.

A launch file can start these processes together:

```zsh
ros2 launch <package-name> <launch-file> <argument>:=<value>
```

## Recording and plotting joint states

Start the recorder before the motion if the beginning matters. Choose a new bag name for each recording because the output directory must not already exist.

```zsh
# Record /joint_states until Control-C.
ros2 bag record -o data/<bag-name> --topics /joint_states

# Plot every joint after the recorder has stopped.
ros2 run utils plotjoints data/<bag-name> all
```

### Inspect the ROS graph

```zsh
ros2 node list
ros2 topic info /joint_states -v
ros2 topic echo /joint_states --once
```
