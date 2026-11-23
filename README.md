# robot-ping-pong

TODO

## Build packages

```zsh
colcon build --symlink-install
source install/setup.zsh
```

## Run the simulation

```zsh
ros2 launch pingpong sim.launch.py
```

In RViz, select **Interact**. Drag the white ball across the table to choose its
release position. Drag the cyan arrow tip to set the direction and speed. Both
have a vertical handle for height. The GUI shows the release velocity components
in the robot base frame and their total speed as you drag. A 20 cm arrow
represents 1 m/s. Drag the orange target anywhere it fits on the opponent's
half, then click **Run shot**.
The same setup returns after the shot.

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
