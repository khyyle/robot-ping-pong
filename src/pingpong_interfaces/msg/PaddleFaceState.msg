# Pose and twist are expressed in header.frame_id at header.stamp.
std_msgs/Header header
# Origin at the center of the striking face, local +Z pointing outward.
geometry_msgs/Pose pose
# Linear velocity at that center (m/s) and angular velocity (rad/s).
geometry_msgs/Twist twist
