"""sim_environment.py
    
    This file provides geometry definitions for elements in the simulation's scene.
    It defines parameters for a ball, target, net, and ping pong table.

    All measurements are in *meters* and are relative to the panda base frame,
    panda_link0. Ping-pong table measurements are sized according to regulations
"""

from dataclasses import dataclass


# frame everything here is relative to
FRAME_ID = "panda_link0"

# ball
BALL_RADIUS = 0.020

#target 
TARGET_RADIUS = 0.080

# net
NET_HEIGHT = 0.1525
NET_OVERHANG = 0.1525  # Distance the net extends beyond each side of its width.

# table
@dataclass(frozen=True)
class Table:
    """The table extends away from the robot along +X, with +Z pointing up."""

    # These three coordinates locate the midpoint of the far edge in panda_link0.
    far_x: float = 3.24  # X at the far edge (0.50 m to the near edge + 2.74 m of table).
    center_y: float = 0.0  # center the table on the robot
    top_z: float = 0.25  # height of Z of the playing surface, measured up from the robot base.
    # NOTE: we're going to pretend like the robot is on a 0.51m pedestal allowing it to play on 
    # regulation height net of 0.71m = 0.25 (top_z) + 0.51 (robot base height)

    length: float = 2.74  # Distance from the near edge to the far edge, along X.
    width: float = 1.525  # Distance from one sideline to the other, along Y.

    @property
    def near_x(self) -> float:
        return self.far_x - self.length

    @property
    def center_x(self) -> float:
        return self.far_x - self.length / 2

    def contains_xy(self, x: float, y: float, margin: float = 0.0) -> bool:
        """
        Parameters
        ----------
        x: float
            x position of the point (m)
        y: float
            y position of the point (m)
        margin: float, default=0.0
            Points are contained if they are at least `margin` meters inside every table
            edge.
        
        Returns
        -------
        True if contained, False otherwise
        """
        within_length = self.near_x + margin <= x <= self.far_x - margin
        within_width = abs(y - self.center_y) <= self.width/2 - margin
        return within_length and within_width

    def contains_target(self, x: float, y: float) -> bool:
        """Keep the entire target circle inside the opponent's half."""
        
        return (
            self.center_x + TARGET_RADIUS <= x <= self.far_x - TARGET_RADIUS
            and abs(y - self.center_y) <= self.width / 2 - TARGET_RADIUS
        )


TABLE = Table()
FLOOR_Z = TABLE.top_z - 0.76  # A regulation playing surface is 0.76 m above the floor.

def can_place_target(x: float, y: float) -> bool:
    """
    Parameters
    ----------
    x: float
        x position of the center of the target
    y: float
        y position of the center of the target
    
    Returns
    -------
    True if the target is placed within the table and on the opponents side
    False otherwise
    """
    fits_on_table = TABLE.contains_xy(x, y, margin=TARGET_RADIUS)
    fits_on_far_half = x >= TABLE.center_x + TARGET_RADIUS
    return fits_on_table and fits_on_far_half

