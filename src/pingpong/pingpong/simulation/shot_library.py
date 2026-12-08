from dataclasses import dataclass

from .environment import TABLE


@dataclass(frozen=True)
class Shot:
    name: str
    position: tuple[float, float, float] # (x, y, z)
    velocity: tuple[float, float, float] # (vx, vy, vz)
    target: tuple[float, float, float]   # (x, y, z)


DEFAULT_SHOT = Shot(
    "Center feed",
    (TABLE.near_x + 0.55, TABLE.center_y, TABLE.top_z + 0.35),
    (-2.0, 0.0, 1.3),
    (TABLE.center_x + TABLE.length / 4, TABLE.center_y, TABLE.top_z),
)


DEMO_SHOTS = (
    Shot("Center feed", (2.55, 0.0, 0.62), (-2.75, 0.0, 3.50), DEFAULT_SHOT.target),
    Shot("Forward reach", (2.506, 0.0, 0.70), (-1.80, 0.0, 3.30), DEFAULT_SHOT.target),
    Shot("Diagonal reach", (1.228, -1.441, 0.618), (-0.27, 2.65, 3.00), DEFAULT_SHOT.target),
    Shot("Overhead reach", (2.60, 0.08, 0.67), (-4.20, 0.0, 4.15), DEFAULT_SHOT.target),
    Shot("Far side +Y", (1.65, 0.705, 0.58), (-2.00, 0.49, 3.20), DEFAULT_SHOT.target),
    Shot("Far side -Y", (1.705, -0.708, 0.596), (-2.00, -0.49, 3.20), DEFAULT_SHOT.target),
    Shot("Diagonal +Y", (1.39, -0.77, 0.57), (-0.64, 1.90, 3.25), DEFAULT_SHOT.target),
    Shot("Diagonal -Y", (1.31, 0.651, 0.592), (-0.64, -1.90, 3.25), DEFAULT_SHOT.target),
    Shot("Behind robot", (1.393, 0.223, 0.608), (-2.55, 0.0, 4.25), DEFAULT_SHOT.target),
)
