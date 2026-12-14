"""Shared types for beacon-free following and search (workstream W0).

Every other workstream (LD19 driver, sim, odometry, person estimator, grid and
A*, RMPs, goal selector, view, integration) passes these between its steps, so
keep them small and stable. Add fields with defaults; don't rename or remove.
See docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md.

Conventions, everywhere unless a name says otherwise:
- SI units: metres, seconds, m/s.
- Angles in radians, left / counter-clockwise positive, wrapped to [-pi, pi).
- Positions are in the odometry frame ("odom"): x forward and y left of where
  the robot started, fixed to the floor. "Robot frame" means x forward and y
  left of the axle centre, turning with the robot.
- Times are time.monotonic() seconds (the sim uses its own clock the same way).
- The one exception is Command: its units are the firmware's $V,<mm/s>,<deg/s>#.

No camera, serial port or threads in here, like follow.py.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


def wrap_angle(a):
    """Wrap an angle (radians) to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------- robot pose

@dataclass
class Pose2D:
    """Where the robot is, in the odometry frame. Made by odometry (W3) and the sim."""
    t: float
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0    # rad, 0 = odom x axis, left-positive
    v: float = 0.0          # m/s forward
    omega: float = 0.0      # rad/s, left-positive
    pitch: float = 0.0      # rad, the body's lean; positive = leaning forward (nose down)

    def to_odom(self, xy):
        """Robot-frame point(s) -> odom frame. xy: (2,) or (N, 2). Returns the same shape."""
        p = np.asarray(xy, dtype=float)
        c, s = math.cos(self.heading), math.sin(self.heading)
        rot = np.array([[c, -s], [s, c]])
        return p @ rot.T + np.array([self.x, self.y])

    def to_robot(self, xy):
        """Odom-frame point(s) -> robot frame. xy: (2,) or (N, 2). Returns the same shape."""
        p = np.asarray(xy, dtype=float) - np.array([self.x, self.y])
        c, s = math.cos(self.heading), math.sin(self.heading)
        rot = np.array([[c, s], [-s, c]])
        return p @ rot.T


# ---------------------------------------------------------------------- scan

@dataclass
class Scan:
    """One LiDAR revolution. Made by the LD19 driver (W1) and the simulated LD19 (W2).

    Robot frame: the driver has already flipped the LD19's clockwise angles to
    left-positive and added the mounting angle, so angle 0 is straight ahead.
    All arrays have one entry per point, in the order the points were measured.
    A point with no usable return (too close, too weak, masked, or dropped by
    the tilt filter) keeps its slot with range NaN, so the arrays stay aligned.
    """
    t0: float                   # time of the first point
    angles: np.ndarray          # rad, robot frame
    ranges: np.ndarray          # m, NaN = no usable return
    strength: np.ndarray        # LD19 intensity, 0-255 (sim: 200 for a hit)
    stamps: np.ndarray          # time of each point, seconds (same clock as t0)

    def __post_init__(self):
        self.angles = np.asarray(self.angles, dtype=float)
        self.ranges = np.asarray(self.ranges, dtype=float)
        self.strength = np.asarray(self.strength, dtype=float)
        self.stamps = np.asarray(self.stamps, dtype=float)
        n = len(self.angles)
        for name in ("ranges", "strength", "stamps"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"Scan.{name} has {len(getattr(self, name))} points, angles has {n}")

    def __len__(self):
        return len(self.angles)

    @property
    def valid(self):
        """Boolean mask of points with a usable return."""
        return np.isfinite(self.ranges)

    def points(self):
        """(N, 2) robot-frame x, y of the valid points."""
        ok = self.valid
        r, a = self.ranges[ok], self.angles[ok]
        return np.column_stack((r * np.cos(a), r * np.sin(a)))


# ----------------------------------------------------------------- the person

RANGE_SOURCES = ("legs", "box")
HIDDEN_BY = ("none", "pedestrian", "structure")


@dataclass
class Detection:
    """The clicked person seen in one camera frame. Made by camera-to-leg fusion (W4).

    bearing is in the robot frame (camera-to-LiDAR calibration already applied).
    range is None when neither a leg cluster nor a box height gave one.
    """
    t: float
    bearing: float                      # rad, left-positive, 0 = straight ahead
    range: Optional[float] = None       # m from the axle centre
    range_source: Optional[str] = None  # "legs", "box", or None when range is None
    track_id: Optional[int] = None      # BoT-SORT id
    likeness: float = 0.0               # 0..1, appearance match to the clicked person

    def __post_init__(self):
        if self.range is None:
            if self.range_source is not None:
                raise ValueError("Detection.range_source must be None when range is None")
        elif self.range_source not in RANGE_SOURCES:
            raise ValueError(f"Detection.range_source must be one of {RANGE_SOURCES}, got {self.range_source!r}")

    def position(self, pose):
        """Odom-frame (x, y) of the person, or None without a range. pose: Pose2D."""
        if self.range is None:
            return None
        rel = (self.range * math.cos(self.bearing), self.range * math.sin(self.bearing))
        return tuple(pose.to_odom(rel))


@dataclass
class PersonEstimate:
    """Where the person is, from the constant-velocity Kalman filter (W4).

    mean is (x, y, vx, vy) in odom; cov is its 4x4 covariance. While hidden,
    the filter keeps predicting, so mean moves on and cov grows.
    trail is their recent path as (t, x, y) tuples, oldest first.
    """
    t: float
    mean: np.ndarray
    cov: np.ndarray
    seen: bool = True
    hidden_by: str = "none"             # "none" / "pedestrian" / "structure"
    trail: List[Tuple[float, float, float]] = field(default_factory=list)

    def __post_init__(self):
        self.mean = np.asarray(self.mean, dtype=float).reshape(4)
        self.cov = np.asarray(self.cov, dtype=float).reshape(4, 4)
        if self.hidden_by not in HIDDEN_BY:
            raise ValueError(f"PersonEstimate.hidden_by must be one of {HIDDEN_BY}, got {self.hidden_by!r}")

    @property
    def xy(self):
        return float(self.mean[0]), float(self.mean[1])

    @property
    def velocity(self):
        return float(self.mean[2]), float(self.mean[3])

    @property
    def speed(self):
        return math.hypot(self.mean[2], self.mean[3])

    @property
    def position_sigma(self):
        """Rough 1-sigma position uncertainty, m (sqrt of the larger position eigenvalue)."""
        return math.sqrt(max(np.linalg.eigvalsh(self.cov[:2, :2]).max(), 0.0))


# ----------------------------------------------------------------------- map

@dataclass
class Grid:
    """Occupancy grid in the odom frame. Made by the grid (W5).

    log_odds[row, col]: row runs along y, col along x. Cell (row, col) covers
    x in [origin_x + col*res, origin_x + (col+1)*res), likewise y.
    0 = unknown; positive = occupied; negative = free. The grid rolls with the
    robot by moving origin, so store positions in odom, never as cell indices.
    W5 owns how cells are updated; it may also speed up distance_field, but
    keeps these names and meanings.
    """
    origin: Tuple[float, float]         # odom (x, y) of the corner of cell (0, 0)
    log_odds: np.ndarray                # (rows, cols) float
    res: float = 0.05                   # m per cell

    OCCUPIED_ABOVE = 0.85               # log-odds: about p > 0.7
    FREE_BELOW = -0.85                  # log-odds: about p < 0.3

    @classmethod
    def empty(cls, center, size_m=10.0, res=0.05):
        """An all-unknown square grid of side size_m centred on center (x, y)."""
        n = int(round(size_m / res))
        origin = (center[0] - n * res / 2.0, center[1] - n * res / 2.0)
        return cls(origin=origin, log_odds=np.zeros((n, n)), res=res)

    @property
    def shape(self):
        return self.log_odds.shape

    def occupied(self):
        return self.log_odds > self.OCCUPIED_ABOVE

    def free(self):
        return self.log_odds < self.FREE_BELOW

    def unknown(self):
        """Neither occupied nor free. The person may be here; the robot may not drive here."""
        return ~(self.occupied() | self.free())

    def to_cell(self, xy):
        """Odom (x, y) -> integer (row, col). Works on (2,) or (N, 2); may be out of bounds."""
        p = np.asarray(xy, dtype=float)
        col = np.floor((p[..., 0] - self.origin[0]) / self.res).astype(int)
        row = np.floor((p[..., 1] - self.origin[1]) / self.res).astype(int)
        return np.stack((row, col), axis=-1)

    def to_xy(self, rc):
        """(row, col) -> odom (x, y) of the cell centre. Works on (2,) or (N, 2)."""
        c = np.asarray(rc, dtype=float)
        x = self.origin[0] + (c[..., 1] + 0.5) * self.res
        y = self.origin[1] + (c[..., 0] + 0.5) * self.res
        return np.stack((x, y), axis=-1)

    def in_bounds(self, rc):
        c = np.asarray(rc)
        rows, cols = self.shape
        return (c[..., 0] >= 0) & (c[..., 0] < rows) & (c[..., 1] >= 0) & (c[..., 1] < cols)

    def distance_field(self, unknown_is_obstacle=False):
        """Metres from each cell centre to the nearest occupied cell centre.

        Cells with no obstacle anywhere in the grid get inf. Exact Euclidean
        distance, done separably (rows, then columns) in numpy: about 20 ms on
        200 x 200 cells.
        """
        obstacle = self.occupied()
        if unknown_is_obstacle:
            obstacle = obstacle | self.unknown()
        return _edt(obstacle) * self.res


def _edt(mask):
    """Exact Euclidean distance (in cells) from every cell to the nearest True cell."""
    rows, cols = mask.shape
    if not mask.any():
        return np.full(mask.shape, np.inf)
    # Pass 1: along each row, distance to the nearest True cell in that row.
    j = np.arange(cols)
    gap = np.full(mask.shape, np.inf)
    for r in range(rows):
        k = np.flatnonzero(mask[r])
        if k.size:
            gap[r] = np.abs(j[:, None] - k[None, :]).min(axis=1)
    # Pass 2: down each column, min over rows k of gap[k]^2 + (i - k)^2.
    i = np.arange(rows)
    di2 = (i[:, None] - i[None, :]) ** 2            # (rows, rows)
    g2 = gap ** 2
    out = np.empty(mask.shape)
    for c in range(cols):
        out[:, c] = (g2[None, :, c] + di2).min(axis=1)
    return np.sqrt(out)


# ---------------------------------------------------------- goal and command

GOAL_KINDS = ("follow", "predicted", "trail", "viewpoint", "stop")


@dataclass
class Goal:
    """Where to drive next. Made by the goal selector (W7); used by A* (W5) and RMPs (W6).

    For "stop", x and y are where the robot is; navigation should hold still.
    face is the heading to end up facing (rad, odom), or None for don't care.
    """
    kind: str
    x: float
    y: float
    face: Optional[float] = None

    def __post_init__(self):
        if self.kind not in GOAL_KINDS:
            raise ValueError(f"Goal.kind must be one of {GOAL_KINDS}, got {self.kind!r}")

    @property
    def xy(self):
        return self.x, self.y


MAX_SPEED_MPS = 1.0     # the firmware's limits (0.5 m/s until 2026-12-14): a ceiling for speed
                        # trials. Follow drives at FollowController.MAX_SPEED until the follow
                        # page's speed control is turned up
MAX_TURN_DPS = 120.0


@dataclass
class Command:
    """What to send the robot. In the firmware's units, not radians: $V,<mm/s>,<deg/s>#.

    Made by RMPs (W6) after follow.py's speed-up and braking limiter; sent by
    link.py on the robot or sim_link.py in the sim. turn_dps is left-positive.
    """
    speed_mps: float = 0.0
    turn_dps: float = 0.0

    def clamped(self):
        """A copy within the firmware's limits."""
        return Command(max(-MAX_SPEED_MPS, min(MAX_SPEED_MPS, self.speed_mps)),
                       max(-MAX_TURN_DPS, min(MAX_TURN_DPS, self.turn_dps)))

    @classmethod
    def from_si(cls, v_mps, omega_rps):
        """From m/s and rad/s."""
        return cls(v_mps, math.degrees(omega_rps))

    @classmethod
    def stop(cls):
        return cls(0.0, 0.0)
