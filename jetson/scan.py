"""Clean one LiDAR turn so the grid (W5) and the leg finder (W4) can trust it.

    from scan import ScanCleaner
    cleaner = ScanCleaner(height=0.30, mask=[(math.radians(170), math.radians(-170))])
    clean = cleaner.clean(scan, poses)   # poses: recent Pose2D samples covering the scan

Pure numpy functions on world.Scan, no serial port or threads, so the same code
runs on LD19 scans (jetson/ld19.py), the simulated LD19 and recordings. Every
step returns a new Scan and keeps one slot per point: a point a step throws
away gets range NaN (world.Scan's rule), so the arrays stay aligned with the
stamps and strengths.

The steps, in the order clean() runs them:
1. Range gate: too close (inside the LD19's own blind range) or beyond 12 m.
2. Mask: the robot's own body and the mast's blind wedge.
3. Tilt filter: a balancing robot leans to brake, and the scan plane then
   meets the floor at about h / tan(pitch). Returns at or past that distance
   are floor, not a wall: drop them.
4. Deskew: one turn takes 0.1 s, so at 60 deg/s the robot turns 6 deg during
   it. Rotate each point by how far the robot had turned when it was measured.

The angle flip and mounting angle (to_robot_frame) happen in the driver, before
any of this, because world.Scan is always in the robot frame.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from world import Scan, wrap_angle

MIN_RANGE_M = 0.02      # the LD19's blind range
MAX_RANGE_M = 12.0


def wrap(a):
    """wrap_angle for arrays: radians to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def to_robot_frame(sensor_angles, mount_angle=0.0):
    """LD19 angles (clockwise from the arrow on its case) -> robot frame
    (left-positive, 0 straight ahead). mount_angle: where the arrow points,
    radians left of straight ahead (pi if the arrow faces backward)."""
    return wrap(-np.asarray(sensor_angles, dtype=float) + mount_angle)


def _with_ranges(scan, ranges, angles=None):
    return Scan(t0=scan.t0, angles=scan.angles if angles is None else angles,
                ranges=ranges, strength=scan.strength, stamps=scan.stamps)


def range_gate(scan, min_range=MIN_RANGE_M, max_range=MAX_RANGE_M, min_strength=0):
    """NaN out returns closer than min_range, beyond max_range, or weaker than min_strength."""
    r = scan.ranges.copy()
    with np.errstate(invalid="ignore"):
        bad = (r < min_range) | (r > max_range) | (scan.strength < min_strength)
    r[bad] = np.nan
    return _with_ranges(scan, r)


def in_wedges(angles, wedges):
    """Boolean mask: angle inside any (start, end) wedge. A wedge runs
    counter-clockwise from start to end, so (170 deg, -170 deg) in radians is
    the 20 deg straight behind."""
    a = wrap(angles)
    hit = np.zeros(a.shape, dtype=bool)
    for start, end in wedges:
        span = (end - start) % (2.0 * math.pi)
        hit |= ((a - start) % (2.0 * math.pi)) <= span
    return hit


def mask(scan, wedges=(), body_radius=0.0):
    """NaN out points inside the blind wedges, and anything within body_radius
    (the robot's own body, seen from the LiDAR)."""
    r = scan.ranges.copy()
    bad = in_wedges(scan.angles, wedges)
    with np.errstate(invalid="ignore"):
        bad |= r <= body_radius
    r[bad] = np.nan
    return _with_ranges(scan, r)


def learn_mask(scans, near=0.25, share=0.8, bin_deg=2.0):
    """Measure the blind wedges from the first scans, with nothing near the
    robot: angle bins where at least `share` of the scans saw something within
    `near` metres (the mast, a wheel, a cable). Returns (start, end) wedges in
    radians for mask(), merged where bins touch."""
    n_bins = int(round(360.0 / bin_deg))
    hits = np.zeros(n_bins)
    for s in scans:
        with np.errstate(invalid="ignore"):
            close = s.ranges <= near
        b = ((np.degrees(wrap(s.angles[close])) + 180.0) // bin_deg).astype(int) % n_bins
        hits[np.unique(b)] += 1
    blocked = hits >= share * max(len(scans), 1)
    if not blocked.any():
        return []
    if blocked.all():
        return [(-math.pi, math.pi - 1e-9)]
    # walk from a clear bin so a wedge across +/-180 stays in one piece
    first_clear = int(np.argmin(blocked))
    wedges, start = [], None
    for k in range(n_bins + 1):
        i = (first_clear + k) % n_bins
        if blocked[i] and start is None:
            start = i
        elif not blocked[i] and start is not None:
            wedges.append((math.radians(start * bin_deg - 180.0),
                           math.radians(i * bin_deg - 180.0)))
            start = None
    return [(wrap_angle(a), wrap_angle(b)) for a, b in wedges]


def floor_range(angles, pitch, height, margin=0.0):
    """How far a beam at each robot-frame angle goes before it hits the floor,
    for a body pitch (rad, positive = leaning forward) and the LiDAR at
    `height` m. Leaning forward tilts the front of the scan plane down by
    pitch * cos(angle), and the back up. Beams that point level or up never
    reach the floor: inf. margin (rad) is added to the downward tilt to
    cover the error in the pitch reading."""
    down = np.asarray(pitch, dtype=float) * np.cos(angles) + margin
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(down > 0, height / np.sin(np.clip(down, 1e-9, math.pi / 2)), np.inf)
    return d


def tilt_filter(scan, pitch, height, margin=math.radians(1.0), level_pitch=0.0):
    """NaN out returns at or beyond where the tilted scan plane meets the floor.

    pitch: the body's pitch (rad, forward positive) at each point's time, or
    one number. level_pitch: the pitch at which the scan plane is level (the
    LiDAR's mounting tilt plus the firmware's balance-point offset); measure it
    with the robot balancing still. margin: extra downward tilt allowed for the
    pitch reading's error. The firmware is off by 3-4 deg while accelerating;
    1 deg keeps the cut beyond 12 m at rest with the LiDAR at 0.3 m. Set it
    from the braking logs.
    """
    p = np.broadcast_to(np.asarray(pitch, dtype=float) - level_pitch, scan.ranges.shape)
    limit = floor_range(scan.angles, p, height, margin)
    r = scan.ranges.copy()
    with np.errstate(invalid="ignore"):
        r[r >= limit] = np.nan
    return _with_ranges(scan, r)


def deskew(scan, heading, t_ref=None):
    """Rotate each point to where it would be seen from the robot's heading at
    t_ref (default: the last point's time, so the scan matches the newest pose).

    heading: the robot's heading (rad) at each point's time, e.g. from
    interpolate(). Only rotation is corrected, as the plan says: at 0.5 m/s the
    robot moves 5 cm in one turn, and the LiDAR's few cm off the turning centre
    adds a few mm more.
    """
    h = np.asarray(heading, dtype=float)
    if t_ref is None:
        h_ref = h[-1] if h.size else 0.0
    else:
        h_ref = np.interp(t_ref, scan.stamps, np.unwrap(h)) if h.size > 1 else float(h)
    turned = wrap(h - h_ref)
    return _with_ranges(scan, scan.ranges, angles=wrap(scan.angles + turned))


def interpolate(poses, stamps):
    """Heading and pitch at each stamp, from Pose2D samples (any order, at
    least one). Heading is unwrapped before interpolating so a turn through
    +/-180 deg doesn't spin the wrong way. Outside the samples' time span it
    holds the nearest sample."""
    poses = sorted(poses, key=lambda p: p.t)
    t = np.array([p.t for p in poses], dtype=float)
    h = np.unwrap(np.array([p.heading for p in poses], dtype=float))
    pitch = np.array([p.pitch for p in poses], dtype=float)
    return wrap(np.interp(stamps, t, h)), np.interp(stamps, t, pitch)


@dataclass
class ScanCleaner:
    """The whole cleanup with one robot's settings. Measure them on the robot:
    height and level_pitch with a tape and a still robot, mask with learn_mask()."""
    height: float = 0.30                # m, LiDAR scan plane above the floor
    mask: list = field(default_factory=list)   # (start, end) blind wedges, rad
    body_radius: float = 0.0            # m, drop anything this close
    min_range: float = MIN_RANGE_M
    max_range: float = MAX_RANGE_M
    min_strength: float = 0
    tilt_margin: float = math.radians(1.0)
    level_pitch: float = 0.0

    def clean(self, scan, poses=None):
        """Range gate and mask always. Tilt filter and deskew need poses: Pose2D
        samples covering the scan's time (odometry at 20+ Hz). Without them
        those two steps are skipped, which is right only for a robot standing
        still."""
        s = range_gate(scan, self.min_range, self.max_range, self.min_strength)
        s = mask(s, self.mask, self.body_radius)
        if poses:
            heading, pitch = interpolate(poses, s.stamps)
            s = tilt_filter(s, pitch, self.height, self.tilt_margin, self.level_pitch)
            s = deskew(s, heading)
        return s
