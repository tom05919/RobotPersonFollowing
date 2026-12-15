"""Where the person being followed is: ETH's leader estimator, without the beacon.

ETH (arXiv 2410.00572) keeps a constant-velocity filter on the leader and
keeps predicting while they're hidden. Their filter is fed by a 3D LiDAR,
cameras and an RF beacon. Ours is fed by:
- the camera: TargetLock says which box is them, so its bearing is theirs;
- the LiDAR's leg clusters (legs.py): the cluster at the camera's bearing gives
  the range, and only the range (the direction stays the camera's). Box height
  (geometry.py) is the fallback when no cluster matches;
- legs alone, while the camera doesn't have them (beside or behind the robot,
  or a lost box): the cluster nearest the prediction, if it's clearly theirs.
  That's the stand-in for the beacon.

PersonTracker.update() runs once per cycle and returns a world.PersonEstimate:
the filter's state in the odometry frame, whether they're seen, what hid them
(a passing pedestrian or a structure, RPF-Search's split), and their trail.

Who the person is comes from TargetLock (their looks), never from here:
the filter only says where they are.

No camera, serial port or threads in here, like follow.py. Camera and LiDAR
are both taken to sit on the axle until W12's camera-to-LiDAR calibration
(the Detection's bearing is already in the robot frame).
"""
import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from world import Detection, PersonEstimate, wrap_angle

# The filter
ACCEL_NOISE = 0.5        # m^2/s^3: white-noise acceleration (a walker changes speed about this fast)
START_SPEED_SIGMA = 1.0  # m/s: velocity uncertainty when first seen
MAX_SPEED = 2.5          # m/s: a velocity estimate faster than a run is clamped (outlier guard)
# Measurement noise (1 sigma)
LEGS_SIGMA = 0.06        # m, both ways: a leg pair's midpoint swings as they walk
ONE_LEG_SIGMA = 0.12     # m: one leg, the other hidden behind it
BOX_RANGE_SIGMA = 0.10   # m, plus ...
BOX_RANGE_PER_M = 0.15   # ... this share of the range: box height is rough
CAMERA_BEARING_SIGMA = math.radians(3.0)
LEGS_HOLD_S = 1.0        # s: after their legs gave a range, a frame without them holds that range
                         # (bearing only) rather than taking the camera's box range
BOX_SCALE_RATE = 0.1     # how fast the box range's scale follows their legs (per frame with both)
BOX_SCALE_LIMITS = (0.5, 2.0)
HOLD_RANGE_SIGMA = 2.0   # m: a direction alone holds them at the last range read, this loosely,
                         # so a real range read later still wins (chosen on test_person.py's seated case)
# Gates
GATE = 9.21              # chi-square, 2 dof, 99%: a reading this unlikely isn't them...
RESET_GATE = 50.0        # ... unless the camera says it is: past this, start again from the reading
FUSE_BEARING = math.radians(4.0)   # camera bearing to leg cluster: within this ...
FUSE_HALF_WIDTH = 0.30   # m, ... plus the angle this subtends (the box centre is their torso)
FUSE_RANGE_FACTOR = 1.5  # with a box range, a cluster more than this many times nearer or further isn't them
                         # (was 2: on 2026-12-14 a table edge 1.45x nearer, in front of them, gave their range)
WALL_FUSE_SIGMAS = 1.0   # a cluster on mapped wall gives their range only within this many box-range
                         # sigmas: on 2026-12-14 a table edge 1.3 m in front of them did, while the
                         # table hid their legs from the LiDAR
LEGS_ONLY_SIGMA = 0.5    # m: follow legs alone only while the estimate is this sure
LEGS_ONLY_RATIO = 4.0    # ... and the best cluster is this much likelier than the next
# Seen again. On the robot (2026-12-13) they walked behind a desk at 1.6 m and
# 2.3 s later a sliver of them showed: its box read 3.7 m, rising to 6.5 m in
# 0.8 s. The filter took the jump and the rise as running away: 9 m out when
# the box went, 66 m out 23 s later.
SEEN_AGAIN_S = 1.0       # s unseen: after this, where they turn up says nothing of their speed ...
SETTLE_S = 1.0           # ... nor do the first readings, for this long
# Seen, hidden, trail
SEEN_S = 0.35            # updated this recently: seen (camera 30 fps, scan 10 Hz)
OTHERS_S = 0.5           # other people seen this recently count when deciding what hid them
CROSS_WIDTH = 0.40       # m: another person this close to the line of sight was in the way
TRAIL_STEP = 0.10        # m between trail points
TRAIL_S = 60.0           # s of trail kept


@dataclass
class Sighting:
    """A person box from the camera, in the robot frame."""
    bearing: float                      # rad, left-positive (geometry.bearing_deg, in radians)
    box_range: Optional[float] = None   # m from geometry.distance_m(), None if unknown
    track_id: Optional[int] = None
    likeness: Optional[float] = None    # TargetLock.likeness(), 0..1
    min_range: Optional[float] = None   # m: nearer than this the box can't be them (geometry.min_distance_m)


def fuse(t, sighting, candidates):
    """(Detection, index of the leg candidate used or None).

    The candidate nearest the camera's bearing, within FUSE_BEARING plus their
    half-width, gives the range. With a box range, candidates far from it are
    skipped and the rest are ranked by bearing and range together.

    The direction stays the camera's. On the robot (2026-12-11) the LiDAR saw
    one person standing still as two clusters 0.43 m apart (their legs, not
    paired), and taking a cluster's direction made them hop sideways between
    the two while the camera's bearing held to 0.2 deg.
    """
    best, best_cost = None, math.inf
    for i, c in enumerate(candidates or ()):
        if sighting.min_range is not None and c.range < sighting.min_range:
            continue                            # in front of them: what hides their legs
        gap = abs(wrap_angle(c.bearing - sighting.bearing))
        limit = FUSE_BEARING + math.atan2(FUSE_HALF_WIDTH, max(c.range, 0.1))
        if gap > limit:
            continue
        cost = (gap / limit) ** 2
        if sighting.box_range is not None:
            off = abs(math.log(max(c.range, 0.05) / sighting.box_range)) / math.log(FUSE_RANGE_FACTOR)
            if off > 1.0:
                continue
            cost += off ** 2
        if c.legs == 1:
            cost += 0.25                        # a pair beside a lone leg is likelier them
        if cost < best_cost:
            best, best_cost = i, cost
    like = 0.0 if sighting.likeness is None else float(sighting.likeness)
    if best is not None:
        c = candidates[best]
        return Detection(t, sighting.bearing, c.range, "legs", sighting.track_id, like), best
    if sighting.box_range is not None:
        return Detection(t, sighting.bearing, sighting.box_range, "box", sighting.track_id, like), None
    return Detection(t, sighting.bearing, None, None, sighting.track_id, like), None


def _polar_cov(theta, r, sigma_r, sigma_t):
    """Covariance of a point at range r, odom direction theta: sigma_r along the
    ray, sigma_t (m) across it."""
    u = np.array([math.cos(theta), math.sin(theta)])
    v = np.array([-u[1], u[0]])
    return sigma_r ** 2 * np.outer(u, u) + sigma_t ** 2 * np.outer(v, v)


class PersonTracker:
    """The constant-velocity Kalman filter, plus seen / hidden-by / trail."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.x = None                    # (x, y, vx, vy), odom
        self.P = None
        self.t = None                    # time of the state
        self.seen_at = None              # last update from a reading
        self.hidden_by = "none"
        self.trail = deque()
        self.others = []                 # odom (x, y) of other people this cycle (for W6's push)
        self._recent_others = deque()    # (t, x, y)
        self.detection = None            # the last Detection of them (camera), for logs and W12
        self.fix = None                  # odom (x, y) after the last reading with a range
        self.back_at = None              # when they were last seen again after SEEN_AGAIN_S unseen
        self.anchor = None               # (t, x, y), odom: where a range last placed them for sure.
                                         # Their legs do, and so does the first range since back_at
        # The camera's box range is off by its geometry's errors (its tilt and
        # field of view are placeholders: 0.45 m short at 1.75 m on the robot,
        # 2026-12-11). Their legs teach the scale: legs range / box range.
        self.box_scale = 1.0
        self.legs_at = None              # when their legs last gave the range

    @property
    def started(self):
        return self.x is not None

    # ------------------------------------------------------------ the filter

    def predict(self, t):
        if not self.started or t <= self.t:
            return
        dt = t - self.t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = ACCEL_NOISE
        Q1 = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def _start(self, t, z, R):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = R
        self._forget_speed()
        self.t = t

    def _forget_speed(self):
        """Their speed is unknown again, as when first seen."""
        self.x[2:] = 0.0
        self.P[:2, 2:] = self.P[2:, :2] = 0.0
        self.P[2:, 2:] = START_SPEED_SIGMA ** 2 * np.eye(2)

    def _mahalanobis(self, z, R):
        S = self.P[:2, :2] + R
        d = np.asarray(z) - self.x[:2]
        return float(d @ np.linalg.solve(S, d))

    def _update_position(self, z, R):
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.P = (self.P + self.P.T) / 2
        self._clamp_speed()

    def _update_bearing(self, pose, theta):
        """EKF update from a direction alone (odom angle theta, from the robot)."""
        dx, dy = self.x[0] - pose.x, self.x[1] - pose.y
        d2 = dx * dx + dy * dy
        if d2 < 0.01:
            return
        H = np.array([[-dy / d2, dx / d2, 0.0, 0.0]])
        S = float((H @ self.P @ H.T)[0, 0]) + CAMERA_BEARING_SIGMA ** 2
        innov = wrap_angle(theta - math.atan2(dy, dx))
        if innov * innov / S > GATE:
            return False                         # far off with no range: can't place them
        K = (self.P @ H.T) / S
        self.x = self.x + K[:, 0] * innov
        self.P = (np.eye(4) - K @ H) @ self.P
        self.P = (self.P + self.P.T) / 2
        self._clamp_speed()
        return True

    def _update_range(self, pose, rng, sigma):
        """EKF update from a distance alone (m, from the robot)."""
        dx, dy = self.x[0] - pose.x, self.x[1] - pose.y
        r = math.hypot(dx, dy)
        if r < 0.1:
            return
        H = np.array([[dx / r, dy / r, 0.0, 0.0]])
        S = float((H @ self.P @ H.T)[0, 0]) + sigma ** 2
        K = (self.P @ H.T) / S
        self.x = self.x + K[:, 0] * (rng - r)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.P = (self.P + self.P.T) / 2
        self._clamp_speed()

    def _clamp_speed(self):
        s = math.hypot(self.x[2], self.x[3])
        if s > MAX_SPEED:
            self.x[2:] *= MAX_SPEED / s

    def _measure(self, t, pose, bearing, rng, sigma_r, sigma_t, trusted):
        """Fold in a position reading. trusted: the camera says it's them, so a
        reading far off restarts the filter there instead of being dropped."""
        theta = pose.heading + bearing
        z = (pose.x + rng * math.cos(theta), pose.y + rng * math.sin(theta))
        R = _polar_cov(theta, rng, sigma_r, sigma_t)
        if not self.started:
            self._start(t, z, R)
        elif self._mahalanobis(z, R) <= (RESET_GATE if trusted else GATE):
            self._update_position(z, R)
        elif trusted:
            self._start(t, z, R)
        else:
            return False
        self.fix = self.x[:2].copy()
        return True

    def _in_reach(self, t, xy):
        """Could they have got to odom xy since a range last placed them for
        sure? At MAX_SPEED, the fastest the filter itself lets them go: with a
        walking speed (1.5 m/s) the box ranges of someone walking off briskly
        were mostly out of reach, and the estimate fell behind them."""
        if self.anchor is None:
            return True
        at, ax, ay = self.anchor
        return math.hypot(xy[0] - ax, xy[1] - ay) <= MAX_SPEED * (t - at)

    # ------------------------------------------------------------- per cycle

    def scaled(self, sighting):
        """sighting with its box range corrected by what their legs taught."""
        if sighting is None or sighting.box_range is None:
            return sighting
        return replace(sighting, box_range=sighting.box_range * self.box_scale)

    def update(self, t, pose, target=None, others=(), legs=None, wall_legs=(), hold=False):
        """One cycle. Returns a PersonEstimate, or None until they've first been seen.

        t: now. pose: world.Pose2D of the robot at t.
        target: Sighting of the person (TargetLock's box), or None.
        others: Sightings of everyone else the camera sees.
        legs: legs.detect_people() of the latest scan (robot frame at t), or
              None with no scan (box height alone then).
        wall_legs: leg pieces on cells the map holds as wall. Only the camera's
              reading of them may use one: the camera says a person is there,
              so the wall may be them, mapped while they stood unseen.
        hold: camera lost them at close range. Wait for the box before
              following motion or assigning unidentified legs to them again.
        """
        if hold and target is None and self.started:
            self.x[2:] = 0.0
            self.seen_at = None
        self.predict(t)
        if target is not None and self.seen_at is not None and t - self.seen_at > SEEN_AGAIN_S:
            # Where they went meanwhile isn't known, so the jump to where they
            # turn up isn't their speed. (A close loss, hold, clears seen_at
            # and stops their speed itself.)
            self._forget_speed()
            self.back_at = t
        free = list(legs or ())
        used = False
        raw_box = target.box_range if target is not None else None
        target = self.scaled(target)
        others = [self.scaled(s) for s in others]

        if target is not None:
            walls = list(wall_legs or ())
            if target.box_range is not None:
                sigma = BOX_RANGE_SIGMA + BOX_RANGE_PER_M * target.box_range
                walls = [c for c in walls if abs(c.range - target.box_range) <= WALL_FUSE_SIGMAS * sigma]
            pieces = free + walls
            det, i = fuse(t, target, pieces)
            self.detection = det
            legs_recent = self.legs_at is not None and t - self.legs_at <= LEGS_HOLD_S
            placed = False
            if i is not None:
                c = pieces[i]
                if i < len(free):
                    free.pop(i)
                sigma_r = LEGS_SIGMA if c.legs == 2 else ONE_LEG_SIGMA
                sigma_t = det.range * CAMERA_BEARING_SIGMA
                used = placed = self._measure(t, pose, det.bearing, det.range, sigma_r, sigma_t, True)
                self.legs_at = t
                if raw_box:
                    lo, hi = BOX_SCALE_LIMITS
                    self.box_scale = min(hi, max(lo, (1 - BOX_SCALE_RATE) * self.box_scale
                                                 + BOX_SCALE_RATE * det.range / raw_box))
            elif det.range is not None and not legs_recent and self._in_reach(t, det.position(pose)):
                sigma_r = BOX_RANGE_SIGMA + BOX_RANGE_PER_M * det.range
                sigma_t = det.range * CAMERA_BEARING_SIGMA
                used = self._measure(t, pose, det.bearing, det.range, sigma_r, sigma_t, True)
                placed = self.anchor is None or (self.back_at is not None and self.anchor[0] < self.back_at)
            elif self.started:
                # A direction says nothing about how far, so hold the range of
                # the last reading that had one. Otherwise the filter's speed
                # carries them off along the line of sight (to 12 m on
                # 2026-12-09: seated behind a desk, feet out of view, no LiDAR).
                # The same for a box range out of their reach: the box is
                # round part of them (2026-12-13, see SEEN_AGAIN_S).
                if self._update_bearing(pose, pose.heading + det.bearing):
                    held = math.hypot(self.fix[0] - pose.x, self.fix[1] - pose.y)
                    self._update_range(pose, held, HOLD_RANGE_SIGMA)
                    used = True
            if placed:
                self.anchor = (t, float(self.fix[0]), float(self.fix[1]))
            if used and self.back_at is not None and t - self.back_at <= SETTLE_S:
                self._forget_speed()             # a second of box ranges is no measure of speed

        other_xy = []
        for s in others:
            det, i = fuse(t, s, free)
            if i is not None:
                free.pop(i)
            p = det.position(pose)
            if p is not None:
                other_xy.append(p)

        if target is None and self.started and free and not hold:
            i = self._legs_only(pose, free)
            if i is not None:
                c = free.pop(i)
                sigma = LEGS_SIGMA if c.legs == 2 else ONE_LEG_SIGMA
                used = self._measure(t, pose, c.bearing, c.range, sigma, sigma, False)

        other_xy += [tuple(pose.to_odom((c.x, c.y))) for c in free if c.legs == 2]
        self.others = other_xy
        self._remember_others(t, other_xy)

        if not self.started:
            return None
        if used:
            self.seen_at = t
            if target is not None:       # search retraces camera-confirmed positions only
                self._add_trail(t)
        seen = self._seen(t)
        if seen:
            self.hidden_by = "none"
        elif self.hidden_by == "none":          # just lost: decide once, keep it till seen
            self.hidden_by = self._what_hid_them(t, pose)
        return PersonEstimate(t, self.x.copy(), self.P.copy(), seen, self.hidden_by, list(self.trail))

    def _seen(self, t):
        return self.seen_at is not None and t - self.seen_at <= SEEN_S

    def _legs_only(self, pose, candidates):
        """Index of the candidate that's clearly them by position alone, or None."""
        if math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0)) > LEGS_ONLY_SIGMA:
            return None
        scored = []
        for i, c in enumerate(candidates):
            z = pose.to_odom((c.x, c.y))
            sigma = LEGS_SIGMA if c.legs == 2 else ONE_LEG_SIGMA
            scored.append((self._mahalanobis(z, sigma ** 2 * np.eye(2)), i))
        scored.sort()
        if scored[0][0] > GATE:
            return None
        if len(scored) > 1 and scored[1][0] <= GATE and scored[1][0] < LEGS_ONLY_RATIO * scored[0][0]:
            return None                          # two clusters could be them: don't guess
        return scored[0][1]

    def _remember_others(self, t, xy):
        self._recent_others.extend((t, x, y) for x, y in xy)
        while self._recent_others and t - self._recent_others[0][0] > OTHERS_S:
            self._recent_others.popleft()

    def _what_hid_them(self, t, pose):
        """RPF-Search's split, simplified: lost just as someone else stood
        between the robot and them -> "pedestrian"; otherwise "structure"."""
        robot = np.array([pose.x, pose.y])
        them = self.x[:2]
        line = them - robot
        length2 = float(line @ line)
        if length2 < 1e-6:
            return "structure"
        for _, x, y in self._recent_others:
            p = np.array([x, y]) - robot
            u = float(p @ line) / length2
            if 0.0 < u < 1.0:
                off = abs(float(line[0] * p[1] - line[1] * p[0])) / math.sqrt(length2)
                if off <= CROSS_WIDTH:
                    return "pedestrian"
        return "structure"

    def _add_trail(self, t):
        x, y = float(self.x[0]), float(self.x[1])
        if not self.trail or math.hypot(x - self.trail[-1][1], y - self.trail[-1][2]) >= TRAIL_STEP:
            self.trail.append((t, x, y))
        while self.trail and t - self.trail[0][0] > TRAIL_S:
            self.trail.popleft()
