"""Where the person being followed is: ETH's leader estimator, without the beacon.

ETH (arXiv 2410.00572) keeps a constant-velocity filter on the leader and
keeps predicting while they're hidden. Their filter is fed by a 3D LiDAR,
cameras and an RF beacon. Ours is fed by:
- the camera: TargetLock says which box is them, so its bearing is theirs;
- the LiDAR's leg clusters (legs.py): the cluster at the camera's bearing gives
  the range. Box height (geometry.py) is the fallback when no cluster matches;
- legs alone, while the camera doesn't have them (beside or behind the robot,
  or a lost box): the cluster nearest the prediction, if it's clearly theirs.
  That's the stand-in for the beacon.

PersonTracker.update() runs once per cycle and returns a world.PersonEstimate:
the filter's state in the odometry frame, whether they're seen, what hid them
(a passing pedestrian or a structure, RPF-Search's split), and their trail.

PersonTracker.plausible() says whether a camera box could be them, by where
a fresh, sure estimate says they are; TargetLock asks it before a box may
carry them, since two people can look alike but can't stand in one place.

Also here: freeze_looks(), which stops TargetLock adding looks to its gallery
while another person's box overlaps theirs, so a crossing can't teach it the
wrong clothes.

No camera, serial port or threads in here, like follow.py. Camera and LiDAR
are both taken to sit on the axle until W12's camera-to-LiDAR calibration
(the Detection's bearing is already in the robot frame).
"""
import math
from collections import deque
from dataclasses import dataclass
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
HOLD_RANGE_SIGMA = 2.0   # m: a direction alone holds them at the last range read, this loosely,
                         # so a real range read later still wins (chosen on test_person.py's seated case)
# Gates
GATE = 9.21              # chi-square, 2 dof, 99%: a reading this unlikely isn't them...
RESET_GATE = 50.0        # ... unless the camera says it is: past this, start again from the reading
FUSE_BEARING = math.radians(4.0)   # camera bearing to leg cluster: within this ...
FUSE_HALF_WIDTH = 0.30   # m, ... plus the angle this subtends (the box centre is their torso)
FUSE_RANGE_FACTOR = 2.0  # with a box range, a cluster more than this many times nearer or further isn't them
LEGS_ONLY_SIGMA = 0.5    # m: follow legs alone only while the estimate is this sure
# Could a camera box be them? (plausible())
PLAUSIBLE_SEEN_S = 1.0   # the estimate has a say only while it was updated this recently ...
PLAUSIBLE_SIGMA = 0.4    # ... and is this sure (m)
PLAUSIBLE_SIGMAS = 3.0   # a box further off than this many sigmas isn't them ...
PLAUSIBLE_MIN_M = 0.5    # ... but a range this close to theirs always fits: a person's own depth,
                         # which leg the LiDAR sees, an estimate a step behind (or just knocked off)
TORSO_M = 0.15           # m: a box's centre may sit this far beside the middle of their legs
PICTURE_AGE_S = 0.1      # s: a picture is about this old when it's judged; turning moves bearings by omega * this
LEGS_ONLY_RATIO = 4.0    # ... and the best cluster is this much likelier than the next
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
    range_bound: Optional[float] = None  # m: feet below the picture, so nearer than this (geometry.closer_than())


def fuse(t, sighting, candidates):
    """(Detection, index of the leg candidate used or None).

    The candidate nearest the camera's bearing, within FUSE_BEARING plus their
    half-width, gives the range. With a box range, candidates far from it are
    skipped and the rest are ranked by bearing and range together.
    """
    best, best_cost = None, math.inf
    for i, c in enumerate(candidates or ()):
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
        return Detection(t, c.bearing, c.range, "legs", sighting.track_id, like), best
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
        self.P[2, 2] = self.P[3, 3] = START_SPEED_SIGMA ** 2
        self.t = t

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

    # ------------------------------------------------------------- per cycle

    def update(self, t, pose, target=None, others=(), legs=None, wall_legs=()):
        """One cycle. Returns a PersonEstimate, or None until they've first been seen.

        t: now. pose: world.Pose2D of the robot at t.
        target: Sighting of the person (TargetLock's box), or None.
        others: Sightings of everyone else the camera sees.
        legs: legs.detect_people() of the latest scan (robot frame at t), or
              None with no scan (box height alone then).
        wall_legs: leg pieces on cells the map holds as wall. Only the camera's
              reading of them may use one: the camera says a person is there,
              so the wall may be them, mapped while they stood unseen.
        """
        self.predict(t)
        free = list(legs or ())
        used = False

        if target is not None:
            pieces = free + list(wall_legs or ())
            det, i = fuse(t, target, pieces)
            self.detection = det
            if i is not None:
                c = pieces[i]
                if i < len(free):
                    free.pop(i)
                sigma = LEGS_SIGMA if c.legs == 2 else ONE_LEG_SIGMA
                used = self._measure(t, pose, det.bearing, det.range, sigma, sigma, True)
            elif det.range is not None:
                sigma_r = BOX_RANGE_SIGMA + BOX_RANGE_PER_M * det.range
                sigma_t = det.range * CAMERA_BEARING_SIGMA
                used = self._measure(t, pose, det.bearing, det.range, sigma_r, sigma_t, True)
            elif self.started:
                # A direction says nothing about how far, so hold the range of
                # the last reading that had one. Otherwise the filter's speed
                # carries them off along the line of sight (to 12 m on
                # 2026-12-09: seated behind a desk, feet out of view, no LiDAR).
                if self._update_bearing(pose, pose.heading + det.bearing):
                    held = math.hypot(self.fix[0] - pose.x, self.fix[1] - pose.y)
                    self._update_range(pose, held, HOLD_RANGE_SIGMA)
                used = True

        other_xy = []
        for s in others:
            det, i = fuse(t, s, free)
            if i is not None:
                free.pop(i)
            p = det.position(pose)
            if p is not None:
                other_xy.append(p)

        if target is None and self.started and free:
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
        seen = self._seen(t)
        if seen:
            self.hidden_by = "none"
            self._add_trail(t)
        elif self.hidden_by == "none":          # just lost: decide once, keep it till seen
            self.hidden_by = self._what_hid_them(t, pose)
        return PersonEstimate(t, self.x.copy(), self.P.copy(), seen, self.hidden_by, list(self.trail))

    def _seen(self, t):
        return self.seen_at is not None and t - self.seen_at <= SEEN_S

    def plausible(self, t, pose, sighting, legs=()):
        """Could this camera box (a Sighting, robot frame at t) be them?

        Yes, unless a fresh, sure estimate says they can't be there: the box's
        direction is too far off theirs, its own range (feet in view) or bound
        (feet below the picture: nearer than that) doesn't fit, or every leg
        piece at its bearing stands where they can't. Two people can look
        alike to the camera; they can't stand in the same place."""
        if not self.started or self.seen_at is None or t - self.seen_at > PLAUSIBLE_SEEN_S:
            return True
        sigma = math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0))
        if sigma > PLAUSIBLE_SIGMA:
            return True
        dt = max(0.0, t - self.t)
        dx = self.x[0] + self.x[2] * dt - pose.x
        dy = self.x[1] + self.x[3] * dt - pose.y
        r = math.hypot(dx, dy)
        if r < 0.3:
            return True                          # too close for a direction to mean much
        expect = wrap_angle(math.atan2(dy, dx) - pose.heading)
        spread = math.sqrt((sigma / r) ** 2 + CAMERA_BEARING_SIGMA ** 2 + (TORSO_M / r) ** 2
                           + (pose.omega * PICTURE_AGE_S) ** 2)
        if abs(wrap_angle(sighting.bearing - expect)) > PLAUSIBLE_SIGMAS * spread:
            return False

        def allowed(sigma_reading):
            return max(PLAUSIBLE_MIN_M, PLAUSIBLE_SIGMAS * math.hypot(sigma, sigma_reading))

        if sighting.box_range is not None and abs(sighting.box_range - r) > allowed(
                BOX_RANGE_SIGMA + BOX_RANGE_PER_M * sighting.box_range):
            return False
        if sighting.range_bound is not None and r - sighting.range_bound > allowed(
                BOX_RANGE_SIGMA + BOX_RANGE_PER_M * sighting.range_bound):
            return False
        near = [c for c in legs or ()
                if abs(wrap_angle(c.bearing - sighting.bearing))
                <= FUSE_BEARING + math.atan2(FUSE_HALF_WIDTH, max(c.range, 0.1))]
        if near and not any(abs(c.range - r) <= allowed(LEGS_SIGMA) for c in near):
            return False
        return True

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


# ------------------------------------------------- appearance memory (TargetLock)

class FreezableGallery(deque):
    """TargetLock's gallery of looks, which ignores new looks while frozen."""

    def __init__(self, items=(), maxlen=None):
        super().__init__(items, maxlen=maxlen)
        self.frozen = False

    def append(self, item):
        if not self.frozen:
            super().append(item)


def boxes_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def freeze_looks(lock, people):
    """Call before lock.update(people, now) each frame. While anyone who isn't
    part of the person (by TargetLock's own reckoning) overlaps where they just
    were, their gallery takes no new looks. Returns True when frozen."""
    if not isinstance(lock.gallery, FreezableGallery):
        lock.gallery = FreezableGallery(lock.gallery, maxlen=lock.gallery.maxlen)
    mine = lock.members | lock.bits
    frozen = lock.box is not None and any(
        p[0] not in mine and boxes_overlap(p[1], lock.box) for p in people)
    lock.gallery.frozen = frozen
    return frozen
